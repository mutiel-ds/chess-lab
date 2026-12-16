"""Tests for move <-> policy index (docs/decisions/0002)."""

import chess
import numpy as np
import pytest

from chess_engine.encoding.moves import (
    NUM_FROM_TO,
    NUM_UNDERPROMOTIONS,
    POLICY_SIZE,
    index_to_move,
    legal_mask,
    move_to_index,
)

W, B = chess.WHITE, chess.BLACK
PROMOTION_FEN = "1n2k3/P6P/8/8/8/8/p6p/1N2K3 {} - - 0 1"


def test_sizes():
    assert NUM_FROM_TO == 4096
    assert NUM_UNDERPROMOTIONS == 72
    assert POLICY_SIZE == 4168


# --- Exact layout -------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("uci", "turn", "index"),
    [
        ("e2e4", W, 12 * 64 + 28),
        ("e7e5", B, 12 * 64 + 28),  # mirrored: e7e5 -> e2e4
        ("g1f3", W, 6 * 64 + 21),
        ("g8f6", B, 6 * 64 + 21),
        ("e1g1", W, 4 * 64 + 6),  # castling is the king's move
        ("e8g8", B, 4 * 64 + 6),
        ("e1c1", W, 4 * 64 + 2),
        ("e8c8", B, 4 * 64 + 2),
        ("a1h8", W, 0 * 64 + 63),
        ("h8a1", W, 63 * 64 + 0),
        ("e7e8q", W, 52 * 64 + 60),  # queen promotion uses from-to
        ("d2d1q", B, 51 * 64 + 59),
        # Under-promotions: 4096 + from_file * 9 + direction * 3 + piece
        ("a7b8n", W, 4096 + 0 * 9 + 2 * 3 + 0),
        ("a7a8b", W, 4096 + 0 * 9 + 1 * 3 + 1),
        ("h7g8r", W, 4096 + 7 * 9 + 0 * 3 + 2),
        ("h2h1r", B, 4096 + 7 * 9 + 1 * 3 + 2),
        ("b2a1n", B, 4096 + 1 * 9 + 0 * 3 + 0),  # towards file a, for both colors
        ("g2h1b", B, 4096 + 6 * 9 + 2 * 3 + 1),
        ("g7h8r", W, 4096 + 6 * 9 + 2 * 3 + 2),
    ],
)
def test_known_indices(uci, turn, index):
    assert move_to_index(chess.Move.from_uci(uci), turn) == index


# --- Decoding needs the board ---------------------------------------------------------------


def test_pawn_reaching_last_rank_decodes_as_queen_promotion_white():
    board = chess.Board(PROMOTION_FEN.format("w"))
    move = index_to_move(chess.A7 * 64 + chess.A8, board)

    assert move == chess.Move(chess.A7, chess.A8, promotion=chess.QUEEN)
    assert board.is_legal(move)


def test_pawn_reaching_last_rank_decodes_as_queen_promotion_black():
    board = chess.Board(PROMOTION_FEN.format("b"))
    # a2a1 seen from Black is a7a8.
    move = index_to_move(chess.A7 * 64 + chess.A8, board)

    assert move == chess.Move(chess.A2, chess.A1, promotion=chess.QUEEN)
    assert board.is_legal(move)


def test_non_pawn_reaching_last_rank_is_not_a_promotion():
    board = chess.Board("3k4/6N1/8/8/8/8/8/4K3 w - - 0 1")
    move = index_to_move(chess.G7 * 64 + chess.E8, board)

    assert move == chess.Move(chess.G7, chess.E8)
    assert move.promotion is None


def test_pawn_not_reaching_last_rank_is_not_a_promotion():
    board = chess.Board()
    move = index_to_move(chess.E2 * 64 + chess.E4, board)

    assert move == chess.Move(chess.E2, chess.E4)
    assert move.promotion is None


@pytest.mark.parametrize(
    ("turn", "uci"),
    [("w", "a7b8n"), ("w", "h7h8b"), ("b", "a2b1r"), ("b", "h2h1n")],
)
def test_underpromotion_decodes(turn, uci):
    board = chess.Board(PROMOTION_FEN.format(turn))
    move = chess.Move.from_uci(uci)

    assert index_to_move(move_to_index(move, board.turn), board) == move


@pytest.mark.parametrize("index", [-1, POLICY_SIZE, POLICY_SIZE + 100])
def test_index_out_of_range_raises(index):
    with pytest.raises(ValueError, match=str(index)):
        index_to_move(index, chess.Board())


# The six geometrically impossible under-promotions: from file a towards a, from h towards h.
IMPOSSIBLE = [4096 + 0 * 9 + 0 * 3 + p for p in range(3)] + [
    4096 + 7 * 9 + 2 * 3 + p for p in range(3)
]


@pytest.mark.parametrize("index", IMPOSSIBLE)
def test_impossible_underpromotion_raises(index):
    with pytest.raises(ValueError, match=str(index)):
        index_to_move(index, chess.Board(PROMOTION_FEN.format("w")))


def test_boundary_indices_decode():
    board = chess.Board()

    assert index_to_move(0, board) == chess.Move(chess.A1, chess.A1)
    assert index_to_move(NUM_FROM_TO - 1, board) == chess.Move(chess.H8, chess.H8)
    assert index_to_move(NUM_FROM_TO + 3, board) == chess.Move(chess.A7, chess.A8, chess.KNIGHT)


# --- Properties over many positions ---------------------------------------------------------


def test_round_trip_all_legal_moves(positions):
    for board in positions:
        for move in board.legal_moves:
            index = move_to_index(move, board.turn)
            assert 0 <= index < POLICY_SIZE
            assert index_to_move(index, board) == move, (board.fen(), move.uci())


def test_indices_are_unique_within_a_position(positions):
    for board in positions:
        indices = [move_to_index(m, board.turn) for m in board.legal_moves]
        assert len(indices) == len(set(indices)), board.fen()


def test_mirrored_position_gives_the_same_indices(positions):
    for board in positions:
        bare = chess.Board(board.fen())
        mirrored = bare.mirror()
        original = {move_to_index(m, bare.turn) for m in bare.legal_moves}
        flipped = {move_to_index(m, mirrored.turn) for m in mirrored.legal_moves}
        assert original == flipped, board.fen()


def test_does_not_modify_board(positions):
    for board in positions[:50]:
        fen, stack = board.fen(), list(board.move_stack)
        legal_mask(board)
        for move in board.legal_moves:
            index_to_move(move_to_index(move, board.turn), board)
        assert board.fen() == fen
        assert board.move_stack == stack


# --- Legal mask -----------------------------------------------------------------------------


def test_mask_shape_and_dtype():
    mask = legal_mask(chess.Board())

    assert mask.shape == (POLICY_SIZE,)
    assert mask.dtype == np.bool_


def test_mask_starting_position():
    mask = legal_mask(chess.Board())

    assert mask.sum() == 20
    assert mask[12 * 64 + 28]  # e2e4
    assert not mask[12 * 64 + 36]  # e2e5


def test_mask_matches_legal_moves(positions):
    for board in positions:
        mask = legal_mask(board)
        expected = {move_to_index(m, board.turn) for m in board.legal_moves}
        assert set(np.flatnonzero(mask).tolist()) == expected, board.fen()


def test_mask_never_marks_illegal_moves(positions):
    for board in positions:
        for index in np.flatnonzero(legal_mask(board)):
            assert board.is_legal(index_to_move(int(index), board)), (board.fen(), index)


def test_mask_is_empty_when_game_is_over():
    mated = chess.Board("R5k1/5ppp/8/8/8/8/8/6K1 b - - 1 1")

    assert not legal_mask(mated).any()


def test_mask_with_all_promotions():
    board = chess.Board(PROMOTION_FEN.format("w"))
    mask = legal_mask(board)

    # a7a8 and a7xb8, h7h8: 4 pieces each (queen via from-to, 3 under-promotions).
    promotions = [m for m in board.legal_moves if m.promotion]
    assert len(promotions) == 12
    assert all(mask[move_to_index(m, board.turn)] for m in promotions)
    assert mask[NUM_FROM_TO:].sum() == 9
