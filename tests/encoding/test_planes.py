"""Tests for the 20-plane encoder (docs/decisions/0002)."""

import chess
import numpy as np
import pytest

from chess_engine.encoding.planes import (
    EN_PASSANT,
    HALFMOVE,
    NUM_PLANES,
    OPP_KINGSIDE,
    OPP_PIECES,
    OPP_QUEENSIDE,
    OWN_KINGSIDE,
    OWN_PIECES,
    OWN_QUEENSIDE,
    REPETITION_1,
    REPETITION_2,
    encode_board,
)

GLOBAL_PLANES = [
    OWN_KINGSIDE,
    OWN_QUEENSIDE,
    OPP_KINGSIDE,
    OPP_QUEENSIDE,
    HALFMOVE,
    REPETITION_1,
    REPETITION_2,
]


def oriented(square: chess.Square, turn: chess.Color) -> tuple[int, int]:
    """(rank, file) of ``square`` seen from ``turn``."""
    if turn == chess.BLACK:
        square = chess.square_mirror(square)
    return chess.square_rank(square), chess.square_file(square)


def push_all(board: chess.Board, *ucis: str) -> chess.Board:
    for uci in ucis:
        board.push_uci(uci)
    return board


# --- Shape and basic contract ---------------------------------------------------------


def test_plane_layout_constants():
    assert NUM_PLANES == 20
    assert (OWN_PIECES, OPP_PIECES) == (0, 6)
    assert (OWN_KINGSIDE, OWN_QUEENSIDE, OPP_KINGSIDE, OPP_QUEENSIDE) == (12, 13, 14, 15)
    assert (EN_PASSANT, HALFMOVE, REPETITION_1, REPETITION_2) == (16, 17, 18, 19)


def test_shape_dtype_and_range(positions):
    for board in positions:
        planes = encode_board(board)
        assert planes.shape == (NUM_PLANES, 8, 8)
        assert planes.dtype == np.float32
        assert planes.min() >= 0.0
        assert planes.max() <= 1.0


def test_does_not_modify_board(positions):
    for board in positions:
        fen, stack = board.fen(), list(board.move_stack)
        encode_board(board)
        assert board.fen() == fen
        assert board.move_stack == stack


def test_global_planes_are_constant(positions):
    for board in positions:
        planes = encode_board(board)
        for plane in GLOBAL_PLANES:
            assert np.all(planes[plane] == planes[plane, 0, 0]), plane


# --- Pieces and orientation -----------------------------------------------------------


def test_starting_position():
    planes = encode_board(chess.Board())

    assert np.array_equal(planes[OWN_PIECES + chess.PAWN - 1, 1], np.ones(8))
    assert np.array_equal(planes[OPP_PIECES + chess.PAWN - 1, 6], np.ones(8))
    assert planes[OWN_PIECES + chess.KING - 1, 0, 4] == 1
    assert planes[OWN_PIECES + chess.QUEEN - 1, 0, 3] == 1
    assert planes[OPP_PIECES + chess.KING - 1, 7, 4] == 1
    assert planes[OPP_PIECES + chess.QUEEN - 1, 7, 3] == 1
    assert planes[:12].sum() == 32
    for plane in (OWN_KINGSIDE, OWN_QUEENSIDE, OPP_KINGSIDE, OPP_QUEENSIDE):
        assert np.all(planes[plane] == 1)
    for plane in (EN_PASSANT, HALFMOVE, REPETITION_1, REPETITION_2):
        assert np.all(planes[plane] == 0)


def test_black_to_move_is_mirrored_not_rotated():
    planes = encode_board(push_all(chess.Board(), "e2e4"))

    # Black's own king stays on the e-file (rank 0); a 180° rotation would put it on d.
    assert planes[OWN_PIECES + chess.KING - 1, 0, 4] == 1
    assert planes[OWN_PIECES + chess.QUEEN - 1, 0, 3] == 1
    assert np.array_equal(planes[OWN_PIECES + chess.PAWN - 1, 1], np.ones(8))
    # White's e4 pawn, seen from Black, is on oriented rank 4 (e5).
    assert planes[OPP_PIECES + chess.PAWN - 1, 4, 4] == 1
    assert planes[OPP_PIECES + chess.PAWN - 1, 1, 4] == 0
    assert planes[OPP_PIECES + chess.PAWN - 1, 6].sum() == 7


def test_every_piece_is_on_its_plane(positions):
    for board in positions:
        planes = encode_board(board)
        for square, piece in board.piece_map().items():
            base = OWN_PIECES if piece.color == board.turn else OPP_PIECES
            rank, file = oriented(square, board.turn)
            assert planes[base + piece.piece_type - 1, rank, file] == 1, (board.fen(), square)
        assert planes[:12].sum() == len(board.piece_map())


def test_mirrored_position_has_the_same_encoding(positions):
    # board.mirror() flips the board and swaps colors: the side to move sees the same thing.
    # Bare FENs, because mirror() drops the move stack (and with it the repetition planes).
    for board in positions:
        bare = chess.Board(board.fen())
        assert np.array_equal(encode_board(bare), encode_board(bare.mirror())), board.fen()


# --- Castling ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("fen", "expected"),
    [
        # expected: own kingside, own queenside, opp kingside, opp queenside
        ("r3k2r/8/8/8/8/8/8/R3K2R w Kq - 0 1", (1, 0, 0, 1)),
        ("r3k2r/8/8/8/8/8/8/R3K2R b Kq - 0 1", (0, 1, 1, 0)),
        ("r3k2r/8/8/8/8/8/8/R3K2R w Qk - 0 1", (0, 1, 1, 0)),
        ("r3k2r/8/8/8/8/8/8/R3K2R b - - 0 1", (0, 0, 0, 0)),
    ],
)
def test_castling_planes(fen, expected):
    planes = encode_board(chess.Board(fen))
    got = tuple(
        int(planes[p, 0, 0]) for p in (OWN_KINGSIDE, OWN_QUEENSIDE, OPP_KINGSIDE, OPP_QUEENSIDE)
    )
    assert got == expected


# --- En passant -------------------------------------------------------------------------


def test_en_passant_marked_when_legal_white_to_move():
    board = chess.Board("rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3")
    planes = encode_board(board)

    assert planes[EN_PASSANT].sum() == 1
    assert planes[EN_PASSANT, 5, 5] == 1  # f6


def test_en_passant_marked_when_legal_black_to_move():
    board = push_all(
        chess.Board("rnbqkbnr/ppp1pppp/8/8/3p4/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"), "e2e4"
    )
    planes = encode_board(board)

    assert planes[EN_PASSANT].sum() == 1
    assert planes[EN_PASSANT, 5, 4] == 1  # e3, mirrored to e6


def test_en_passant_not_marked_without_legal_capture():
    # After 1.e4 python-chess may keep e3 as ep_square, but no black pawn can capture.
    planes = encode_board(push_all(chess.Board(), "e2e4"))

    assert planes[EN_PASSANT].sum() == 0


# --- Fifty-move rule --------------------------------------------------------------------


@pytest.mark.parametrize(
    ("halfmove_clock", "expected"),
    [(0, 0.0), (1, 0.01), (50, 0.5), (99, 0.99), (100, 1.0), (140, 1.0)],
)
def test_halfmove_plane(halfmove_clock, expected):
    board = chess.Board(f"8/8/8/4k3/8/8/8/4K2R w K - {halfmove_clock} 80")
    planes = encode_board(board)

    assert planes[HALFMOVE] == pytest.approx(np.full((8, 8), expected, dtype=np.float32))


# --- Repetition -------------------------------------------------------------------------

KNIGHT_DANCE = ("g1f3", "g8f6", "f3g1", "f6g8")


def test_no_repetition_in_a_fresh_position():
    planes = encode_board(push_all(chess.Board(), "g1f3"))

    assert np.all(planes[REPETITION_1] == 0)
    assert np.all(planes[REPETITION_2] == 0)


def test_position_seen_once_before():
    planes = encode_board(push_all(chess.Board(), *KNIGHT_DANCE))

    assert np.all(planes[REPETITION_1] == 1)
    assert np.all(planes[REPETITION_2] == 0)


def test_position_seen_twice_before():
    planes = encode_board(push_all(chess.Board(), *KNIGHT_DANCE, *KNIGHT_DANCE))

    assert np.all(planes[REPETITION_1] == 1)
    assert np.all(planes[REPETITION_2] == 1)


def test_repetition_seen_from_black():
    # Black to move in a position that already occurred once with Black to move.
    planes = encode_board(push_all(chess.Board(), "e2e4", "g8f6", "g1f3", "f6g8", "f3g1"))

    assert np.all(planes[REPETITION_1] == 1)
    assert np.all(planes[REPETITION_2] == 0)


def test_repetition_needs_history():
    repeated = push_all(chess.Board(), *KNIGHT_DANCE)
    planes = encode_board(chess.Board(repeated.fen()))

    assert np.all(planes[REPETITION_1] == 0)
