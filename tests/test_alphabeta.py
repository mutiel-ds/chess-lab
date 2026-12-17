import random
from functools import cache

import chess
import pytest

from chess_engine.eval import play_game
from chess_engine.players import RandomPlayer
from chess_engine.players.alphabeta import (
    MATE_SCORE,
    AlphaBetaPlayer,
    SearchStats,
    evaluate_material,
    order_moves,
)

# --- Reference implementation: negamax without pruning -----------------------------------

VALUES = {
    chess.PAWN: 100,
    chess.KNIGHT: 300,
    chess.BISHOP: 300,
    chess.ROOK: 500,
    chess.QUEEN: 900,
    chess.KING: 0,
}


def reference_material(board: chess.Board) -> int:
    return sum(
        VALUES[piece.piece_type] * (1 if piece.color == board.turn else -1)
        for piece in board.piece_map().values()
    )


def reference_negamax(board: chess.Board, depth: int, ply: int, quiescence: bool) -> int:
    if board.is_checkmate():
        return ply - MATE_SCORE
    if board.is_game_over():
        return 0
    moves = list(board.legal_moves)
    scores = []
    if depth == 0:
        stand_pat = reference_material(board)
        if not quiescence:
            return stand_pat
        scores.append(stand_pat)
        moves = [move for move in moves if board.is_capture(move)]
    for move in moves:
        board.push(move)
        scores.append(-reference_negamax(board, max(depth - 1, 0), ply + 1, quiescence))
        board.pop()
    return max(scores)


def reference_search(board: chess.Board, depth: int, quiescence: bool) -> tuple[str, int]:
    """Best move (first in UCI order among equals) and its score."""
    scores = {}
    for move in board.legal_moves:
        board.push(move)
        scores[move.uci()] = -reference_negamax(board, depth - 1, 1, quiescence)
        board.pop()
    best = max(scores.values())
    return min(uci for uci, score in scores.items() if score == best), best


@cache
def random_positions(count: int = 30, max_pieces: int = 32) -> tuple[chess.Board, ...]:
    """Positions reached by seeded random games. Callers must not modify them."""
    rng = random.Random(2026)
    positions = []
    while len(positions) < count:
        board = chess.Board()
        for _ in range(rng.randint(4, 120)):
            if board.is_game_over():
                break
            board.push(rng.choice(list(board.legal_moves)))
        if not board.is_game_over() and len(board.piece_map()) <= max_pieces:
            positions.append(board)
    return tuple(positions)


def search(fen: str, **kwargs) -> tuple[str, int]:
    player = AlphaBetaPlayer(**kwargs)
    move = player.select_move(chess.Board(fen))
    assert player.last_search is not None
    return move.uci(), player.last_search.value


def has_mate_in_one(board: chess.Board) -> bool:
    for move in list(board.legal_moves):
        board.push(move)
        mate = board.is_checkmate()
        board.pop()
        if mate:
            return True
    return False


# --- Equivalence with minimax ------------------------------------------------------------


@pytest.mark.parametrize("index", range(30))
def test_matches_minimax_without_pruning(index):
    board = random_positions()[index]
    player = AlphaBetaPlayer(depth=2, quiescence=False)

    move = player.select_move(board)

    expected_move, expected_value = reference_search(board.copy(), 2, quiescence=False)
    assert player.last_search is not None
    assert player.last_search.value == expected_value
    assert move.uci() == expected_move


@pytest.mark.parametrize("index", range(10))
def test_quiescence_matches_unpruned_capture_search(index):
    board = random_positions(count=10, max_pieces=14)[index]
    player = AlphaBetaPlayer(depth=1, quiescence=True)

    move = player.select_move(board)

    expected_move, expected_value = reference_search(board.copy(), 1, quiescence=True)
    assert player.last_search is not None
    assert player.last_search.value == expected_value
    assert move.uci() == expected_move


# --- Mates -------------------------------------------------------------------------------


@pytest.mark.parametrize("quiescence", [True, False])
@pytest.mark.parametrize(
    ("fen", "mate"),
    [
        ("6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1", "a1a8"),
        ("r5k1/8/8/8/8/8/5PPP/6K1 b - - 0 1", "a8a1"),
    ],
)
def test_finds_mate_in_one(fen, mate, quiescence):
    assert search(fen, depth=1, quiescence=quiescence) == (mate, MATE_SCORE - 1)


MATE_IN_TWO = chess.Board("7k/8/8/8/8/8/R7/1R4K1 w - - 0 1")


@pytest.mark.parametrize("board", [MATE_IN_TWO, MATE_IN_TWO.mirror()], ids=["white", "black"])
def test_finds_mate_in_two(board):
    player = AlphaBetaPlayer(depth=3)
    assert not has_mate_in_one(board.copy())

    move = player.select_move(board)

    assert player.last_search is not None
    assert player.last_search.value == MATE_SCORE - 3
    after = board.copy()
    after.push(move)
    replies = list(after.legal_moves)
    assert replies
    for reply in replies:
        after.push(reply)
        assert has_mate_in_one(after)
        after.pop()


def test_prefers_the_shortest_mate():
    # Ra8# mates at once; 1.Ra2 also mates, one move later, and comes first in UCI order.
    fen = "7k/8/6K1/8/8/8/8/R7 w - - 0 1"

    assert search(fen, depth=3) == ("a1a8", MATE_SCORE - 1)


def test_delays_the_mate_it_receives():
    # Ka8 is mated at once and comes first in UCI order; Kc8 lasts one move longer.
    fen = "1k6/8/1K6/7R/8/8/8/8 b - - 0 1"

    assert search(fen, depth=4) == ("b8c8", 4 - MATE_SCORE)


# --- Draws -------------------------------------------------------------------------------


@pytest.mark.parametrize("depth", [1, 2, 3])
def test_stalemates_rather_than_losing(depth):
    # White is a pawn down on material; Kb6 leaves Black without moves.
    fen = "k7/P7/2K4p/7p/7P/8/1p6/bN6 w - - 0 1"

    assert search(fen, depth=depth) == ("c6b6", 0)


def test_insufficient_material_is_a_draw():
    # After Kxd2 only king and knight remain against a bare king.
    fen = "4k3/8/8/8/8/8/3q4/4K1N1 w - - 0 1"

    assert search(fen, depth=1)[1] == 0


@pytest.mark.parametrize(("clock", "value"), [(148, -400), (149, 0)])
def test_seventy_five_move_rule_is_a_draw(clock, value):
    # A rook against a queen: every quiet move reaches the limit at clock 149.
    fen = f"4k3/8/8/8/8/8/q7/4K2R w - - {clock} 100"

    assert search(fen, depth=1)[1] == value


def test_mate_on_the_seventy_fifth_move_still_wins():
    fen = "6k1/5ppp/8/8/8/8/8/R5K1 w - - 149 100"

    assert search(fen, depth=1) == ("a1a8", MATE_SCORE - 1)


def test_uses_the_game_history_to_find_fivefold_repetition():
    # Black is a queen down and can complete the fifth occurrence of the start position.
    board = chess.Board("1n2k3/8/8/8/8/8/8/QN2K3 w - - 0 1")
    cycle = ["b1c3", "b8c6", "c3b1", "c6b8"]
    for uci in (cycle * 4)[:-1]:
        board.push_uci(uci)
    assert not board.is_game_over()
    player = AlphaBetaPlayer(depth=1, quiescence=False)

    move = player.select_move(board)

    assert move.uci() == "c6b8"
    assert player.last_search is not None
    assert player.last_search.value == 0


def board_after(fen: str, *ucis: str) -> chess.Board:
    board = chess.Board(fen)
    for uci in ucis:
        board.push_uci(uci)
    return board


# Claimable draws: the arena claims them, so the search must score them as draws.

# Black to move, then a rook shuffles a2-a1 and a king e8-d8. Seven plies in, the
# rook is on a1 and a1a2 would repeat the first position for the third time.
ROOK_SHUFFLE = ["e8d8", "a2a1", "d8e8", "a1a2"]


def test_winning_side_avoids_the_threefold_repetition():
    board = board_after("4k3/8/8/8/8/8/R7/4K3 b - - 0 1", *(ROOK_SHUFFLE * 2)[:-1])
    assert not board.is_game_over()
    assert chess.Move.from_uci("a1a2") in board.legal_moves
    player = AlphaBetaPlayer(depth=1, quiescence=False)

    move = player.select_move(board)

    assert move.uci() != "a1a2"  # the first move in UCI order, and a draw
    assert player.last_search is not None
    assert player.last_search.value == 500


def test_the_second_occurrence_is_not_a_draw():
    board = board_after("4k3/8/8/8/8/8/R7/4K3 b - - 0 1", *ROOK_SHUFFLE[:-1])

    assert AlphaBetaPlayer(depth=1, quiescence=False).select_move(board).uci() == "a1a2"


def test_losing_side_seeks_the_threefold_repetition():
    # Black is a queen down and can complete the third occurrence of the start position.
    cycle = ["b1c3", "b8c6", "c3b1", "c6b8"]
    board = board_after("1n2k3/8/8/8/8/8/8/QN2K3 w - - 0 1", *(cycle * 2)[:-1])
    assert not board.is_game_over()
    player = AlphaBetaPlayer(depth=1, quiescence=False)

    move = player.select_move(board)

    assert move.uci() == "c6b8"  # c6a5 comes first in UCI order
    assert player.last_search is not None
    assert player.last_search.value == 0


@pytest.mark.parametrize(("clock", "value"), [(98, 600), (99, 600)])
def test_winning_side_avoids_the_fifty_move_rule(clock, value):
    # Quiet moves at clock 99 reach 100 and draw; a pawn move resets the clock.
    fen = f"4k3/8/8/8/8/8/R6P/4K3 w - - {clock} 100"

    move, score = search(fen, depth=1, quiescence=False)

    assert score == value
    assert move == ("a2a1" if clock == 98 else "h2h3")


@pytest.mark.parametrize(("clock", "value"), [(98, -400), (99, 0)])
def test_losing_side_seeks_the_fifty_move_rule(clock, value):
    fen = f"4k3/8/8/8/8/8/q7/4K2R w - - {clock} 100"

    assert search(fen, depth=1, quiescence=False)[1] == value


def test_mate_on_the_hundredth_half_move_still_wins():
    fen = "6k1/5ppp/8/8/8/8/8/R5K1 w - - 99 100"

    assert search(fen, depth=1) == ("a1a8", MATE_SCORE - 1)


# --- Material and tactics ----------------------------------------------------------------


@pytest.mark.parametrize(
    ("fen", "value"),
    [
        (chess.STARTING_FEN, 0),
        ("4k3/8/8/8/8/8/P7/4K3 w - - 0 1", 100),
        ("4k3/8/8/8/8/8/N7/4K3 w - - 0 1", 300),
        ("4k3/8/8/8/8/8/B7/4K3 w - - 0 1", 300),
        ("4k3/8/8/8/8/8/R7/4K3 w - - 0 1", 500),
        ("4k3/8/8/8/8/8/Q7/4K3 w - - 0 1", 900),
        ("4k3/8/8/8/8/8/Q7/4K3 b - - 0 1", -900),
        ("4k3/pp6/8/8/8/8/R7/4K3 b - - 0 1", -300),
    ],
)
def test_evaluate_material(fen, value):
    assert evaluate_material(chess.Board(fen)) == value


@pytest.mark.parametrize("depth", [1, 2, 3])
def test_captures_a_hanging_queen(depth):
    fen = "4k3/8/8/3q4/8/8/8/3RK3 w - - 0 1"

    assert search(fen, depth=depth)[0] == "d1d5"


@pytest.mark.parametrize("depth", [2, 3])
def test_does_not_leave_its_queen_to_be_captured(depth):
    # The e4 pawn, defended by d5, attacks the white queen.
    board = chess.Board("4k3/8/8/3p4/4p3/3Q4/8/4K3 w - - 0 1")

    board.push(AlphaBetaPlayer(depth=depth).select_move(board))

    assert board.pieces(chess.QUEEN, chess.WHITE)
    queen = board.pieces(chess.QUEEN, chess.WHITE).pop()
    assert not [move for move in board.legal_moves if move.to_square == queen]


@pytest.mark.parametrize(("quiescence", "takes_the_pawn"), [(True, False), (False, True)])
def test_quiescence_sees_the_recapture(quiescence, takes_the_pawn):
    # d5 is defended by e6: without quiescence, depth 1 cannot see Qxd5 exd5.
    fen = "4k3/8/4p3/3p4/8/8/3Q4/4K3 w - - 0 1"

    move, _ = search(fen, depth=1, quiescence=quiescence)

    assert (move == "d2d5") is takes_the_pawn


# --- Move ordering and statistics --------------------------------------------------------


def test_order_moves_puts_captures_first_by_mvv_lva():
    # White can take a queen (with a pawn or a rook), a rook and a pawn.
    board = chess.Board("4k3/8/8/1r1q4/2P5/8/3R2p1/4K2B w - - 0 1")
    moves = list(board.legal_moves)

    ordered = order_moves(board, moves)

    captures = ["c4d5", "d2d5", "c4b5", "h1g2", "d2g2"]
    quiet = [move for move in moves if not board.is_capture(move)]
    assert [move.uci() for move in ordered[:5]] == captures
    assert ordered[5:] == quiet
    assert sorted(ordered, key=chess.Move.uci) == sorted(moves, key=chess.Move.uci)


def test_order_moves_counts_en_passant_as_a_pawn_capture():
    board = chess.Board("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1")

    assert order_moves(board, list(board.legal_moves))[0] == chess.Move.from_uci("e5d6")


def test_nodes_count_every_visited_position():
    player = AlphaBetaPlayer(depth=1, quiescence=False)

    player.select_move(chess.Board())

    assert player.last_search == SearchStats(nodes=21, value=0)


def test_pruning_visits_far_fewer_nodes_than_minimax():
    player = AlphaBetaPlayer(depth=3, quiescence=False)

    player.select_move(chess.Board())

    # The full tree has 1 + 20 + 400 + 8902 positions.
    assert player.last_search is not None
    assert player.last_search.nodes < 2500


# --- Player contract ---------------------------------------------------------------------


def test_is_deterministic():
    board = random_positions()[0]
    player = AlphaBetaPlayer(depth=2)

    first = (player.select_move(board), player.last_search)
    player.new_game()
    second = (player.select_move(board), player.last_search)
    third = AlphaBetaPlayer(depth=2)

    assert first == second == (third.select_move(board), third.last_search)


def test_select_move_does_not_mutate_board():
    board = random_positions()[1].copy()
    fen, stack = board.fen(), list(board.move_stack)

    move = AlphaBetaPlayer(depth=2).select_move(board)

    assert board.is_legal(move)
    assert board.fen() == fen
    assert board.move_stack == stack


def test_new_game_clears_the_statistics():
    player = AlphaBetaPlayer(depth=1)
    assert player.last_search is None

    player.select_move(chess.Board())
    player.new_game()

    assert player.last_search is None


def test_defaults_and_name():
    assert AlphaBetaPlayer().name == "alphabeta(d=3,q=1)"
    assert AlphaBetaPlayer(depth=2, quiescence=False).name == "alphabeta(d=2,q=0)"


@pytest.mark.parametrize("depth", [0, -1])
def test_rejects_a_depth_below_one(depth):
    with pytest.raises(ValueError, match="depth"):
        AlphaBetaPlayer(depth=depth)


def test_rejects_a_position_without_moves():
    board = chess.Board("R5k1/5ppp/8/8/8/8/8/6K1 b - - 1 1")

    with pytest.raises(ValueError, match="legal move"):
        AlphaBetaPlayer(depth=1).select_move(board)


def test_beats_the_random_player():
    record = play_game(AlphaBetaPlayer(depth=2), RandomPlayer(0))

    assert record.result == "1-0"
    assert record.termination == chess.Termination.CHECKMATE
