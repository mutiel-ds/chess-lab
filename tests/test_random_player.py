import chess
import pytest

from chess_engine.players import RandomPlayer

MIDGAME_MOVES = ["e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "g8f6"]


def midgame_board() -> chess.Board:
    board = chess.Board()
    for uci in MIDGAME_MOVES:
        board.push_uci(uci)
    return board


@pytest.mark.parametrize("seed", [0, 1, 42])
def test_select_move_does_not_mutate_board(seed):
    board = midgame_board()
    fen, stack = board.fen(), list(board.move_stack)

    move = RandomPlayer(seed).select_move(board)

    assert board.is_legal(move)
    assert board.fen() == fen
    assert board.move_stack == stack


def test_new_game_does_not_reseed():
    board = chess.Board()
    player, reference = RandomPlayer(7), RandomPlayer(7)
    expected = [reference.select_move(board) for _ in range(10)]

    moves = []
    for _ in range(10):
        player.new_game()
        moves.append(player.select_move(board))

    assert moves == expected


def test_name_and_seed_identify_the_player():
    player = RandomPlayer(42)

    assert player.seed == 42
    assert player.name == "random(seed=42)"
