import chess
import pytest

from chess_engine.eval import GameRecord, IllegalMoveError, play_game
from chess_engine.players import RandomPlayer

# White to move, mate in one available (Ra8#) among several other moves.
ENDGAME_FEN = "6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1"


class ScriptedPlayer:
    """Stub that returns the given UCI moves in order, legal or not."""

    name = "scripted"

    def __init__(self, *moves: str) -> None:
        self._moves = iter(moves)

    def new_game(self) -> None:
        pass

    def select_move(self, board: chess.Board) -> chess.Move:
        return chess.Move.from_uci(next(self._moves))


def replay(record: GameRecord) -> chess.Board:
    """Replay a record, checking that every move is legal when played."""
    board = chess.Board(record.start_fen)
    for uci in record.moves:
        assert not board.is_game_over()
        move = chess.Move.from_uci(uci)
        assert board.is_legal(move)
        board.push(move)
    return board


def assert_consistent(record: GameRecord) -> None:
    outcome = replay(record).outcome()
    assert outcome is not None
    assert record.result in {"1-0", "0-1", "1/2-1/2"}
    assert record.result == outcome.result()
    assert record.termination == outcome.termination


@pytest.mark.parametrize("seed", range(10))
def test_random_games_finish_with_legal_moves(seed):
    record = play_game(RandomPlayer(seed), RandomPlayer(seed + 1000))

    assert record.start_fen == chess.STARTING_FEN
    assert record.moves
    assert_consistent(record)


def test_same_seeds_give_same_game():
    first = play_game(RandomPlayer(3), RandomPlayer(4))
    second = play_game(RandomPlayer(3), RandomPlayer(4))

    assert first == second


def test_game_from_custom_fen():
    record = play_game(RandomPlayer(0), RandomPlayer(1), start_fen=ENDGAME_FEN)

    assert record.start_fen == ENDGAME_FEN
    assert_consistent(record)


def test_scripted_mate_is_recorded():
    record = play_game(ScriptedPlayer("a1a8"), ScriptedPlayer(), start_fen=ENDGAME_FEN)

    assert record.moves == ("a1a8",)
    assert record.result == "1-0"
    assert record.termination == chess.Termination.CHECKMATE


def test_finished_position_asks_for_no_move():
    mated_fen = "R5k1/5ppp/8/8/8/8/8/6K1 b - - 1 1"

    record = play_game(ScriptedPlayer(), ScriptedPlayer(), start_fen=mated_fen)

    assert record.moves == ()
    assert record.result == "1-0"


def test_each_side_is_asked_for_its_own_moves():
    # Fool's mate. If one player were asked for both sides, a scripted move would be illegal.
    white = ScriptedPlayer("f2f3", "g2g4")
    black = ScriptedPlayer("e7e5", "d8h4")

    record = play_game(white, black)

    assert record.moves == ("f2f3", "e7e5", "g2g4", "d8h4")
    assert record.result == "0-1"
    assert record.termination == chess.Termination.CHECKMATE


@pytest.mark.parametrize("illegal", ["e2e5", "e7e5", "0000"])
def test_illegal_move_is_rejected(illegal):
    with pytest.raises(IllegalMoveError, match="scripted"):
        play_game(ScriptedPlayer(illegal), ScriptedPlayer())


def test_invalid_start_position_is_rejected():
    with pytest.raises(ValueError, match="Invalid starting position"):
        play_game(RandomPlayer(0), RandomPlayer(1), start_fen="8/8/8/8/8/8/8/8 w - - 0 1")
