import chess
import pytest

from chess_engine.eval import play_game


class ScriptedPlayer:
    name = "scripted"

    def __init__(self, *moves: str) -> None:
        self._moves = iter(moves)

    def new_game(self) -> None:
        pass

    def select_move(self, board: chess.Board) -> chess.Move:
        return chess.Move.from_uci(next(self._moves))


def knight_shuffle(cycles: int) -> tuple[ScriptedPlayer, ScriptedPlayer]:
    """Each cycle is four plies and returns to the starting position."""
    return ScriptedPlayer(*["g1f3", "f3g1"] * cycles), ScriptedPlayer(*["g8f6", "f6g8"] * cycles)


def test_threefold_ends_the_game_only_once_the_position_has_occurred_three_times():
    # python-chess would already allow the claim one ply earlier; fastchess does not.
    white, black = knight_shuffle(2)

    record = play_game(white, black, claim_draws=True)

    assert len(record.moves) == 8
    assert record.result == "1/2-1/2"
    assert record.termination == chess.Termination.THREEFOLD_REPETITION


def test_threefold_is_ignored_by_default():
    white, black = knight_shuffle(4)

    record = play_game(white, black)

    assert len(record.moves) == 16
    assert record.termination == chess.Termination.FIVEFOLD_REPETITION


def test_fifty_move_rule_applies_after_the_hundredth_halfmove():
    record = play_game(
        ScriptedPlayer("a1a2"),
        ScriptedPlayer(),
        start_fen="7k/8/8/8/8/8/8/R5K1 w - - 99 80",
        claim_draws=True,
    )

    assert record.moves == ("a1a2",)
    assert record.result == "1/2-1/2"
    assert record.termination == chess.Termination.FIFTY_MOVES


def test_position_already_at_the_fifty_move_limit_needs_no_move():
    record = play_game(
        ScriptedPlayer(),
        ScriptedPlayer(),
        start_fen="7k/8/8/8/8/8/8/R5K1 w - - 100 80",
        claim_draws=True,
    )

    assert record.moves == ()
    assert record.termination == chess.Termination.FIFTY_MOVES


def test_fifty_move_rule_is_ignored_by_default():
    record = play_game(
        ScriptedPlayer("a1a8"),
        ScriptedPlayer(),
        start_fen="6k1/5ppp/8/8/8/8/8/R5K1 w - - 100 80",
    )

    assert record.termination == chess.Termination.CHECKMATE


@pytest.mark.parametrize("claim_draws", [False, True])
def test_checkmate_on_the_hundredth_halfmove_wins(claim_draws):
    record = play_game(
        ScriptedPlayer("a1a8"),
        ScriptedPlayer(),
        start_fen="6k1/5ppp/8/8/8/8/8/R5K1 w - - 99 80",
        claim_draws=claim_draws,
    )

    assert record.result == "1-0"
    assert record.termination == chess.Termination.CHECKMATE
