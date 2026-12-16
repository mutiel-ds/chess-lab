import chess

from chess_engine.eval.arena import MatchResult, PairResult
from chess_engine.eval.game import GameRecord
from chess_engine.eval.report import format_summary


def game(result, moves=("e2e4",)):
    return GameRecord(chess.STARTING_FEN, moves, result, chess.Termination.CHECKMATE)


def match(*outcomes):
    """Build a match from (white result, black result, points) triples."""
    pairs = tuple(
        PairResult(chess.STARTING_FEN, game(white, (str(i),)), game(black, (str(i),)), points)
        for i, (white, black, points) in enumerate(outcomes)
    )
    return MatchResult("alpha", "beta", pairs)


WIN_WIN = ("1-0", "0-1", 2)
WIN_DRAW = ("1-0", "1/2-1/2", 1.5)
DRAW_DRAW = ("1/2-1/2", "1/2-1/2", 1)
LOSS_DRAW = ("0-1", "1/2-1/2", 0.5)


def test_summary_states_the_conditions_and_the_estimate():
    text = format_summary(
        match(WIN_WIN, WIN_DRAW, DRAW_DRAW, LOSS_DRAW), control="100 nodes", claim_draws=True
    )

    assert "Jugador: alpha\n" in text
    assert "Rival: beta\n" in text
    assert "Control: 100 nodes\n" in text
    assert "Tablas reclamadas: sí\n" in text
    assert "Partidas: 8 (4 pares)\n" in text
    assert "Partidas distintas: 8\n" in text
    assert "W/D/L: 3/4/1\n" in text
    assert "Pentanomial [0, 0.5, 1, 1.5, 2]: [0, 1, 1, 1, 1]\n" in text
    assert "Puntuación: 62.50 % (IC 95 %: 35.11 % a 89.89 %, normal)\n" in text
    assert "Elo: +88.7 (IC 95 %: -106.7 a +379.6; +/- 243.2)\n" in text


def test_summary_of_a_perfect_score_shows_only_a_bound():
    text = format_summary(match(WIN_WIN, WIN_WIN), control="none", claim_draws=False)

    assert "Tablas reclamadas: no\n" in text
    assert "Elo: no definido; cota inferior -113.4 " in text
    assert "superior" not in text
    assert "wilson" in text
    assert "inf " not in text and "nan" not in text.lower()


def test_summary_of_a_zero_score_shows_only_an_upper_bound():
    text = format_summary(match(("0-1", "1-0", 0)), control="none", claim_draws=True)

    assert "cota superior " in text
    assert "inferior" not in text


def test_summary_shows_both_bounds_when_the_interval_covers_everything():
    text = format_summary(match(WIN_WIN, ("0-1", "1-0", 0)), control="none", claim_draws=True)

    assert "Elo: no definido; cota inferior " in text
    assert ", cota superior " in text


def test_summary_counts_repeated_games_once():
    pair = match(WIN_WIN).pairs[0]
    text = format_summary(
        MatchResult("a", "b", (pair, pair, pair)), control="none", claim_draws=True
    )

    # Both games of the pair share start and moves but differ in colours.
    assert "Partidas: 6 (3 pares)\n" in text
    assert "Partidas distintas: 2\n" in text
