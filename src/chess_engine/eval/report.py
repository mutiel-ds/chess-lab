"""Text summary of a match, in Spanish like the results table of the README."""

from chess_engine.eval.arena import MatchResult
from chess_engine.eval.stats import EloEstimate, analyze


def format_elo(elo: EloEstimate) -> str:
    if elo.value is not None:
        # analyze() defines the bounds whenever it defines the value.
        assert elo.lower is not None and elo.upper is not None
        margin = (elo.upper - elo.lower) / 2
        return (
            f"Elo: {elo.value:+.1f} "
            f"(IC 95 %: {elo.lower:+.1f} a {elo.upper:+.1f}; +/- {margin:.1f})"
        )
    bounds = []
    if elo.lower is not None:
        bounds.append(f"cota inferior {elo.lower:+.1f}")
    if elo.upper is not None:
        bounds.append(f"cota superior {elo.upper:+.1f}")
    return f"Elo: no definido; {', '.join(bounds)} (Wilson 95 %)"


def _distinct_games(match: MatchResult) -> int:
    return len(
        {
            (colour, game.start_fen, game.moves)
            for pair in match.pairs
            for colour, game in enumerate((pair.a_as_white, pair.a_as_black))
        }
    )


def format_summary(match: MatchResult, *, control: str, claim_draws: bool) -> str:
    """Everything needed to quote a result: conditions, counts and estimate."""
    stats = analyze(match.pair_points)
    wins, draws, losses = match.wdl
    lines = [
        f"Jugador: {match.player_a}",
        f"Rival: {match.player_b}",
        f"Control: {control}",
        f"Tablas reclamadas: {'sí' if claim_draws else 'no'}",
        f"Partidas: {2 * stats.pairs} ({stats.pairs} pares)",
        f"Partidas distintas: {_distinct_games(match)}",
        f"W/D/L: {wins}/{draws}/{losses}",
        f"Pentanomial [0, 0.5, 1, 1.5, 2]: {list(stats.pentanomial)}",
        f"Puntuación: {100 * stats.score:.2f} % "
        f"(IC 95 %: {100 * stats.score_low:.2f} % a {100 * stats.score_high:.2f} %, "
        f"{stats.elo.method})",
        format_elo(stats.elo),
    ]
    return "\n".join(lines) + "\n"
