"""Move-by-move comparison of two sets of games (our arena against fastchess)."""

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

from chess_engine.eval.fastchess import PgnGame


@dataclass(frozen=True)
class Difference:
    start_fen: str
    white: str
    black: str
    ply: int | None
    """1-based index of the first different ply; ``None`` if the moves are equal."""
    arena_move: str | None
    other_move: str | None
    cause: str


@dataclass(frozen=True)
class Comparison:
    total: int
    identical: int
    differences: tuple[Difference, ...]
    unmatched: tuple[PgnGame, ...]
    """Games that exist on one side only."""


def _explain(arena: PgnGame, other: PgnGame) -> Difference | None:
    """How ``other`` differs from ``arena``, or ``None`` if they are the same game."""
    common = next(
        (i for i, (a, b) in enumerate(zip(arena.moves, other.moves, strict=False)) if a != b),
        min(len(arena.moves), len(other.moves)),
    )
    if common == len(arena.moves) == len(other.moves):
        if arena.result == other.result:
            return None
        ply, arena_move, other_move = None, None, None
        cause = f"resultado distinto con las mismas jugadas: {arena.result} contra {other.result}"
    else:
        ply = common + 1
        arena_move = arena.moves[common] if common < len(arena.moves) else None
        other_move = other.moves[common] if common < len(other.moves) else None
        if arena_move is None:
            why = arena.detail or arena.termination or "sin motivo"
            cause = f"la arena termina antes (ply {common}): {why}"
        elif other_move is None:
            why = other.detail or other.termination or "sin motivo"
            cause = f"fastchess termina antes (ply {common}): {why}"
        else:
            cause = (
                f"jugada distinta en ply {ply}: arena {arena_move} contra fastchess {other_move}"
            )
    return Difference(arena.start_fen, arena.white, arena.black, ply, arena_move, other_move, cause)


def _index(games: Sequence[PgnGame], player: str) -> dict[tuple[str, bool, int], PgnGame]:
    seen: Counter[tuple[str, bool]] = Counter()
    indexed = {}
    for game in games:
        key = (game.start_fen, game.white == player)
        indexed[(*key, seen[key])] = game
        seen[key] += 1
    return indexed


def compare_games(arena: Sequence[PgnGame], other: Sequence[PgnGame], player: str) -> Comparison:
    """Match games by opening and colour of ``player`` and compare them move by move."""
    left, right = _index(arena, player), _index(other, player)
    differences = []
    identical = 0
    for key in left.keys() & right.keys():
        difference = _explain(left[key], right[key])
        if difference is None:
            identical += 1
        else:
            differences.append(difference)
    differences.sort(key=lambda d: (d.start_fen, d.white))
    unmatched = tuple(left[k] for k in left.keys() - right.keys()) + tuple(
        right[k] for k in right.keys() - left.keys()
    )
    total = len(left.keys() | right.keys())
    return Comparison(total, identical, tuple(differences), unmatched)


def format_comparison(comparison: Comparison) -> str:
    lines = [
        f"Partidas idénticas: {comparison.identical} de {comparison.total}",
        f"Partidas distintas: {len(comparison.differences)}",
        f"Partidas sin pareja: {len(comparison.unmatched)}",
    ]
    for difference in comparison.differences:
        lines += [
            "",
            f"- Apertura: {difference.start_fen}",
            f"  Blancas: {difference.white}; negras: {difference.black}",
            f"  Primera jugada distinta: ply {difference.ply}; arena {difference.arena_move}; "
            f"fastchess {difference.other_move}",
            f"  Causa probable: {difference.cause}",
        ]
    for game in comparison.unmatched:
        lines += ["", f"- Sin pareja: {game.white} contra {game.black} desde {game.start_fen}"]
    return "\n".join(lines) + "\n"
