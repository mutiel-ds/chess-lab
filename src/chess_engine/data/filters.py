"""Which games of a Lichess dump are kept, decided from the headers (and one movetext check).

The checks run in a fixed order (``REASONS``) and a discarded game is counted under the first
one it fails, so the counts add up. The cheap header checks come first; the movetext is only
searched for ``[%eval`` at the end.
"""

import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal

from chess_engine.data.rawgames import RawGame

REASONS = (
    "not_standard",
    "no_site",
    "elo_missing",
    "elo_too_low",
    "bot",
    "time_control_unknown",
    "bullet",
    "correspondence",
    "result",
    "termination",
    "no_eval",
)

RESULTS = frozenset({"1-0", "0-1", "1/2-1/2"})
_TIME_CONTROL = re.compile(r"(\d+)\+(\d+)")
# The dumps write https://lichess.org/<id> up to 2026-09 and .../game/<id> from 2026-10.
_SITE = re.compile(r"https://lichess\.org/(?:game/)?(\w+)")


def estimated_seconds(time_control: str, increment_factor: int) -> int | None:
    """Lichess' estimated duration, ``base + increment_factor * increment``, from ``300+3``.

    ``None`` for anything that is not ``base+increment`` (``-`` is correspondence, ``?``).
    """
    match = _TIME_CONTROL.fullmatch(time_control)
    if match is None:
        return None
    return int(match[1]) + increment_factor * int(match[2])


def game_id(headers: Mapping[str, str]) -> str | None:
    """Lichess game id, the last part of the ``Site`` URL, or ``None`` if it is not one."""
    match = _SITE.fullmatch(headers.get("Site", ""))
    return match[1] if match else None


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _string_tuple(key: str, value: Any) -> tuple[str, ...]:
    if not isinstance(value, list | tuple) or not all(isinstance(v, str) for v in value):
        raise ValueError(f"{key} must be a list of strings, got {value!r}")
    return tuple(value)


@dataclass(frozen=True)
class Filters:
    """Selection criteria. Defaults are the ones of ``SPEC.md`` §5 plus the proposals of 0013."""

    elo_above: int = 2000  # both players, strictly
    min_estimated_seconds: int = 180  # below this is bullet or faster
    increment_factor: int = 40
    correspondence: Literal["keep", "drop"] = "keep"  # TimeControl "-"
    require_eval: bool = True
    exclude_titles: tuple[str, ...] = ("BOT",)
    exclude_terminations: tuple[str, ...] = ("Abandoned", "Rules infraction")

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> "Filters":
        """Build from a (YAML) mapping; missing keys take the defaults.

        Raises:
            ValueError: an unknown key or a value of the wrong type or range.
        """
        unknown = sorted(set(data) - set(cls.__dataclass_fields__))
        if unknown:
            raise ValueError(
                f"unknown filter keys {unknown}; known: {sorted(cls.__dataclass_fields__)}"
            )
        values = dict(data)
        for key in ("elo_above", "min_estimated_seconds", "increment_factor"):
            if key in values and not (_is_int(values[key]) and values[key] >= 0):
                raise ValueError(f"{key} must be a non-negative integer, got {values[key]!r}")
        if values.get("correspondence", "keep") not in ("keep", "drop"):
            raise ValueError(
                f"correspondence must be 'keep' or 'drop', got {values['correspondence']!r}"
            )
        if "require_eval" in values and not isinstance(values["require_eval"], bool):
            raise ValueError(f"require_eval must be true or false, got {values['require_eval']!r}")
        for key in ("exclude_titles", "exclude_terminations"):
            if key in values:
                values[key] = _string_tuple(key, values[key])
        return cls(**values)

    def to_dict(self) -> dict[str, Any]:
        """Plain values for the manifest and YAML; ``from_mapping`` reads it back."""
        return {
            "elo_above": self.elo_above,
            "min_estimated_seconds": self.min_estimated_seconds,
            "increment_factor": self.increment_factor,
            "correspondence": self.correspondence,
            "require_eval": self.require_eval,
            "exclude_titles": list(self.exclude_titles),
            "exclude_terminations": list(self.exclude_terminations),
        }


def _elo(headers: Mapping[str, str], tag: str) -> int | None:
    value = headers.get(tag, "")
    return int(value) if value.isdigit() else None


def discard_reason(filters: Filters, game: RawGame) -> str | None:
    """The first of ``REASONS`` that rules the game out, or ``None`` if it is kept."""
    headers = game.headers
    if (
        headers.get("Variant", "Standard") != "Standard"
        or "FEN" in headers
        or headers.get("SetUp") == "1"
    ):
        return "not_standard"
    if game_id(headers) is None:
        return "no_site"
    white, black = _elo(headers, "WhiteElo"), _elo(headers, "BlackElo")
    if white is None or black is None:
        return "elo_missing"
    if min(white, black) <= filters.elo_above:
        return "elo_too_low"
    if {headers.get("WhiteTitle"), headers.get("BlackTitle")} & set(filters.exclude_titles):
        return "bot"
    time_control = headers.get("TimeControl", "")
    if time_control == "-":
        if filters.correspondence == "drop":
            return "correspondence"
    else:
        seconds = estimated_seconds(time_control, filters.increment_factor)
        if seconds is None:
            return "time_control_unknown"
        if seconds < filters.min_estimated_seconds:
            return "bullet"
    if headers.get("Result") not in RESULTS:
        return "result"
    if headers.get("Termination") in filters.exclude_terminations:
        return "termination"
    if filters.require_eval and not game.has_eval:
        return "no_eval"
    return None
