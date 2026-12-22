"""Split a decompressed PGN byte stream into games without building ``python-chess`` games.

A dump has millions of games and almost all are discarded from their headers, so this only
finds the boundaries and parses the ``[Tag "value"]`` lines. The original bytes of every game
are kept (``RawGame.raw``) so that what is stored is exactly what Lichess published.

A game is its header lines followed by everything up to the next header line. The blank line
between headers and movetext counts as the start of the body, so a game without movetext is
still separated from the next one. Lichess writes the movetext on a single line, so a line that
starts with ``[`` after the headers is always the first header of the next game.
"""

from collections.abc import Iterator
from dataclasses import dataclass
from typing import BinaryIO

RESULT_TOKENS = (b"1-0", b"0-1", b"1/2-1/2", b"*")
EVAL_MARKER = b"[%eval"


class PgnFormatError(ValueError):
    """The stream is not a sequence of PGN games."""


class TruncatedDumpError(PgnFormatError):
    """The stream ends in the middle of a game."""


@dataclass
class RawGame:
    """One game: parsed headers, its original bytes and its movetext."""

    headers: dict[str, str]
    raw: bytes  # header lines, blank line, movetext, blank line: exactly as read
    movetext: bytes

    @property
    def has_eval(self) -> bool:
        """Whether the movetext carries at least one Stockfish ``[%eval ...]`` comment."""
        return EVAL_MARKER in self.movetext


def parse_header_line(line: bytes) -> tuple[str, str] | None:
    """``[Tag "value"]`` as ``(tag, value)``; ``None`` for a line that is not a complete tag."""
    text = line.strip()
    if not (text.startswith(b"[") and text.endswith(b"]")):
        return None
    tag, _, rest = text[1:-1].partition(b" ")
    if len(rest) >= 2 and rest.startswith(b'"') and rest.endswith(b'"'):
        rest = rest[1:-1]
    return tag.decode("utf-8", errors="replace"), rest.decode("utf-8", errors="replace")


def _lines(stream: BinaryIO, chunk_size: int) -> Iterator[bytes]:
    """Lines of the stream, each with its ``\\n`` (the last one may lack it)."""
    pending = b""
    while chunk := stream.read(chunk_size):
        *complete, pending = (pending + chunk).split(b"\n")
        for line in complete:
            yield line + b"\n"
    if pending:
        yield pending


def _build(header_lines: list[bytes], body_lines: list[bytes]) -> RawGame:
    headers: dict[str, str] = {}
    for line in header_lines:
        parsed = parse_header_line(line)
        if parsed is not None:
            headers[parsed[0]] = parsed[1]
    lines = header_lines + body_lines
    raw = b"".join(lines)
    if not raw.endswith(b"\n"):
        raw += b"\n"
    if lines[-1].strip():
        raw += b"\n"  # always leave a blank line between games
    return RawGame(headers, raw, b"".join(body_lines).strip())


def _check_complete(game: RawGame) -> None:
    if not game.movetext.endswith(RESULT_TOKENS):
        site = game.headers.get("Site", "unknown site")
        raise TruncatedDumpError(
            f"the stream ends in the middle of a game ({site}): its movetext has no result"
        )


def split_games(stream: BinaryIO, chunk_size: int = 1 << 20) -> Iterator[RawGame]:
    """Yield the games of a PGN byte stream, in order.

    Raises:
        PgnFormatError: text that is not a header before the first game.
        TruncatedDumpError: the last game is incomplete (a cut file or connection that the
            decompressor did not report: zstd ends a truncated frame silently).
    """
    header_lines: list[bytes] = []
    body_lines: list[bytes] = []
    for line in _lines(stream, chunk_size):
        if line.startswith(b"["):
            if body_lines:
                yield _build(header_lines, body_lines)
                header_lines, body_lines = [], []
            header_lines.append(line)
        elif header_lines:
            body_lines.append(line)
        elif line.strip():
            raise PgnFormatError(f"text before the first header: {line[:60]!r}")
    if header_lines:
        game = _build(header_lines, body_lines)
        _check_complete(game)
        yield game
