"""Opening suites: one FEN per line."""

from pathlib import Path

import chess


def load_openings(path: Path) -> list[str]:
    """Read the positions of an opening file, skipping blank lines.

    Raises:
        ValueError: a line is not a valid position, or the file has none.
    """
    fens = []
    for line in path.read_text(encoding="utf-8").splitlines():
        fen = line.strip()
        if not fen:
            continue
        if not chess.Board(fen).is_valid():
            raise ValueError(f"Invalid opening position in {path}: {fen}")
        fens.append(fen)
    if not fens:
        raise ValueError(f"No openings in {path}")
    return fens
