"""Convert the opening move sequences into one FEN per line.

Usage (from any directory):

    uv run python scripts/build_openings.py

Reads ``openings/openings.txt`` (``name: SAN moves``, ``#`` comments) and writes
``openings/openings.epd`` with full six-field FENs, which ``fastchess`` accepts
as an EPD book.
"""

from pathlib import Path

import chess

OPENINGS_DIR = Path(__file__).resolve().parents[1] / "openings"


def build_fens(source: str) -> list[str]:
    """Positions reached by each line of the source.

    Raises:
        ValueError: a move is illegal or ambiguous.
    """
    fens = []
    for line in source.splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        board = chess.Board()
        for san in line.partition(":")[2].split():
            board.push_san(san)
        fens.append(board.fen())
    return fens


def main() -> None:
    fens = build_fens((OPENINGS_DIR / "openings.txt").read_text(encoding="utf-8"))
    target = OPENINGS_DIR / "openings.epd"
    target.write_text("".join(f"{fen}\n" for fen in fens), encoding="utf-8", newline="\n")
    print(f"Wrote {len(fens)} positions to {target}")


if __name__ == "__main__":
    main()
