"""Command line entry point: ``python -m chess_engine.uci``."""

from collections.abc import Sequence
from typing import TextIO


def main(
    argv: Sequence[str] | None = None,
    input_stream: TextIO | None = None,
    output_stream: TextIO | None = None,
) -> None:
    raise NotImplementedError


if __name__ == "__main__":
    main()
