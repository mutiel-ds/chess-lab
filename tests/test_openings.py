import importlib.util
from pathlib import Path

import chess
import pytest

from chess_engine.eval.openings import load_openings

ROOT = Path(__file__).resolve().parents[1]
EPD = ROOT / "openings" / "openings.epd"
LINES = ROOT / "openings" / "openings.txt"


def load_builder():
    spec = importlib.util.spec_from_file_location(
        "build_openings", ROOT / "scripts" / "build_openings.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_opening_suite_is_valid_distinct_and_unfinished():
    fens = load_openings(EPD)

    assert 30 <= len(fens) <= 50
    positions = set()
    for fen in fens:
        assert len(fen.split()) == 6
        board = chess.Board(fen)
        assert board.is_valid()
        assert not board.is_game_over()
        assert 4 <= board.ply() <= 8
        positions.add(board.epd())
    assert len(positions) == len(fens)


def test_epd_file_matches_the_source_lines():
    builder = load_builder()

    expected = builder.build_fens(LINES.read_text(encoding="utf-8"))

    assert load_openings(EPD) == expected


def test_builder_converts_move_sequences():
    builder = load_builder()

    fens = builder.build_fens("# comment\n\nKing's pawn: e4 e5\n")

    assert fens == ["rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2"]


def test_builder_rejects_an_illegal_move():
    with pytest.raises(ValueError):
        load_builder().build_fens("Broken: e4 e4")


def test_loader_skips_blank_lines(tmp_path):
    path = tmp_path / "o.epd"
    path.write_text(f"\n{chess.STARTING_FEN}\r\n\n", encoding="utf-8")

    assert load_openings(path) == [chess.STARTING_FEN]


@pytest.mark.parametrize(
    ("content", "message"),
    [
        ("", "No openings"),
        ("not a fen\n", "fen"),
        ("8/8/8/8/8/8/8/8 w - - 0 1\n", "Invalid opening position"),
    ],
)
def test_loader_rejects_empty_or_invalid_files(tmp_path, content, message):
    path = tmp_path / "o.epd"
    path.write_text(content, encoding="utf-8")

    with pytest.raises(ValueError, match=message):
        load_openings(path)
