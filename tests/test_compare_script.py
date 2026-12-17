import importlib.util
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PGN = ROOT / "tests" / "fixtures" / "fastchess_ab2_vs_ab3.pgn"


def load_script():
    spec = importlib.util.spec_from_file_location(
        "compare_games_script", ROOT / "scripts" / "compare_games.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_a_file_compared_with_itself_is_identical(tmp_path, capsys):
    other = tmp_path / "other.pgn"
    shutil.copy(PGN, other)

    assert load_script().main([str(PGN), str(other), "--player", "ab2"]) == 0

    assert "Partidas idénticas: 4 de 4" in capsys.readouterr().out


def test_a_changed_result_is_reported_and_written_to_the_output_file(tmp_path, capsys):
    other = tmp_path / "other.pgn"
    text = PGN.read_text(encoding="utf-8")
    other.write_text(text.replace("White mates} 1-0", "White mates} 1/2-1/2"), encoding="utf-8")
    out = tmp_path / "comparison.txt"

    code = load_script().main([str(PGN), str(other), "--player", "ab2", "--output", str(out)])

    assert code == 0
    report = out.read_text(encoding="utf-8")
    assert "Partidas idénticas: 3 de 4" in report
    assert "resultado distinto" in report
    assert report in capsys.readouterr().out
