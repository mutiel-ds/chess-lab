"""scripts/fetch_games.py: command line around fetch_games."""

import importlib.util
import json
from pathlib import Path

import pytest
import yaml
from conftest import dump_bytes, make_game

ROOT = Path(__file__).resolve().parents[2]


def load_script():
    spec = importlib.util.spec_from_file_location(
        "fetch_games_script", ROOT / "scripts" / "fetch_games.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    monkeypatch.delenv("CHESS_LAB_DATA_DIR", raising=False)


def write_config(tmp_path, quota=3, source="unused", name="sample"):
    path = tmp_path / "cfg.yaml"
    path.write_text(
        yaml.safe_dump({"name": name, "source": source, "quota": quota}), encoding="utf-8"
    )
    return path


def write_dump(tmp_path, count=5):
    dump = tmp_path / "dump.pgn.zst"
    dump.write_bytes(dump_bytes([make_game(f"game{i:04d}") for i in range(count)]))
    return dump


def test_it_writes_the_files_under_raw_in_the_data_dir(tmp_path, capsys):
    dump = write_dump(tmp_path)
    data = tmp_path / "data"

    code = load_script().main(
        [str(write_config(tmp_path)), "--source", str(dump), "--data-dir", str(data)]
    )

    assert code == 0
    assert (data / "raw" / "sample.pgn.zst").is_file()
    manifest = json.loads((data / "raw" / "sample.manifest.json").read_text(encoding="utf-8"))
    assert manifest["selected"] == 3
    out = capsys.readouterr().out
    assert "3/3" in out
    assert "sample.pgn.zst" in out


def test_the_data_dir_comes_from_the_environment_by_default(tmp_path, monkeypatch):
    dump = write_dump(tmp_path)
    monkeypatch.setenv("CHESS_LAB_DATA_DIR", str(tmp_path / "elsewhere"))

    code = load_script().main([str(write_config(tmp_path)), "--source", str(dump)])

    assert code == 0
    assert (tmp_path / "elsewhere" / "raw" / "sample.pgn.zst").is_file()


def test_the_summary_lists_the_discards(tmp_path, capsys):
    dump = tmp_path / "dump.pgn.zst"
    dump.write_bytes(
        dump_bytes([make_game("a0000001"), make_game("a0000002", white_elo="1500")] * 2)
    )

    load_script().main(
        [str(write_config(tmp_path, quota=2)), "--source", str(dump), "--data-dir", str(tmp_path)]
    )

    out = capsys.readouterr().out
    assert "elo_too_low" in out
    assert "examined" in out.lower()


def test_a_short_source_is_reported_loudly_and_exits_with_2(tmp_path, capsys):
    dump = write_dump(tmp_path, count=2)

    code = load_script().main(
        [
            str(write_config(tmp_path, quota=10)),
            "--source",
            str(dump),
            "--data-dir",
            str(tmp_path / "data"),
        ]
    )

    assert code == 2
    assert "INCOMPLETE" in capsys.readouterr().out
    manifest = json.loads(
        (tmp_path / "data" / "raw" / "sample.manifest.json").read_text(encoding="utf-8")
    )
    assert manifest["status"] == "incomplete"


def test_existing_results_are_not_overwritten_without_force(tmp_path, capsys):
    dump = write_dump(tmp_path)
    args = [str(write_config(tmp_path)), "--source", str(dump), "--data-dir", str(tmp_path / "d")]
    script = load_script()
    script.main(args)
    pgn = tmp_path / "d" / "raw" / "sample.pgn.zst"
    first = pgn.stat().st_mtime_ns
    capsys.readouterr()

    code = script.main(args)

    assert code == 0
    assert "already exist" in capsys.readouterr().out
    assert pgn.stat().st_mtime_ns == first


def test_force_overwrites(tmp_path):
    dump = write_dump(tmp_path)
    data = tmp_path / "d"
    script = load_script()
    script.main(
        [str(write_config(tmp_path, quota=2)), "--source", str(dump), "--data-dir", str(data)]
    )

    script.main(
        [
            str(write_config(tmp_path, quota=4)),
            "--source",
            str(dump),
            "--data-dir",
            str(data),
            "--force",
        ]
    )

    manifest = json.loads((data / "raw" / "sample.manifest.json").read_text(encoding="utf-8"))
    assert manifest["selected"] == 4


def test_a_missing_source_is_a_clean_error(tmp_path, capsys):
    code = load_script().main(
        [
            str(write_config(tmp_path)),
            "--source",
            str(tmp_path / "nothing.pgn.zst"),
            "--data-dir",
            str(tmp_path / "d"),
        ]
    )

    assert code == 1
    err = capsys.readouterr().err
    assert "nothing.pgn.zst" in err
    assert "Traceback" not in err


def test_a_bad_config_is_a_clean_error(tmp_path, capsys):
    path = tmp_path / "cfg.yaml"
    path.write_text("name: x\n", encoding="utf-8")

    code = load_script().main([str(path), "--data-dir", str(tmp_path / "d")])

    assert code == 1
    assert "quota" in capsys.readouterr().err


def test_progress_is_printed_while_reading(tmp_path, capsys):
    dump = write_dump(tmp_path, count=12)

    load_script().main(
        [
            str(write_config(tmp_path, quota=12)),
            "--source",
            str(dump),
            "--data-dir",
            str(tmp_path / "d"),
            "--progress-every",
            "5",
        ]
    )

    lines = [line for line in capsys.readouterr().out.splitlines() if "examined" in line.lower()]
    assert len(lines) >= 3
