import importlib.util
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = sorted((ROOT / "configs" / "fastchess").glob("*.yaml"))


def load_script():
    spec = importlib.util.spec_from_file_location(
        "fastchess_match_script", ROOT / "scripts" / "fastchess_match.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def config(**overrides):
    data = {
        "engines": [
            {"name": "ab3", "type": "alphabeta", "depth": 3},
            {"name": "sf", "type": "stockfish", "options": {"UCI_Elo": 1320, "Hash": 16}},
        ],
        "tc": "10+0.1",
        "openings": "openings/openings.epd",
        "rounds": 50,
        "concurrency": 4,
        "control": "alfa-beta d=3 contra Stockfish 1320, 10+0.1",
    }
    data.update(overrides)
    return data


def write(tmp_path, data):
    path = tmp_path / "match.yaml"
    path.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")
    return path


@pytest.fixture
def tools_env(tmp_path, monkeypatch):
    for name, var in (("fastchess", "CHESS_LAB_FASTCHESS"), ("stockfish", "CHESS_LAB_STOCKFISH")):
        binary = tmp_path / f"{name}.exe"
        binary.write_text("fake", encoding="utf-8")
        monkeypatch.setenv(var, str(binary))
    return tmp_path


def test_there_are_configs_to_check():
    assert CONFIGS


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: p.name)
def test_every_committed_config_is_valid(path):
    script = load_script()

    loaded = script.load_config(path)

    assert (ROOT / loaded["openings"]).exists()
    assert loaded["rounds"] >= 1


def test_missing_and_unknown_keys_are_reported(tmp_path):
    data = config()
    del data["tc"]
    data["bogus"] = 1

    with pytest.raises(ValueError, match="tc") as error:
        load_script().load_config(write(tmp_path, data))

    assert "bogus" in str(error.value)


def test_config_must_list_two_engines(tmp_path):
    with pytest.raises(ValueError, match="two engines"):
        load_script().load_config(write(tmp_path, config(engines=[{"type": "random"}])))


def test_dry_run_prints_the_command_and_plays_nothing(tools_env, capsys, monkeypatch):
    import subprocess

    def refuse(*args, **kwargs):
        raise AssertionError("dry run must not start processes")

    monkeypatch.setattr(subprocess, "run", refuse)
    path = write(tools_env, config())

    assert load_script().main([str(path), "--dry-run"]) == 0

    out = capsys.readouterr().out
    assert str(tools_env / "fastchess.exe") in out
    assert "option.UCI_Elo=1320" in out
    assert f"cmd={tools_env / 'stockfish.exe'}" in out
    assert "-rounds 50" in out
    assert "-concurrency 4" in out


def test_stockfish_is_not_needed_when_the_match_has_none(tools_env, monkeypatch, capsys):
    monkeypatch.delenv("CHESS_LAB_STOCKFISH")
    monkeypatch.setattr(
        "chess_engine.tools.default_config_path", lambda: tools_env / "nothing.yaml"
    )
    data = config(engines=[{"name": "a", "type": "random"}, {"name": "b", "type": "random"}])

    assert load_script().main([str(write(tools_env, data)), "--dry-run"]) == 0


def test_missing_fastchess_gives_a_clear_error(tools_env, monkeypatch):
    monkeypatch.delenv("CHESS_LAB_FASTCHESS")
    monkeypatch.setattr(
        "chess_engine.tools.default_config_path", lambda: tools_env / "nothing.yaml"
    )

    with pytest.raises(SystemExit) as error:
        load_script().main([str(write(tools_env, config())), "--dry-run"])

    assert "CHESS_LAB_FASTCHESS" in str(error.value)


def test_run_writes_results_to_the_requested_directory(tools_env, monkeypatch, capsys):
    import shutil
    import subprocess

    fixture = ROOT / "tests" / "fixtures" / "fastchess_ab2_vs_ab3.pgn"

    def fake(command, **kwargs):
        pgn = next(p for p in command if p.startswith("file=") and p.endswith(".pgn"))
        shutil.copy(fixture, pgn.removeprefix("file="))
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr(subprocess, "run", fake)
    data = config(
        engines=[
            {"name": "ab2", "type": "alphabeta", "depth": 2},
            {"name": "ab3", "type": "alphabeta"},
        ]
    )
    out = tools_env / "out"

    assert load_script().main([str(write(tools_env, data)), "--output-dir", str(out)]) == 0

    assert (out / "games.pgn").exists()
    assert (out / "command.txt").exists()
    summary = (out / "summary.txt").read_text("utf-8")
    assert "Jugador: ab2" in summary
    assert "Control: alfa-beta d=3 contra Stockfish 1320, 10+0.1" in summary
    assert "Pentanomial [0, 0.5, 1, 1.5, 2]: [0, 2, 0, 0, 0]" in capsys.readouterr().out
