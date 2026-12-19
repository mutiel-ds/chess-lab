import importlib.util
from pathlib import Path

import chess.pgn
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]


def load_script():
    spec = importlib.util.spec_from_file_location("arena_script", ROOT / "scripts" / "arena.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def config(**overrides):
    data = {
        "seed": 1,
        "players": [{"type": "random"}, {"type": "random"}],
        "openings": "openings/openings.epd",
        "pairs": 3,
        "control": "sin límite: jugadores sin búsqueda",
    }
    data.update(overrides)
    return data


def write(tmp_path, data):
    path = tmp_path / "match.yaml"
    path.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")
    return path


def read_games(path):
    games = []
    with path.open(encoding="utf-8") as stream:
        while (game := chess.pgn.read_game(stream)) is not None:
            games.append(game)
    return games


def test_random_match_writes_readable_pgn_and_summary(tmp_path, capsys):
    out = tmp_path / "out"

    assert load_script().main([str(write(tmp_path, config())), "--output-dir", str(out)]) == 0

    games = read_games(out / "games.pgn")
    assert len(games) == 6
    points = {}
    for game in games:
        assert not game.errors
        assert game.end().board().outcome(claim_draw=True) is not None
        white, black = game.headers["White"], game.headers["Black"]
        score = {"1-0": 1, "0-1": 0, "1/2-1/2": 0.5}[game.headers["Result"]]
        points[white] = points.get(white, 0) + score
        points[black] = points.get(black, 0) + 1 - score
    assert len(points) == 2
    assert sum(points.values()) == 6

    summary = (out / "summary.txt").read_text(encoding="utf-8")
    assert summary in capsys.readouterr().out
    assert "Partidas: 6 (3 pares)" in summary
    assert "Control: sin límite: jugadores sin búsqueda" in summary
    assert "Tablas reclamadas: sí" in summary


def test_runs_are_reproducible(tmp_path):
    path = write(tmp_path, config())
    script = load_script()

    script.main([str(path), "--output-dir", str(tmp_path / "a")])
    script.main([str(path), "--output-dir", str(tmp_path / "b")])

    first, second = (tmp_path / name / "games.pgn" for name in "ab")
    assert first.read_bytes() == second.read_bytes()


def test_example_config_is_valid():
    settings = load_script().load_config(ROOT / "configs" / "arena" / "random_vs_random.yaml")

    assert settings["pairs"] >= 50
    assert settings["claim_draws"] is True


@pytest.mark.parametrize(
    "bad",
    [
        {"claim_draw": False},
        {"players": [{"type": "random"}]},
        {"pairs": None},
    ],
)
def test_bad_configs_are_rejected(tmp_path, bad):
    data = {k: v for k, v in config(**bad).items() if v is not None}

    with pytest.raises(ValueError):
        load_script().load_config(write(tmp_path, data))
