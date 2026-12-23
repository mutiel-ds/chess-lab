"""The network player in the registry, the UCI command line, fastchess configs and start-up."""

import io
import subprocess
import sys
from pathlib import Path

import chess
import chess.engine
import pytest

from chess_engine.eval import fastchess
from chess_engine.players.network_player import NetworkPlayer
from chess_engine.players.registry import create_player
from chess_engine.uci.__main__ import main

TIMEOUT_SECONDS = 60.0


def spec(checkpoint, **options):
    return {"type": "network", "checkpoint": str(checkpoint), "device": "cpu", **options}


# --- registry ---------------------------------------------------------------------------------


def test_registry_builds_a_network_player(tiny_checkpoint):
    player = create_player(spec(tiny_checkpoint), default_seed=1)

    assert isinstance(player, NetworkPlayer)
    assert player.name == "network(tiny)"
    assert player.select_move(chess.Board()) in chess.Board().legal_moves


def test_registry_options_are_passed(tiny_checkpoint):
    player = create_player(spec(tiny_checkpoint, temperature=0.5, seed=7), default_seed=1)

    assert player.name == "network(tiny,T=0.5,seed=7)"


def test_the_experiment_seed_is_the_default_seed_of_the_sampling(tiny_checkpoint):
    board = chess.Board()
    one = create_player(spec(tiny_checkpoint, temperature=50.0), default_seed=11)
    two = create_player(spec(tiny_checkpoint, temperature=50.0), default_seed=11)
    other = create_player(spec(tiny_checkpoint, temperature=50.0), default_seed=12)

    first = [one.select_move(board) for _ in range(30)]

    assert first == [two.select_move(board) for _ in range(30)]
    assert first != [other.select_move(board) for _ in range(30)]


def test_registry_name_can_be_overridden(tiny_checkpoint):
    assert create_player(spec(tiny_checkpoint, name="net0"), default_seed=1).name == "net0"


def test_registry_requires_the_checkpoint():
    with pytest.raises(ValueError, match="checkpoint"):
        create_player({"type": "network"}, default_seed=1)


def test_registry_missing_file_is_a_clear_error(tmp_path):
    with pytest.raises(ValueError, match="not found") as error:
        create_player(spec(tmp_path / "gone.pt"), default_seed=1)

    assert "gone.pt" in str(error.value)


@pytest.mark.parametrize(
    "bad",
    [{"temperature": -1.0}, {"depth": 3}, {"device": "tpu"}],
)
def test_registry_rejects_bad_options(tiny_checkpoint, bad):
    with pytest.raises(ValueError):
        create_player(spec(tiny_checkpoint, **bad), default_seed=1)


def test_other_players_do_not_accept_the_network_options(tiny_checkpoint):
    for kind in ("random", "alphabeta"):
        with pytest.raises(ValueError, match="checkpoint"):
            create_player({"type": kind, "checkpoint": str(tiny_checkpoint)}, default_seed=1)


# --- python -m chess_engine.uci -----------------------------------------------------------------


def run(*args, commands="uci\nquit\n"):
    output = io.StringIO()
    main(list(args), io.StringIO(commands), output)
    return output.getvalue().splitlines()


def test_cli_network_player(tiny_checkpoint):
    lines = run("--player", "network", "--checkpoint", str(tiny_checkpoint), "--device", "cpu")

    assert "id name chess-lab network(tiny)" in lines


def test_cli_network_player_plays_a_legal_move(tiny_checkpoint):
    (line,) = run(
        "--player", "network", "--checkpoint", str(tiny_checkpoint), "--device", "cpu",
        commands="position startpos moves e2e4\ngo\nquit\n",
    )  # fmt: skip

    board = chess.Board()
    board.push_uci("e2e4")
    assert chess.Move.from_uci(line.removeprefix("bestmove ")) in board.legal_moves


def test_cli_temperature_and_seed_reach_the_player(tiny_checkpoint):
    lines = run(
        "--player", "network", "--checkpoint", str(tiny_checkpoint), "--device", "cpu",
        "--temperature", "0.5", "--seed", "4",
    )  # fmt: skip

    assert "id name chess-lab network(tiny,T=0.5,seed=4)" in lines


def test_cli_network_needs_a_checkpoint(capsys):
    with pytest.raises(SystemExit):
        run("--player", "network")

    assert "error: --player network needs --checkpoint" in capsys.readouterr().err


def test_cli_missing_checkpoint_file(tmp_path, capsys):
    with pytest.raises(SystemExit):
        run("--player", "network", "--checkpoint", str(tmp_path / "gone.pt"), "--device", "cpu")

    assert "gone.pt" in capsys.readouterr().err


def test_cli_unavailable_device_is_a_usage_error(tiny_checkpoint, capsys):
    import torch

    if torch.backends.mps.is_available() and torch.cuda.is_available():
        pytest.skip("no unavailable accelerator here")
    device = "mps" if not torch.backends.mps.is_available() else "cuda"

    with pytest.raises(SystemExit):
        run("--player", "network", "--checkpoint", str(tiny_checkpoint), "--device", device)

    assert "not available" in capsys.readouterr().err


@pytest.mark.parametrize(
    "extra",
    [["--checkpoint", "x.pt"], ["--device", "cpu"], ["--temperature", "0.5"]],
)
@pytest.mark.parametrize("player", ["random", "alphabeta"])
def test_cli_network_options_are_rejected_for_other_players(player, extra, capsys):
    with pytest.raises(SystemExit):
        run("--player", player, *extra)

    assert extra[0] in capsys.readouterr().err


def test_cli_depth_is_rejected_for_the_network_player(tiny_checkpoint, capsys):
    with pytest.raises(SystemExit):
        run("--player", "network", "--checkpoint", str(tiny_checkpoint), "--depth", "2")

    assert "--depth" in capsys.readouterr().err


def test_network_engine_process_plays_legal_moves(tiny_checkpoint):
    command = [
        sys.executable, "-m", "chess_engine.uci", "--player", "network",
        "--checkpoint", str(tiny_checkpoint), "--device", "cpu",
    ]  # fmt: skip
    engine = chess.engine.SimpleEngine.popen_uci(command, timeout=TIMEOUT_SECONDS)
    try:
        assert engine.id["name"] == "chess-lab network(tiny)"
        board = chess.Board()
        for _ in range(8):
            result = engine.play(board, chess.engine.Limit(time=0.1))
            assert result.move is not None
            assert board.is_legal(result.move)
            board.push(result.move)
        engine.quit()
    finally:
        engine.close()


# --- fastchess ------------------------------------------------------------------------------


def test_fastchess_entry_for_the_network_player(tiny_checkpoint):
    entry = {
        "name": "net", "type": "network", "checkpoint": str(tiny_checkpoint),
        "device": "cpu", "temperature": 0.5, "seed": 3,
    }  # fmt: skip

    engine = fastchess.engine_from_spec(entry)

    assert engine.name == "net"
    assert engine.cmd == sys.executable
    assert engine.args == (
        "-m", "chess_engine.uci", "--player", "network",
        "--checkpoint", str(tiny_checkpoint), "--device", "cpu",
        "--temperature", "0.5", "--seed", "3",
    )  # fmt: skip


def test_fastchess_resolves_a_relative_checkpoint_against_the_root(tmp_path, tiny_checkpoint):
    (tmp_path / "checkpoints").mkdir()
    target = tmp_path / "checkpoints" / "m.pt"
    target.write_bytes(tiny_checkpoint.read_bytes())

    engine = fastchess.engine_from_spec(
        {"type": "network", "checkpoint": "checkpoints/m.pt"}, root=tmp_path
    )

    assert engine.args[engine.args.index("--checkpoint") + 1] == str(target)


def test_fastchess_network_entry_needs_an_existing_checkpoint(tmp_path):
    with pytest.raises(
        ValueError, match=r"^network needs a checkpoint \(the path of a \.pt file\)$"
    ):
        fastchess.engine_from_spec({"type": "network"})
    with pytest.raises(ValueError, match="not found"):
        fastchess.engine_from_spec({"type": "network", "checkpoint": str(tmp_path / "x.pt")})


def test_fastchess_rejects_a_checkpoint_path_with_spaces(tmp_path, tiny_checkpoint):
    folder = tmp_path / "with space"
    folder.mkdir()
    target = folder / "m.pt"
    target.write_bytes(tiny_checkpoint.read_bytes())

    with pytest.raises(ValueError, match="spaces"):
        fastchess.engine_from_spec({"type": "network", "checkpoint": str(target)})


def test_fastchess_network_entry_rejects_other_keys(tiny_checkpoint):
    with pytest.raises(ValueError, match="depth"):
        fastchess.engine_from_spec(
            {"type": "network", "checkpoint": str(tiny_checkpoint), "depth": 3}
        )


# --- start-up ---------------------------------------------------------------------------------


def run_python(code):
    return subprocess.run(
        [sys.executable, "-I", "-c", code],
        capture_output=True, text=True, timeout=TIMEOUT_SECONDS, check=False,
    )  # fmt: skip


def test_random_and_alphabeta_players_do_not_import_pytorch():
    code = (
        "import io, sys\n"
        "from chess_engine.players.registry import create_player\n"
        "import chess_engine.players, chess_engine.eval.arena, chess_engine.eval.fastchess\n"
        "create_player({'type': 'random'}, 1)\n"
        "create_player({'type': 'alphabeta'}, 1)\n"
        "from chess_engine.uci.__main__ import main\n"
        "for player in ('random', 'alphabeta'):\n"
        "    main(['--player', player], io.StringIO('uci\\ngo\\nquit\\n'), io.StringIO())\n"
        "assert 'torch' not in sys.modules, 'torch was imported'\n"
    )

    result = run_python(code)

    assert result.returncode == 0, result.stderr


def test_the_network_player_does_import_pytorch(tiny_checkpoint):
    """Guards the test above: it would pass vacuously if torch never got imported at all."""
    code = (
        "import sys\n"
        "from chess_engine.players.registry import create_player\n"
        f"create_player({{'type': 'network', 'checkpoint': {str(tiny_checkpoint)!r}, "
        "'device': 'cpu'}, 1)\n"
        "assert 'torch' in sys.modules\n"
    )

    result = run_python(code)

    assert result.returncode == 0, result.stderr


def test_registry_lists_the_network_type():
    from chess_engine.players.registry import FACTORIES

    assert "network" in FACTORIES


# --- arena and fastchess scripts ------------------------------------------------------------


def load_script(name):
    import importlib.util

    root = Path(__file__).resolve().parents[2]
    spec = importlib.util.spec_from_file_location(f"{name}_script", root / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_arena_plays_a_match_with_the_network_player(tiny_checkpoint, tmp_path):
    import yaml

    config = {
        "seed": 1,
        "players": [spec(tiny_checkpoint, name="tiny_net"), {"type": "random"}],
        "openings": "openings/openings.epd",
        "pairs": 1,
        "control": "test",
    }
    path = tmp_path / "match.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")

    assert load_script("arena").main([str(path), "--output-dir", str(tmp_path / "out")]) == 0

    pgn = (tmp_path / "out" / "games.pgn").read_text(encoding="utf-8")
    assert pgn.count('[Result "') == 2
    assert "tiny_net" in pgn


def test_arena_resolves_a_relative_checkpoint_against_the_repository_root():
    script = load_script("arena")

    resolved = script.resolve_paths({"type": "network", "checkpoint": "checkpoints/m.pt"})

    assert resolved["checkpoint"] == str(script.ROOT / "checkpoints" / "m.pt")
    assert script.resolve_paths({"type": "random"}) == {"type": "random"}


def test_committed_network_configs_are_valid():
    root = Path(__file__).resolve().parents[2]

    arena = load_script("arena").load_config(root / "configs" / "arena" / "network_vs_random.yaml")
    match = load_script("fastchess_match").load_config(
        root / "configs" / "fastchess" / "network_vs_random.yaml"
    )

    assert arena["players"][0]["type"] == "network"
    assert match["engines"][0]["type"] == "network"
    assert arena["players"][0]["checkpoint"] == match["engines"][0]["checkpoint"]


def test_cli_help_describes_the_network_options(capsys):
    with pytest.raises(SystemExit):
        run("--help")

    text = " ".join(capsys.readouterr().out.split())
    assert "--checkpoint CHECKPOINT checkpoint of the network player" in text
    assert "--device DEVICE device of the network player: auto (default), cpu, cuda, mps" in text
    assert (
        "--temperature TEMPERATURE sampling temperature of the network player; "
        "0 (default) plays the best move" in text
    )


def test_cli_option_of_another_player_names_the_owner(capsys):
    with pytest.raises(SystemExit):
        run("--player", "network", "--checkpoint", "x.pt", "--depth", "2")

    assert "--depth only applies to --player alphabeta, not to network" in capsys.readouterr().err


def test_registry_device_defaults_to_auto(tiny_checkpoint, monkeypatch):
    import torch

    from chess_engine.players import network_player

    requested = []

    def fake_resolve(name):
        requested.append(name)
        return torch.device("cpu")

    monkeypatch.setattr(network_player, "resolve_device", fake_resolve)

    create_player({"type": "network", "checkpoint": str(tiny_checkpoint)}, default_seed=1)

    assert requested == ["auto"]


def test_fastchess_relative_checkpoint_without_a_root_is_relative_to_the_cwd(
    tmp_path, tiny_checkpoint, monkeypatch
):
    (tmp_path / "m.pt").write_bytes(tiny_checkpoint.read_bytes())
    monkeypatch.chdir(tmp_path)

    engine = fastchess.engine_from_spec({"type": "network", "checkpoint": "m.pt"})

    assert engine.args[engine.args.index("--checkpoint") + 1] == "m.pt"
