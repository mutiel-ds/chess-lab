"""The fastchess wrapper: command line, PGN analysis and process handling."""

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from chess_engine.eval import fastchess
from chess_engine.eval.fastchess import EngineSpec, MatchConfig
from chess_engine.eval.stats import analyze

FIXTURES = Path(__file__).parent / "fixtures"
PGN_AB = FIXTURES / "fastchess_ab2_vs_ab3.pgn"
PGN_TIMEOUTS = FIXTURES / "fastchess_timeouts.pgn"

BINARY = Path("fc") / "fastchess.exe"
OPENINGS = Path("openings") / "openings.epd"
PGN = Path("out") / "games.pgn"


def ours(name, *extra):
    return EngineSpec(
        name=name,
        cmd=sys.executable,
        args=("-m", "chess_engine.uci", *extra),
    )


def config(**overrides):
    data = {
        "engines": (ours("ab2", "--player", "alphabeta", "--depth", "2"), ours("rnd")),
        "tc": "10+0.1",
        "openings": OPENINGS,
        "rounds": 40,
        "concurrency": 4,
    }
    data.update(overrides)
    return MatchConfig(**data)


# --- command line ---------------------------------------------------------------------------


def test_command_starts_with_the_binary_and_is_a_list_of_strings():
    command = fastchess.build_command(BINARY, config(), PGN)

    assert command[0] == str(BINARY)
    assert all(isinstance(part, str) for part in command)


def test_our_engine_is_launched_with_the_current_interpreter():
    command = fastchess.build_command(BINARY, config(), PGN)

    first = command.index("-engine")
    assert command[first : first + 4] == [
        "-engine",
        f"cmd={sys.executable}",
        "args=-m chess_engine.uci --player alphabeta --depth 2",
        "name=ab2",
    ]


def test_each_engine_gets_its_own_engine_block_in_order():
    command = fastchess.build_command(BINARY, config(), PGN)

    positions = [i for i, part in enumerate(command) if part == "-engine"]
    assert len(positions) == 2
    assert command[positions[0] + 3] == "name=ab2"
    assert command[positions[1] + 3] == "name=rnd"


def test_engine_without_args_has_no_args_key():
    spec = EngineSpec(name="sf", cmd="stockfish.exe")
    command = fastchess.build_command(BINARY, config(engines=(spec, ours("b"))), PGN)

    first = command.index("-engine")
    assert command[first : first + 3] == ["-engine", "cmd=stockfish.exe", "name=sf"]


def test_uci_options_become_option_keys_in_order():
    spec = EngineSpec(
        name="sf",
        cmd="stockfish.exe",
        options={"UCI_LimitStrength": True, "UCI_Elo": 1320, "Threads": 1, "Hash": 16},
    )
    command = fastchess.build_command(BINARY, config(engines=(ours("a"), spec)), PGN)

    start = command.index("cmd=stockfish.exe")
    assert command[start : start + 7] == [
        "cmd=stockfish.exe",
        "name=sf",
        "tc=10+0.1",
        "option.UCI_LimitStrength=true",
        "option.UCI_Elo=1320",
        "option.Threads=1",
        "option.Hash=16",
    ]


def test_engine_time_control_overrides_the_shared_one():
    slow = EngineSpec(name="ab4", cmd="py", tc="900+5", options={"Hash": 16})
    command = fastchess.build_command(BINARY, config(engines=(slow, ours("b"))), PGN)

    first = command.index("-engine")
    assert command[first : first + 5] == [
        "-engine",
        "cmd=py",
        "name=ab4",
        "tc=900+5",
        "option.Hash=16",
    ]


def test_engine_with_its_own_time_control_keeps_the_shared_one_for_the_other():
    slow = EngineSpec(name="ab4", cmd="py", tc="900+5")
    command = fastchess.build_command(BINARY, config(engines=(slow, ours("b"))), PGN)

    assert [part for part in command if part.startswith("tc=")] == ["tc=900+5", "tc=10+0.1"]


def test_false_option_is_lowercase():
    spec = EngineSpec(name="sf", cmd="sf.exe", options={"Ponder": False})
    command = fastchess.build_command(BINARY, config(engines=(ours("a"), spec)), PGN)

    assert "option.Ponder=false" in command


def test_time_control_applies_to_both_engines():
    command = fastchess.build_command(BINARY, config(tc="60+0.6"), PGN)

    assert [part for part in command if part.startswith("tc=")] == ["tc=60+0.6", "tc=60+0.6"]


def test_the_shared_time_control_is_never_sent_with_each():
    # fastchess applies -each after the engine blocks: it would overwrite an engine's own tc
    # (seen in a trial: ab_d4 with tc=900+5 still played at 10+0.1).
    command = fastchess.build_command(BINARY, config(), PGN)

    assert "-each" not in command


def test_openings_are_sequential_epd():
    command = fastchess.build_command(BINARY, config(), PGN)

    at = command.index("-openings")
    assert command[at : at + 4] == [
        "-openings",
        f"file={OPENINGS}",
        "format=epd",
        "order=sequential",
    ]


def test_colours_are_swapped_in_every_round():
    command = fastchess.build_command(BINARY, config(), PGN)

    assert command.count("-repeat") == 1


def test_rounds_and_concurrency():
    command = fastchess.build_command(BINARY, config(rounds=50, concurrency=3), PGN)

    assert command[command.index("-rounds") + 1] == "50"
    assert command[command.index("-concurrency") + 1] == "3"


def test_pgn_is_written_fresh_in_san():
    command = fastchess.build_command(BINARY, config(), PGN)

    at = command.index("-pgnout")
    assert command[at : at + 4] == ["-pgnout", f"file={PGN}", "notation=san", "append=false"]


def test_no_stray_state_file_is_autosaved():
    command = fastchess.build_command(BINARY, config(), PGN)

    assert command[command.index("-autosaveinterval") + 1] == "0"


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"rounds": 0}, "rounds"),
        ({"concurrency": 0}, "concurrency"),
        ({"tc": ""}, "tc"),
    ],
)
def test_invalid_match_config_is_rejected(overrides, message):
    with pytest.raises(ValueError, match=message):
        fastchess.build_command(BINARY, config(**overrides), PGN)


def test_two_engines_with_the_same_name_are_rejected():
    with pytest.raises(ValueError, match="name"):
        fastchess.build_command(BINARY, config(engines=(ours("x"), ours("x"))), PGN)


def test_a_match_needs_exactly_two_engines():
    with pytest.raises(ValueError, match="two engines"):
        fastchess.build_command(BINARY, config(engines=(ours("x"),)), PGN)


# --- engines from YAML entries ----------------------------------------------------------------


def test_alphabeta_entry():
    spec = fastchess.engine_from_spec({"name": "ab3", "type": "alphabeta", "depth": 3})

    assert spec == EngineSpec(
        name="ab3",
        cmd=sys.executable,
        args=("-m", "chess_engine.uci", "--player", "alphabeta", "--depth", "3"),
    )


def test_random_entry_with_a_seed():
    spec = fastchess.engine_from_spec({"name": "r", "type": "random", "seed": 7})

    assert spec.args == ("-m", "chess_engine.uci", "--player", "random", "--seed", "7")


def test_entry_without_options_uses_the_adapter_defaults():
    spec = fastchess.engine_from_spec({"name": "ab", "type": "alphabeta"})

    assert spec.args == ("-m", "chess_engine.uci", "--player", "alphabeta")


def test_entry_with_its_own_time_control():
    spec = fastchess.engine_from_spec({"type": "alphabeta", "depth": 4, "tc": "900+5"})

    assert spec.tc == "900+5"
    assert spec.args == ("-m", "chess_engine.uci", "--player", "alphabeta", "--depth", "4")


def test_stockfish_entry_with_its_own_time_control():
    spec = fastchess.engine_from_spec({"type": "stockfish", "tc": "5+0.1"}, stockfish=Path("sf"))

    assert spec.tc == "5+0.1"


def test_name_defaults_to_the_type():
    assert fastchess.engine_from_spec({"type": "random"}).name == "random"


def test_stockfish_entry_uses_the_resolved_binary_and_options():
    spec = fastchess.engine_from_spec(
        {"name": "sf", "type": "stockfish", "options": {"UCI_Elo": 1320, "Hash": 16}},
        stockfish=Path("sf") / "stockfish.exe",
    )

    assert spec.cmd == str(Path("sf") / "stockfish.exe")
    assert spec.args == ()
    assert dict(spec.options) == {"UCI_Elo": 1320, "Hash": 16}


def test_stockfish_entry_without_a_binary_is_an_error():
    with pytest.raises(ValueError, match="stockfish"):
        fastchess.engine_from_spec({"type": "stockfish"})


@pytest.mark.parametrize(
    "entry",
    [
        {"type": "lc0"},
        {},
        {"type": "alphabeta", "detph": 3},
        {"type": "random", "depth": 3},
        {"type": "alphabeta", "options": {"Hash": 16}},
    ],
)
def test_invalid_entries_are_rejected(entry):
    with pytest.raises(ValueError):
        fastchess.engine_from_spec(entry, stockfish=Path("sf.exe"))


# --- reading PGN ------------------------------------------------------------------------------


def test_reads_every_game_with_its_fields():
    games = fastchess.read_games(PGN_AB)

    assert len(games) == 4
    first = games[0]
    assert (first.pair, first.white, first.black) == (1, "ab3", "ab2")
    assert first.result == "1/2-1/2"
    assert first.start_fen == "r1bqkb1r/1ppp1ppp/p1n2n2/4p3/B3P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 2 5"
    assert first.moves[:4] == ("a4c6", "b7c6", "a2a3", "a6a5")
    assert len(first.moves) == 18
    assert first.termination == "normal"
    assert first.detail == "Draw by 3-fold repetition"


def test_detail_of_a_mate():
    games = fastchess.read_games(PGN_AB)

    assert games[2].result == "1-0"
    assert games[2].detail == "White mates"


def test_detail_of_a_time_forfeit():
    games = fastchess.read_games(PGN_TIMEOUTS)

    assert games[0].termination == "time forfeit"
    assert games[0].detail == "White loses on time (37ms overrun)"


def test_moves_are_reported_in_uci_notation_with_castling_as_the_king_move(tmp_path):
    path = tmp_path / "castle.pgn"
    path.write_text(
        '[Round "1"]\n[White "a"]\n[Black "b"]\n[Result "1/2-1/2"]\n'
        '[FEN "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1"]\n[SetUp "1"]\n\n1. O-O O-O-O 1/2-1/2\n',
        encoding="utf-8",
    )

    assert fastchess.read_games(path)[0].moves == ("e1g1", "e8c8")


def test_game_without_a_comment_has_an_empty_detail(tmp_path):
    path = tmp_path / "plain.pgn"
    path.write_text(
        '[Round "1"]\n[White "a"]\n[Black "b"]\n[Result "1-0"]\n\n1. f3 e5 2. g4 Qh4# 0-1\n',
        encoding="utf-8",
    )

    assert fastchess.read_games(path)[0].detail == ""


def test_game_without_fen_starts_from_the_initial_position(tmp_path):
    path = tmp_path / "plain.pgn"
    path.write_text(
        '[Round "1"]\n[White "a"]\n[Black "b"]\n[Result "1/2-1/2"]\n\n1. e4 1/2-1/2\n',
        encoding="utf-8",
    )

    game = fastchess.read_games(path)[0]
    assert game.start_fen == "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"


def test_arena_round_tags_are_grouped_by_pair(tmp_path):
    path = tmp_path / "arena.pgn"
    path.write_text(
        '[Round "3.1"]\n[White "a"]\n[Black "b"]\n[Result "1/2-1/2"]\n\n1. e4 1/2-1/2\n\n'
        '[Round "3.2"]\n[White "b"]\n[Black "a"]\n[Result "1/2-1/2"]\n\n1. e4 1/2-1/2\n',
        encoding="utf-8",
    )

    assert [game.pair for game in fastchess.read_games(path)] == [3, 3]


def test_unfinished_game_is_an_error(tmp_path):
    path = tmp_path / "bad.pgn"
    path.write_text('[Round "1"]\n[White "a"]\n[Black "b"]\n[Result "*"]\n\n1. e4 *\n', "utf-8")

    with pytest.raises(ValueError, match="unfinished"):
        fastchess.read_games(path)


def test_illegal_move_in_the_pgn_is_an_error(tmp_path):
    path = tmp_path / "bad.pgn"
    path.write_text('[Round "1"]\n[White "a"]\n[Black "b"]\n[Result "1-0"]\n\n1. e5 1-0\n', "utf-8")

    with pytest.raises(ValueError, match="e5"):
        fastchess.read_games(path)


# --- pairs and statistics ---------------------------------------------------------------------


def test_pair_points_from_the_point_of_view_of_each_player():
    games = fastchess.read_games(PGN_AB)

    assert fastchess.pair_points(games, "ab2") == (0.5, 0.5)
    assert fastchess.pair_points(games, "ab3") == (1.5, 1.5)


def test_pairs_are_ordered_by_round_whatever_the_order_in_the_file():
    games = fastchess.read_games(PGN_AB)

    assert fastchess.pair_points(list(reversed(games)), "ab3") == (1.5, 1.5)


def test_pair_points_match_what_fastchess_prints():
    # fastchess reported Ptnml(0-2): [0, 2, 0, 0, 0] for ab2 in this very file.
    stats = analyze(fastchess.pair_points(fastchess.read_games(PGN_AB), "ab2"))

    assert stats.pentanomial == (0, 2, 0, 0, 0)


def test_unknown_player_is_an_error():
    with pytest.raises(ValueError, match="nobody"):
        fastchess.pair_points(fastchess.read_games(PGN_AB), "nobody")


def test_a_round_with_one_game_is_an_error():
    games = fastchess.read_games(PGN_AB)[:3]

    with pytest.raises(ValueError, match="round 1"):
        fastchess.pair_points(games, "ab2")


def test_a_round_with_the_same_colour_twice_is_an_error():
    games = fastchess.read_games(PGN_AB)
    broken = [games[0], games[0], games[1], games[2]]

    with pytest.raises(ValueError, match="colours"):
        fastchess.pair_points(broken, "ab2")


def test_abnormal_games_are_the_ones_not_ended_normally():
    assert fastchess.abnormal_games(fastchess.read_games(PGN_AB)) == []
    assert len(fastchess.abnormal_games(fastchess.read_games(PGN_TIMEOUTS))) == 2


def test_summary_has_conditions_counts_and_estimate():
    text = fastchess.format_summary(
        fastchess.read_games(PGN_AB), "ab2", control="d=2 contra d=3, sin reloj"
    )

    assert "Jugador: ab2" in text
    assert "Rival: ab3" in text
    assert "Control: d=2 contra d=3, sin reloj" in text
    assert "Partidas: 4 (2 pares)" in text
    assert "W/D/L: 0/2/2" in text
    assert "Pentanomial [0, 0.5, 1, 1.5, 2]: [0, 2, 0, 0, 0]" in text
    assert "Puntuación: 25.00 %" in text
    assert "Elo:" in text
    assert "Partidas no normales (tiempo, ilegales, caídas): 0" in text


def test_summary_counts_abnormal_games():
    text = fastchess.format_summary(fastchess.read_games(PGN_TIMEOUTS), "ab3", control="x")

    assert "Partidas no normales (tiempo, ilegales, caídas): 2" in text


# --- running the process ----------------------------------------------------------------------


class FakeRun:
    """Stands in for subprocess.run and records how it was called."""

    def __init__(self, returncode=0, stdout="\x1b[1;91mNAME\x1b[0m fake output\n", stderr=""):
        self.calls = []
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr

    def __call__(self, command, **kwargs):
        self.calls.append((command, kwargs))
        pgn = next(part for part in command if part.startswith("file=") and part.endswith(".pgn"))
        Path(pgn.removeprefix("file=")).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(PGN_AB, pgn.removeprefix("file="))
        return subprocess.CompletedProcess(command, self.returncode, self.stdout, self.stderr)


def test_run_uses_an_argument_list_without_a_shell(tmp_path, monkeypatch):
    fake = FakeRun()
    monkeypatch.setattr(subprocess, "run", fake)

    fastchess.run_fastchess(BINARY, config(), tmp_path / "out", control="x", player="ab2")

    command, kwargs = fake.calls[0]
    assert isinstance(command, list)
    assert command[0] == str(BINARY)
    assert not kwargs.get("shell", False)
    assert kwargs["capture_output"] is True
    assert kwargs["text"] is True
    assert kwargs["encoding"] == "utf-8"


def test_fastchess_runs_inside_the_output_directory(tmp_path, monkeypatch):
    # fastchess leaves a config.json in its working directory when it exits.
    fake = FakeRun()
    monkeypatch.setattr(subprocess, "run", fake)

    fastchess.run_fastchess(BINARY, config(), tmp_path / "out", control="x", player="ab2")

    command, kwargs = fake.calls[0]
    assert Path(kwargs["cwd"]) == (tmp_path / "out").resolve()
    pgn = next(p for p in command if p.endswith("games.pgn")).removeprefix("file=")
    assert Path(pgn).is_absolute()


def test_run_writes_the_results_next_to_the_log(tmp_path, monkeypatch):
    monkeypatch.setattr(subprocess, "run", FakeRun())
    out = tmp_path / "nested" / "out"

    result = fastchess.run_fastchess(BINARY, config(), out, control="control", player="ab2")

    assert (out / "games.pgn").exists()
    assert (out / "summary.txt").read_text("utf-8") == result.summary
    assert "Control: control" in result.summary
    assert "fake output" in (out / "fastchess.log").read_text("utf-8")
    assert (out / "command.txt").read_text("utf-8").startswith(str(BINARY))


def test_log_has_no_ansi_colours(tmp_path, monkeypatch):
    monkeypatch.setattr(subprocess, "run", FakeRun())

    fastchess.run_fastchess(BINARY, config(), tmp_path, control="x", player="ab2")

    assert "\x1b" not in (tmp_path / "fastchess.log").read_text("utf-8")


def test_run_returns_the_games_and_the_pair_points(tmp_path, monkeypatch):
    monkeypatch.setattr(subprocess, "run", FakeRun())

    result = fastchess.run_fastchess(BINARY, config(), tmp_path, control="x", player="ab2")

    assert len(result.games) == 4
    assert result.pair_points == (0.5, 0.5)


def test_failing_fastchess_is_reported_with_the_end_of_its_log(tmp_path, monkeypatch):
    monkeypatch.setattr(subprocess, "run", FakeRun(returncode=3, stdout="boom\n", stderr="why\n"))

    with pytest.raises(RuntimeError, match="3") as error:
        fastchess.run_fastchess(BINARY, config(), tmp_path, control="x", player="ab2")

    assert "why" in str(error.value)
    assert (tmp_path / "fastchess.log").exists()


def test_a_stale_pgn_is_never_mistaken_for_a_new_result(tmp_path, monkeypatch):
    def fake(command, **kwargs):
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr(subprocess, "run", fake)
    (tmp_path / "games.pgn").write_text(PGN_AB.read_text("utf-8"), encoding="utf-8")

    with pytest.raises(RuntimeError, match="games.pgn"):
        fastchess.run_fastchess(BINARY, config(), tmp_path, control="x", player="ab2")


# --- the real thing ---------------------------------------------------------------------------


@pytest.mark.external("fastchess")
def test_fastchess_plays_two_random_games(tmp_path):
    from chess_engine.tools import resolve_tool

    engines = (
        fastchess.engine_from_spec({"name": "r1", "type": "random", "seed": 1}),
        fastchess.engine_from_spec({"name": "r2", "type": "random", "seed": 2}),
    )
    match = MatchConfig(
        engines=engines,
        tc="60+1",
        openings=Path(__file__).resolve().parents[1] / "openings" / "openings.epd",
        rounds=1,
        concurrency=1,
    )

    result = fastchess.run_fastchess(
        resolve_tool("fastchess"), match, tmp_path, control="prueba", player="r1"
    )

    assert len(result.games) == 2
    assert len(result.pair_points) == 1
    assert {game.white for game in result.games} == {"r1", "r2"}
    assert fastchess.abnormal_games(result.games) == []


# --- extra checks that came out of the mutation report ----------------------------------------


def test_one_round_and_one_game_at_a_time_is_a_valid_match():
    command = fastchess.build_command(BINARY, config(rounds=1, concurrency=1), PGN)

    assert command[command.index("-rounds") + 1] == "1"
    assert command[command.index("-concurrency") + 1] == "1"


def test_error_messages_say_what_is_wrong():
    with pytest.raises(ValueError, match=r"^tc \(time control\) must not be empty$"):
        fastchess.build_command(BINARY, config(tc=""), PGN)
    with pytest.raises(ValueError, match="at least 1, got 0"):
        fastchess.build_command(BINARY, config(rounds=0), PGN)
    with pytest.raises(ValueError, match="at least 1, got 0"):
        fastchess.build_command(BINARY, config(concurrency=0), PGN)
    with pytest.raises(ValueError, match="different names, both are 'x'"):
        fastchess.build_command(BINARY, config(engines=(ours("x"), ours("x"))), PGN)


def test_stockfish_entry_without_options_has_none():
    spec = fastchess.engine_from_spec({"name": "sf", "type": "stockfish"}, stockfish=Path("sf"))

    assert spec.name == "sf"
    assert dict(spec.options) == {}


def test_engine_entry_errors_name_the_culprit():
    with pytest.raises(ValueError, match=r"Unknown keys for stockfish: \['depth'\]"):
        fastchess.engine_from_spec({"type": "stockfish", "depth": 3}, stockfish=Path("sf"))
    with pytest.raises(
        ValueError, match=r"^stockfish needs a binary path \(see configs/local.example.yaml\)$"
    ):
        fastchess.engine_from_spec({"type": "stockfish"})
    with pytest.raises(
        ValueError,
        match=(
            r"^Unknown engine type 'lc0'; "
            r"known: \['alphabeta', 'random', 'network', 'stockfish'\]$"
        ),
    ):
        fastchess.engine_from_spec({"type": "lc0"})
    with pytest.raises(
        ValueError, match=r"Unknown keys for random: \['depth'\].*accepted: \['seed'\]"
    ):
        fastchess.engine_from_spec({"type": "random", "depth": 3})


def test_game_without_round_tag_is_an_error(tmp_path):
    path = tmp_path / "noround.pgn"
    path.write_text('[White "a"]\n[Black "b"]\n[Result "1-0"]\n\n1. e4 1-0\n', encoding="utf-8")

    with pytest.raises(ValueError, match="Round"):
        fastchess.read_games(path)


def test_game_without_termination_header_has_an_empty_termination(tmp_path):
    path = tmp_path / "plain.pgn"
    path.write_text(
        '[Round "2"]\n[White "a"]\n[Black "b"]\n[Result "1-0"]\n\n1. e4 1-0\n', encoding="utf-8"
    )

    game = fastchess.read_games(path)[0]

    assert game.termination == ""
    assert (game.white, game.black, game.result, game.pair) == ("a", "b", "1-0", 2)


def test_detail_is_everything_after_the_first_time_and_comma(tmp_path):
    path = tmp_path / "comma.pgn"
    path.write_text(
        '[Round "1"]\n[White "a"]\n[Black "b"]\n[Result "1/2-1/2"]\n\n'
        "1. e4 {/0 0.1s} e5 {/0 0.1s, Draw by x, y, 5s, z} 1/2-1/2\n",
        encoding="utf-8",
    )

    assert fastchess.read_games(path)[0].detail == "Draw by x, y, 5s, z"


def test_summary_lists_every_opponent(tmp_path):
    path = tmp_path / "three.pgn"
    path.write_text(
        '[Round "1"]\n[White "a"]\n[Black "b"]\n[Result "1-0"]\n\n1. e4 1-0\n\n'
        '[Round "1"]\n[White "b"]\n[Black "a"]\n[Result "1-0"]\n\n1. e4 1-0\n\n'
        '[Round "2"]\n[White "a"]\n[Black "c"]\n[Result "1-0"]\n\n1. e4 1-0\n\n'
        '[Round "2"]\n[White "c"]\n[Black "a"]\n[Result "1-0"]\n\n1. e4 1-0\n',
        encoding="utf-8",
    )

    text = fastchess.format_summary(fastchess.read_games(path), "a", control="x")

    assert "Rival: b, c\n" in text


def test_summary_text_is_exact_for_the_fixture():
    text = fastchess.format_summary(fastchess.read_games(PGN_AB), "ab3", control="c")

    assert text.splitlines() == [
        "Jugador: ab3",
        "Rival: ab2",
        "Control: c",
        "Partidas: 4 (2 pares)",
        "W/D/L: 2/2/0",
        "Pentanomial [0, 0.5, 1, 1.5, 2]: [0, 0, 0, 2, 0]",
        "Puntuación: 75.00 % (IC 95 %: 19.79 % a 97.33 %, wilson)",
        "Elo: +190.8 (IC 95 %: -243.1 a +624.8; +/- 434.0)",
        "Partidas no normales (tiempo, ilegales, caídas): 0",
    ]
    assert text.endswith("Partidas no normales (tiempo, ilegales, caídas): 0\n")


def test_run_passes_the_arguments_that_keep_the_result_trustworthy(tmp_path, monkeypatch):
    fake = FakeRun()
    monkeypatch.setattr(subprocess, "run", fake)

    fastchess.run_fastchess(BINARY, config(), tmp_path, control="x", player="ab2")

    kwargs = fake.calls[0][1]
    assert kwargs["check"] is False  # the exit code is checked by hand, with the log
    assert kwargs["errors"] == "replace"  # a stray byte in the engine output must not abort


def test_files_are_utf8_with_unix_newlines_and_the_command_ends_in_one(tmp_path, monkeypatch):
    monkeypatch.setattr(subprocess, "run", FakeRun(stdout="línea 1\nlínea 2\n"))

    fastchess.run_fastchess(BINARY, config(), tmp_path, control="x", player="ab2")

    for name in ("command.txt", "fastchess.log", "summary.txt"):
        data = (tmp_path / name).read_bytes()
        assert b"\r" not in data, name
        data.decode("utf-8")
    assert (tmp_path / "command.txt").read_bytes().endswith(b"\n")
    assert (tmp_path / "command.txt").read_bytes().count(b"\n") == 1
    assert (tmp_path / "fastchess.log").read_text("utf-8") == "línea 1\nlínea 2\n"
    assert "Puntuación" in (tmp_path / "summary.txt").read_text("utf-8")


def test_log_keeps_the_text_around_the_colour_codes(tmp_path, monkeypatch):
    monkeypatch.setattr(subprocess, "run", FakeRun(stdout="a\x1b[1;91mb\x1b[0mc\n"))

    fastchess.run_fastchess(BINARY, config(), tmp_path, control="x", player="ab2")

    assert (tmp_path / "fastchess.log").read_text("utf-8") == "abc\n"


def test_failure_message_has_the_last_15_lines_of_the_log(tmp_path, monkeypatch):
    lines = [f"line {n}" for n in range(1, 21)]
    monkeypatch.setattr(subprocess, "run", FakeRun(returncode=1, stdout="\n".join(lines) + "\n"))

    with pytest.raises(RuntimeError) as error:
        fastchess.run_fastchess(BINARY, config(), tmp_path, control="x", player="ab2")

    assert str(error.value).endswith("\n" + "\n".join(lines[-15:]))
    assert "line 5\n" not in str(error.value)


def test_pgn_is_read_as_utf8(tmp_path):
    path = tmp_path / "utf8.pgn"
    path.write_bytes(
        '[Event "Árbol"]\n[Round "1"]\n[White "a"]\n[Black "b"]\n[Result "1-0"]\n\n'
        "1. e4 1-0\n".encode()
    )

    assert fastchess.read_games(path)[0].white == "a"


def test_a_move_comment_without_a_reason_gives_an_empty_detail(tmp_path):
    path = tmp_path / "nodetail.pgn"
    path.write_text(
        '[Round "1"]\n[White "a"]\n[Black "b"]\n[Result "1-0"]\n\n1. e4 {/0 0.1s} 1-0\n',
        encoding="utf-8",
    )

    assert fastchess.read_games(path)[0].detail == ""


def test_command_file_is_utf8_even_when_a_path_is_not_ascii(tmp_path, monkeypatch):
    monkeypatch.setattr(subprocess, "run", FakeRun())
    binary = Path("herramientas") / "Árbol" / "fastchess.exe"

    fastchess.run_fastchess(binary, config(), tmp_path, control="x", player="ab2")

    assert (tmp_path / "command.txt").read_bytes().decode("utf-8").startswith(str(binary))
