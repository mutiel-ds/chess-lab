"""Wrapper around the ``fastchess`` binary: command line, process and PGN analysis.

The result is read from the PGN that fastchess writes, not from its text output, and the
statistics are computed with ``eval/stats.py`` over game pairs (same as the Python arena).
"""

import re
import subprocess
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import chess
import chess.pgn

from chess_engine.eval.report import format_elo
from chess_engine.eval.stats import analyze

_ANSI = re.compile(r"\x1b\[[0-9;]*m")
_SCORES = {"1-0": 1.0, "1/2-1/2": 0.5, "0-1": 0.0}


@dataclass(frozen=True)
class EngineSpec:
    name: str
    cmd: str
    args: tuple[str, ...] = ()
    options: Mapping[str, str | int | bool] = field(default_factory=dict)
    """UCI options, sent as ``option.<name>=<value>``."""
    tc: str | None = None
    """Time control of this engine only; the shared one of the match applies if ``None``."""


@dataclass(frozen=True)
class MatchConfig:
    engines: tuple[EngineSpec, ...]
    tc: str
    openings: Path
    rounds: int
    """Rounds; each one is a pair of games from the same opening with colours swapped."""
    concurrency: int


@dataclass(frozen=True)
class PgnGame:
    pair: int
    """Round (fastchess) or pair (arena) the game belongs to, starting at 1."""
    white: str
    black: str
    start_fen: str
    moves: tuple[str, ...]
    """Moves in UCI notation (castling as the king move)."""
    result: str
    termination: str
    """Value of the ``Termination`` header; fastchess writes ``normal`` for a regular end."""
    detail: str
    """Why the game ended, from the last move comment ("White mates"); may be empty."""


@dataclass(frozen=True)
class FastchessRun:
    games: tuple[PgnGame, ...]
    pair_points: tuple[float, ...]
    summary: str


# --- command line -----------------------------------------------------------------------------


def _option_value(value: str | int | bool) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def _engine_args(engine: EngineSpec, shared_tc: str) -> list[str]:
    args = ["-engine", f"cmd={engine.cmd}"]
    if engine.args:
        args.append(f"args={' '.join(engine.args)}")
    args.append(f"name={engine.name}")
    args.append(f"tc={engine.tc or shared_tc}")
    args.extend(f"option.{key}={_option_value(value)}" for key, value in engine.options.items())
    return args


def build_command(binary: Path, config: MatchConfig, pgn: Path) -> list[str]:
    """Command line (a list of arguments, never a shell string) for one match.

    Raises:
        ValueError: the config is not a valid two-engine match.
    """
    if len(config.engines) != 2:
        raise ValueError(f"A match needs two engines, got {len(config.engines)}")
    if config.engines[0].name == config.engines[1].name:
        raise ValueError(f"Engines need different names, both are {config.engines[0].name!r}")
    if config.rounds < 1:
        raise ValueError(f"rounds must be at least 1, got {config.rounds}")
    if config.concurrency < 1:
        raise ValueError(f"concurrency must be at least 1, got {config.concurrency}")
    if not config.tc:
        raise ValueError("tc (time control) must not be empty")

    # No -each: fastchess applies it after the engine blocks and would overwrite their tc.
    command = [str(binary)]
    for engine in config.engines:
        command += _engine_args(engine, config.tc)
    command += [
        "-openings",
        f"file={config.openings}",
        "format=epd",
        "order=sequential",
        "-repeat",
        "-rounds",
        str(config.rounds),
        "-concurrency",
        str(config.concurrency),
        "-pgnout",
        f"file={pgn}",
        "notation=san",
        "append=false",
        "-autosaveinterval",
        "0",
    ]
    return command


_OURS = {
    "alphabeta": ("depth",),
    "random": ("seed",),
    "network": ("checkpoint", "device", "temperature", "seed"),
}


def engine_from_spec(
    spec: Mapping[str, Any], stockfish: Path | None = None, root: Path | None = None
) -> EngineSpec:
    """Engine of a YAML entry: one of ours (via the UCI adapter) or Stockfish.

    A relative ``checkpoint`` is resolved against ``root`` (fastchess runs the engines from its
    output folder, so it has to be an absolute path by then).

    Raises:
        ValueError: unknown type, options the type does not accept, or Stockfish without a path.
    """
    entry = dict(spec)
    kind = entry.pop("type", None)
    name = entry.pop("name", kind)
    tc = entry.pop("tc", None)
    if kind == "stockfish":
        options = entry.pop("options", {})
        if entry:
            raise ValueError(f"Unknown keys for stockfish: {sorted(entry)}")
        if stockfish is None:
            raise ValueError("stockfish needs a binary path (see configs/local.example.yaml)")
        return EngineSpec(name=name, cmd=str(stockfish), options=options, tc=tc)
    if kind not in _OURS:
        raise ValueError(f"Unknown engine type {kind!r}; known: {[*_OURS, 'stockfish']}")
    unknown = sorted(set(entry) - set(_OURS[kind]))
    if unknown:
        raise ValueError(f"Unknown keys for {kind}: {unknown}; accepted: {list(_OURS[kind])}")
    if kind == "network":
        entry["checkpoint"] = _checkpoint_path(entry.get("checkpoint"), root)
    args = ["-m", "chess_engine.uci", "--player", kind]
    for key, value in entry.items():
        args += [f"--{key}", str(value)]
    return EngineSpec(name=name, cmd=sys.executable, args=tuple(args), tc=tc)


def _checkpoint_path(value: object, root: Path | None) -> str:
    if not value:
        raise ValueError("network needs a checkpoint (the path of a .pt file)")
    path = Path(str(value))
    if root is not None and not path.is_absolute():
        path = root / path
    if not path.is_file():
        raise ValueError(f"Checkpoint not found: {path}")
    if any(character.isspace() for character in str(path)):
        # fastchess splits args= on spaces and there is no way to quote them.
        raise ValueError(f"The checkpoint path must not contain spaces (fastchess args): {path}")
    return str(path)


# --- PGN --------------------------------------------------------------------------------------


def read_games(path: Path) -> list[PgnGame]:
    """Every game of a PGN written by fastchess (or by our arena).

    Raises:
        ValueError: a game is unfinished or contains an illegal move.
    """
    games = []
    with path.open(encoding="utf-8") as stream:
        while (game := chess.pgn.read_game(stream)) is not None:
            headers = game.headers
            # python-chess fills in the seven-tag roster, so these always exist.
            white, black = headers["White"], headers["Black"]
            if game.errors:
                raise ValueError(f"{path}: {white} vs {black}: {game.errors[0]}")
            result = headers["Result"]
            if result not in _SCORES:
                raise ValueError(f"{path}: unfinished game {white} vs {black} (result {result})")
            round_tag = headers["Round"].split(".")[0]
            if not round_tag.isdigit():
                raise ValueError(f"{path}: {white} vs {black} has no numeric Round tag")
            board = game.board()
            moves = []
            for move in game.mainline_moves():
                moves.append(board.uci(move))
                board.push(move)
            comments = game.end().comments
            # fastchess comments are "/0 0.036s, Draw by 3-fold repetition"; no comma, no reason.
            detail = comments[-1].partition("s, ")[2] if comments else ""
            games.append(
                PgnGame(
                    pair=int(round_tag),
                    white=white,
                    black=black,
                    start_fen=game.board().fen(),
                    moves=tuple(moves),
                    result=result,
                    termination=headers.get("Termination", ""),
                    detail=detail,
                )
            )
    return games


def _score(game: PgnGame, player: str) -> float:
    white_score = _SCORES[game.result]
    return white_score if game.white == player else 1 - white_score


def pair_points(games: Sequence[PgnGame], player: str) -> tuple[float, ...]:
    """Points of ``player`` in each pair of games, ordered by round.

    Raises:
        ValueError: the player did not play, or a round is not a colour-swapped pair.
    """
    if not any(player in (game.white, game.black) for game in games):
        raise ValueError(f"{player!r} did not play in these games")
    rounds: dict[int, list[PgnGame]] = {}
    for game in games:
        rounds.setdefault(game.pair, []).append(game)
    points = []
    for number in sorted(rounds):
        pair = rounds[number]
        if len(pair) != 2:
            raise ValueError(f"round {number} has {len(pair)} game(s), expected 2")
        if pair[0].white == pair[1].white:
            raise ValueError(f"round {number}: the colours were not swapped")
        points.append(_score(pair[0], player) + _score(pair[1], player))
    return tuple(points)


def abnormal_games(games: Sequence[PgnGame]) -> list[PgnGame]:
    """Games that did not end normally: time forfeits, illegal moves, crashes."""
    return [game for game in games if game.termination != "normal"]


def format_summary(games: Sequence[PgnGame], player: str, *, control: str) -> str:
    """Everything needed to quote a result: conditions, counts and estimate."""
    stats = analyze(pair_points(games, player))
    scores = [_score(game, player) for game in games]
    opponents = {g.black if g.white == player else g.white for g in games}
    lines = [
        f"Jugador: {player}",
        f"Rival: {', '.join(sorted(opponents))}",
        f"Control: {control}",
        f"Partidas: {len(games)} ({stats.pairs} pares)",
        f"W/D/L: {scores.count(1)}/{scores.count(0.5)}/{scores.count(0)}",
        f"Pentanomial [0, 0.5, 1, 1.5, 2]: {list(stats.pentanomial)}",
        f"Puntuación: {100 * stats.score:.2f} % "
        f"(IC 95 %: {100 * stats.score_low:.2f} % a {100 * stats.score_high:.2f} %, "
        f"{stats.elo.method})",
        format_elo(stats.elo),
        f"Partidas no normales (tiempo, ilegales, caídas): {len(abnormal_games(games))}",
    ]
    return "\n".join(lines) + "\n"


# --- process ----------------------------------------------------------------------------------


def run_fastchess(
    binary: Path, config: MatchConfig, output_dir: Path, *, control: str, player: str
) -> FastchessRun:
    """Play the match and leave ``games.pgn``, ``fastchess.log``, ``command.txt`` and
    ``summary.txt`` in ``output_dir``.

    Raises:
        RuntimeError: fastchess failed or wrote no games.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    output_dir = output_dir.resolve()
    pgn = output_dir / "games.pgn"
    pgn.unlink(missing_ok=True)  # never read the games of a previous run
    command = build_command(binary, config, pgn)
    (output_dir / "command.txt").write_text(
        subprocess.list2cmdline(command) + "\n", encoding="utf-8", newline="\n"
    )

    # cwd: fastchess leaves a config.json in its working directory when it exits.
    completed = subprocess.run(
        command,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
        cwd=output_dir,
    )
    log = _ANSI.sub("", completed.stdout + completed.stderr)
    (output_dir / "fastchess.log").write_text(log, encoding="utf-8", newline="\n")
    if completed.returncode != 0:
        tail = "\n".join(log.splitlines()[-15:])
        raise RuntimeError(f"fastchess exited with code {completed.returncode}:\n{tail}")
    if not pgn.is_file():
        raise RuntimeError(f"fastchess wrote no games.pgn in {output_dir}; see fastchess.log")

    games = tuple(read_games(pgn))
    summary = format_summary(games, player, control=control)
    (output_dir / "summary.txt").write_text(summary, encoding="utf-8", newline="\n")
    return FastchessRun(games, pair_points(games, player), summary)
