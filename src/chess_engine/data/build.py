"""From stored games to a dataset of positions (docs/decisions/0015).

One position per move played: the board *before* the move, reached by replaying the whole game
from the start (the repetition planes need the history). ``[%eval]`` describes the position
*after* a move, so the evaluation of position ``n`` is read from the comment of move ``n - 1``
(docs/decisions/0012 §2); position 0 has none. Raw evaluations are kept from White's point of
view, with an explicit kind, so nothing needs reprocessing to change the training target.

Memory stays bounded: positions are appended to raw column files as they are produced, in
chunks of ``chunk_positions``, and only turned into ``.npy`` files at the end, a block at a
time. Everything is written inside ``<output>.part`` and renamed once the manifest is in place,
so an interrupted run leaves nothing that looks finished.
"""

import hashlib
import io
import shutil
from collections import deque
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import Future, ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import chess
import chess.pgn
import numpy as np
import zstandard

from chess_engine.data.dataset import (
    COLUMNS,
    EVAL_CP,
    EVAL_MATE,
    EVAL_NONE,
    FORMAT_VERSION,
    MANIFEST,
    PARTITIONS,
    read_manifest,
    write_json_atomic,
)
from chess_engine.data.filters import game_id
from chess_engine.data.identity import hash_packed
from chess_engine.data.lichess import PgnError
from chess_engine.data.packing import pack_planes
from chess_engine.data.partitions import (
    attach_counts,
    check_disjoint,
    count_in_train,
    reference_entry,
)
from chess_engine.data.rawgames import split_games
from chess_engine.encoding.moves import move_to_index
from chess_engine.encoding.planes import encode_board

__all__ = ["EVAL_CP", "EVAL_MATE", "EVAL_NONE", "build_dataset"]

RESULTS = {"1-0": 1, "1/2-1/2": 0, "0-1": -1}  # from White's point of view
PER_POSITION = (  # columns that a game contributes as they are
    "planes",
    "halfmove",
    "repetition",
    "move_index",
    "eval_kind",
    "eval_value",
    "result",
    "time_forfeit",
    "white_to_move",
    "ply",
)
GAMES_PER_TASK = 32
COPY_BLOCK = 1 << 20  # rows per block when turning raw files into .npy

Progress = Callable[[int, int], None]  # (positions, games) written so far
GameRows = dict[str, np.ndarray]


def _eval_of(node: chess.pgn.GameNode) -> tuple[int, int]:
    """``(kind, value)`` of the ``[%eval]`` in ``node``'s comment, from White's point of view."""
    score = node.eval()
    if score is None:
        return EVAL_NONE, 0
    white = score.white()
    mate = white.mate()
    if mate is not None:
        return EVAL_MATE, mate
    return EVAL_CP, int(white.score() or 0)


def game_rows(game: chess.pgn.Game) -> GameRows:
    """All the positions of one game as column arrays (without ``hash``, ``game`` or offsets)."""
    result = RESULTS[game.headers["Result"]]
    time_forfeit = game.headers.get("Termination") == "Time forfeit"
    board = game.board()
    previous: chess.pgn.GameNode = game
    rows: dict[str, list[Any]] = {name: [] for name in COLUMNS}
    legal_counts: list[int] = []
    legal: list[list[int]] = []
    for ply, node in enumerate(game.mainline()):
        move = node.move
        assert move is not None
        bits, halfmove, repetition = pack_planes(encode_board(board))
        indices = sorted(move_to_index(candidate, board.turn) for candidate in board.legal_moves)
        kind, value = _eval_of(previous) if ply > 0 else (EVAL_NONE, 0)

        rows["planes"].append(bits)
        rows["halfmove"].append(halfmove)
        rows["repetition"].append(repetition)
        rows["move_index"].append(move_to_index(move, board.turn))
        rows["eval_kind"].append(kind)
        rows["eval_value"].append(value)
        rows["result"].append(result)
        rows["time_forfeit"].append(time_forfeit)
        rows["white_to_move"].append(board.turn)
        rows["ply"].append(ply)
        legal_counts.append(len(indices))
        legal.append(indices)

        board.push(move)
        previous = node

    count = len(legal_counts)
    arrays: GameRows = {
        name: np.array(rows[name], dtype=COLUMNS[name][0]).reshape((count, *COLUMNS[name][1]))
        for name in COLUMNS
        if name not in ("legal_offsets", "legal_indices", "hash", "game")
    }
    arrays["legal_counts"] = np.array(legal_counts, dtype=np.int64)
    flat = [index for indices in legal for index in indices]
    arrays["legal_indices"] = np.array(flat, dtype=COLUMNS["legal_indices"][0])
    return arrays


def parse_game(text: str) -> chess.pgn.Game:
    """The game in ``text``; ``PgnError`` if python-chess had to cut it at an error."""
    game = chess.pgn.read_game(io.StringIO(text))
    if game is None:
        raise PgnError("a stored game could not be read")
    if game.errors:
        problems = "; ".join(str(error) for error in game.errors)
        raise PgnError(f"game {game.headers['Site']} has PGN errors: {problems}")
    return game


def process_games(texts: list[str]) -> list[tuple[str | None, GameRows]]:
    """Worker entry point: ``(lichess id, rows)`` of each game text, in order."""
    games = [parse_game(text) for text in texts]
    return [(game_id(game.headers), game_rows(game)) for game in games]


def _tasks(pgn: Path, every: int, max_games: int | None) -> Iterator[list[str]]:
    """The taken games (the 1st, the 1 + K-th... up to ``max_games``) as lists of
    ``GAMES_PER_TASK`` texts, read in streaming. The games that are not taken are only split,
    never parsed, and reading stops as soon as the maximum is reached."""
    batch: list[str] = []
    taken = 0
    with pgn.open("rb") as handle:
        reader = zstandard.ZstdDecompressor().stream_reader(handle, read_across_frames=True)
        for number, raw in enumerate(split_games(reader)):
            if number % every:
                continue
            if max_games is not None and taken >= max_games:
                break
            taken += 1
            batch.append(raw.raw.decode("utf-8"))
            if len(batch) == GAMES_PER_TASK:
                yield batch
                batch = []
    if batch:
        yield batch


def _processed(
    pgn: Path, workers: int, every: int, max_games: int | None
) -> Iterator[tuple[str | None, GameRows]]:
    """``process_games`` over the whole file, in order, in this process or in ``workers``."""
    if workers <= 1:
        for task in _tasks(pgn, every, max_games):
            yield from process_games(task)
        return
    pending: deque[Future[list[tuple[str | None, GameRows]]]] = deque()
    context = get_context("spawn")  # the only start method of Windows and macOS
    with ProcessPoolExecutor(max_workers=workers, mp_context=context) as pool:
        try:
            for task in _tasks(pgn, every, max_games):
                pending.append(pool.submit(process_games, task))
                if len(pending) >= 2 * workers:
                    yield from pending.popleft().result()
            while pending:
                yield from pending.popleft().result()
        finally:
            for future in pending:
                future.cancel()


class _ColumnWriter:
    """Appends rows of every column to raw files and later converts them to ``.npy``."""

    def __init__(self, directory: Path) -> None:
        self.directory = directory
        self.files = {name: (directory / f"{name}.bin").open("wb") for name in COLUMNS}
        self.rows = dict.fromkeys(COLUMNS, 0)

    def append(self, name: str, array: np.ndarray) -> None:
        self.files[name].write(np.ascontiguousarray(array).tobytes())
        self.rows[name] += len(array)

    def close(self) -> None:
        for handle in self.files.values():
            handle.close()

    def finish(self) -> dict[str, dict[str, Any]]:
        """Convert every raw file to ``.npy`` (block by block) and describe it."""
        self.close()
        described: dict[str, dict[str, Any]] = {}
        for name, (dtype, row_shape) in COLUMNS.items():
            raw = self.directory / f"{name}.bin"
            shape = (self.rows[name], *row_shape)
            target = self.directory / f"{name}.npy"
            output = np.lib.format.open_memmap(target, mode="w+", dtype=dtype, shape=shape)
            if self.rows[name]:
                source = np.memmap(raw, dtype=dtype, mode="r", shape=shape)
                for start in range(0, self.rows[name], COPY_BLOCK):
                    output[start : start + COPY_BLOCK] = source[start : start + COPY_BLOCK]
                del source
            output.flush()
            del output
            raw.unlink()
            described[name] = {
                "file": target.name,
                "dtype": dtype,
                "shape": list(shape),
                "bytes": target.stat().st_size,
            }
        return described


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()


def _write_columns(
    pgn: Path,
    directory: Path,
    workers: int,
    chunk_positions: int,
    progress: Progress | None,
    every: int,
    max_games: int | None,
) -> tuple[_ColumnWriter, list[str], int, int]:
    """Stream the games into raw column files.

    Returns the writer, the game ids, the positions without evaluation and the games that
    ended on time."""
    writer = _ColumnWriter(directory)
    game_ids: list[str] = []
    seen: set[str] = set()
    positions = 0
    pending = 0
    without_eval = 0
    time_forfeits = 0
    legal_total = 0
    buffered: list[tuple[int, GameRows]] = []

    def flush() -> None:
        nonlocal pending, legal_total, without_eval
        for game_index, rows in buffered:
            count = len(rows["ply"])
            for name in PER_POSITION:
                writer.append(name, rows[name])
            writer.append("legal_indices", rows["legal_indices"])
            offsets = legal_total + np.cumsum(rows["legal_counts"]) - rows["legal_counts"]
            writer.append("legal_offsets", offsets)
            legal_total += int(rows["legal_counts"].sum())
            writer.append("game", np.full(count, game_index, dtype=COLUMNS["game"][0]))
            writer.append("hash", hash_packed(rows["planes"]))
            without_eval += int((rows["eval_kind"] == EVAL_NONE).sum())
        buffered.clear()
        pending = 0

    try:
        for identifier, rows in _processed(pgn, workers, every, max_games):
            if identifier is None:
                raise ValueError("a stored game has no Lichess id in its Site header")
            if identifier in seen:
                raise ValueError(f"game {identifier} appears twice in {pgn.name}")
            seen.add(identifier)
            buffered.append((len(game_ids), rows))
            game_ids.append(identifier)
            time_forfeits += bool(rows["time_forfeit"].any())
            positions += len(rows["ply"])
            pending += len(rows["ply"])
            if pending >= chunk_positions:
                flush()
                if progress is not None:
                    progress(positions, len(game_ids))
        flush()
        if progress is not None:
            progress(positions, len(game_ids))
        writer.append("legal_offsets", np.array([legal_total], dtype=np.int64))
    except BaseException:
        writer.close()
        raise
    return writer, game_ids, without_eval, time_forfeits


def build_dataset(
    pgn: Path,
    output: Path,
    partition: str,
    *,
    reference: Path | None = None,
    workers: int = 1,
    chunk_positions: int = 262_144,
    every: int = 1,
    max_games: int | None = None,
    disjoint_from: Sequence[Path] = (),
    force: bool = False,
    progress: Progress | None = None,
) -> Path:
    """Build the dataset of ``output`` from the stored games ``pgn`` (a ``.pgn.zst``).

    ``partition`` is ``train``, ``val`` or ``test`` and goes into the manifest. A train dataset
    counts how often each position occurs in itself; a val or test dataset gets the same counts
    against ``reference`` (a train dataset) when it is given. ``workers`` > 1 parses and encodes
    games in that many ``spawn`` processes; the output does not depend on it, nor on
    ``chunk_positions``. ``every`` and ``max_games`` take one game in every ``every`` (the 1st,
    the 1 + K-th...) in file order, at most ``max_games``: a pool of games spread over a long
    stretch becomes a smaller partition that is spread over all of it.
    ``progress(positions, games)`` is called after each chunk.

    Returns ``output``. The previous dataset there is kept (``FileExistsError``) unless
    ``force``. The new one must share no game with the datasets ``disjoint_from``; this is
    checked before it replaces anything, so a leak leaves the previous dataset as it was.

    Raises:
        ValueError: ``every`` or ``max_games`` below 1, unknown partition, no games, a game
            without id or repeated, a reference that is not a train dataset.
        SplitOverlapError: a game is also in one of ``disjoint_from``.
        PgnError: a stored game is illegal or unreadable.
    """
    if every < 1:
        raise ValueError(f"every must be at least 1: {every}")
    if max_games is not None and max_games < 1:
        raise ValueError(f"max_games must be at least 1: {max_games}")
    if partition not in PARTITIONS:
        raise ValueError(f"unknown partition {partition!r}; expected one of {PARTITIONS}")
    if partition == "train" and reference is not None:
        raise ValueError("a train dataset counts its own positions; it takes no reference train")
    if reference is not None and read_manifest(reference)["partition"] != "train":
        raise ValueError(f"the reference {reference} is not a train dataset")
    if output.exists() and not force:
        raise FileExistsError(f"{output} already exists (use force to replace it)")

    output.parent.mkdir(parents=True, exist_ok=True)
    part = output.with_name(output.name + ".part")
    old = output.with_name(output.name + ".old")
    for leftover in (part, old):
        shutil.rmtree(leftover, ignore_errors=True)
    part.mkdir()
    try:
        writer, game_ids, without_eval, time_forfeits = _write_columns(
            pgn, part, workers, chunk_positions, progress, every, max_games
        )
        if not game_ids:
            raise ValueError(f"{pgn.name} has no games")
        columns = writer.finish()
        positions = writer.rows["ply"]
        manifest: dict[str, Any] = {
            "format_version": FORMAT_VERSION,
            "name": output.name,
            "partition": partition,
            "source": {
                "file": pgn.name,
                "bytes": pgn.stat().st_size,
                "sha256": _sha256(pgn),
            },
            "selection": {"every": every, "max_games": max_games},
            "games": len(game_ids),
            "positions": positions,
            "positions_without_eval": without_eval,
            "time_forfeit_games": time_forfeits,
            "game_ids": game_ids,
            "columns": columns,
            "bytes": sum(column["bytes"] for column in columns.values()),
        }
        hashes = np.load(part / "hash.npy", mmap_mode="r")
        if partition == "train":
            counts = count_in_train(hashes, hashes)
            attach_counts(part, manifest, counts, None)
            manifest["duplicates"] = {
                "distinct_positions": len(np.unique(hashes)),
                "max_repetitions": int(counts.max()),
            }
        elif reference is not None:
            train_hashes = np.load(reference / "hash.npy", mmap_mode="r")
            counts = count_in_train(hashes, train_hashes)
            del train_hashes
            attach_counts(part, manifest, counts, reference_entry(reference))
        del hashes  # a mapped file cannot be renamed on Windows
        write_json_atomic(part / MANIFEST, manifest)
        check_disjoint([*disjoint_from, part])
        if output.exists():
            output.replace(old)
        part.replace(output)
        shutil.rmtree(old, ignore_errors=True)
    finally:
        shutil.rmtree(part, ignore_errors=True)
    return output
