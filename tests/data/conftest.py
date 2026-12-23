"""Synthetic Lichess dumps and a local HTTP server with injectable network faults."""

import io
import threading
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
import zstandard

from chess_engine.data.rawgames import RawGame, split_games

MOVES = [("e4", "e5"), ("Nf3", "Nc6"), ("Bb5", "a6")]


def make_game(
    game_id="aaaaaaaa",
    *,
    white_elo="2200",
    black_elo="2150",
    time_control="300+3",
    result="1-0",
    termination="Normal",
    with_eval=True,
    white_title=None,
    black_title=None,
    variant="Standard",
    extra_headers=(),
):
    """One game as Lichess writes it. A ``None`` Elo or title leaves that tag out."""
    headers = [
        ("Event", "Rated Blitz game"),
        ("Site", f"https://lichess.org/{game_id}"),
        ("Date", "2026.09.01"),
        ("White", "Zoë"),
        ("Black", "bob"),
        ("Result", result),
        ("UTCDate", "2026.09.01"),
        ("UTCTime", "00:00:01"),
        ("WhiteElo", white_elo),
        ("BlackElo", black_elo),
        ("WhiteRatingDiff", "+5"),
        ("BlackRatingDiff", "-5"),
        ("WhiteTitle", white_title),
        ("BlackTitle", black_title),
        ("Variant", variant),
        ("TimeControl", time_control),
        ("ECO", "C60"),
        ("Opening", "Ruy Lopez"),
        ("Termination", termination),
        *extra_headers,
    ]
    lines = [f'[{tag} "{value}"]' for tag, value in headers if value is not None]
    parts = []
    for number, (white, black) in enumerate(MOVES, start=1):
        if with_eval:
            parts.append(f"{number}. {white} {{ [%eval 0.{number}] [%clk 0:05:00] }}")
            parts.append(f"{number}... {black} {{ [%eval 0.{number + 1}] [%clk 0:04:59] }}")
        else:
            parts.append(f"{number}. {white} {number}... {black}")
    # The movetext always ends with a valid token, even when the Result tag is odd.
    token = result if result in ("1-0", "0-1", "1/2-1/2", "*") else "*"
    movetext = " ".join([*parts, token])
    return "\n".join(lines) + "\n\n" + movetext + "\n\n"


def to_raw(text: str) -> RawGame:
    (game,) = split_games(io.BytesIO(text.encode("utf-8")))
    return game


def raw_game(*args, **kwargs) -> RawGame:
    return to_raw(make_game(*args, **kwargs))


def dump_bytes(games: list[str], frames: int = 1) -> bytes:
    """Compressed dump of whole games; each frame holds a whole number of games."""
    size = -(-len(games) // frames)
    pieces = [games[i : i + size] for i in range(0, len(games), size)]
    return b"".join(
        zstandard.ZstdCompressor().compress("".join(piece).encode("utf-8")) for piece in pieces
    )


@pytest.fixture
def write_dump(tmp_path) -> Callable[..., Path]:
    def write(games: list[str], frames: int = 1, name: str = "dump.pgn.zst") -> Path:
        path = tmp_path / name
        path.write_bytes(dump_bytes(games, frames))
        return path

    return write


@dataclass
class Plan:
    """What the fake server does. Lists are indexed by request number (0, 1, ...)."""

    payload: bytes
    etag: str | None = '"v1"'
    etags: dict[int, str] = field(default_factory=dict)
    last_modified: str | None = None
    last_modifieds: dict[int, str] = field(default_factory=dict)
    cuts: list[int | None] = field(default_factory=list)  # body bytes sent before cutting
    statuses: dict[int, int] = field(default_factory=dict)
    content_ranges: dict[int, str | None] = field(default_factory=dict)  # None omits the header
    honor_range: bool = True
    send_length: bool = True
    requests: list[dict] = field(default_factory=list)


def _handler(plan: Plan):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            pass

        def do_GET(self):
            index = len(plan.requests)
            plan.requests.append({"headers": dict(self.headers.items()), "path": self.path})
            if index in plan.statuses:
                self.send_error(plan.statuses[index])
                return
            body = plan.payload
            start = 0
            range_header = self.headers.get("Range")
            partial = plan.honor_range and range_header is not None
            if partial:
                start = int(range_header.removeprefix("bytes=").removesuffix("-"))
                body = body[start:]
                self.send_response(206)
                total = len(plan.payload)
                content_range = plan.content_ranges.get(index, f"bytes {start}-{total - 1}/{total}")
                if content_range is not None:
                    self.send_header("Content-Range", content_range)
            else:
                self.send_response(200)
            etag = plan.etags.get(index, plan.etag)
            if etag is not None:
                self.send_header("ETag", etag)
            modified = plan.last_modifieds.get(index, plan.last_modified)
            if modified is not None:
                self.send_header("Last-Modified", modified)
            self.send_header("Content-Type", "application/zstd")
            if plan.send_length:
                self.send_header("Content-Length", str(len(body)))
            else:
                self.send_header("Connection", "close")
            self.end_headers()
            cut = plan.cuts[index] if index < len(plan.cuts) else None
            self.wfile.write(body if cut is None else body[:cut])
            self.wfile.flush()
            self.close_connection = True

    return Handler


@pytest.fixture
def serve() -> Iterator[Callable[..., tuple[str, Plan]]]:
    servers = []

    def start(payload: bytes, **options) -> tuple[str, Plan]:
        plan = Plan(payload=payload, **options)
        server = ThreadingHTTPServer(("127.0.0.1", 0), _handler(plan))
        threading.Thread(target=server.serve_forever, daemon=True).start()
        servers.append(server)
        return f"http://127.0.0.1:{server.server_port}/dump.pgn.zst", plan

    yield start
    for server in servers:
        server.shutdown()
        server.server_close()


# --- datasets of positions (step 5) -----------------------------------------------------------


@pytest.fixture(scope="session")
def train_specs():
    from dataset_helpers import random_specs, special_specs

    return special_specs() + random_specs(100, 6)


@pytest.fixture(scope="session")
def train_dir(tmp_path_factory, train_specs):
    """A built train dataset: special games (castling, en passant, promotions...) plus random."""
    from dataset_helpers import write_specs

    from chess_engine.data.build import build_dataset

    root = tmp_path_factory.mktemp("train")
    pgn = write_specs(root / "train.pgn.zst", train_specs)
    return build_dataset(pgn, root / "lichess_train", partition="train")
