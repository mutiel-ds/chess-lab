"""Hand-written and random games, and an independent replay, for the dataset tests.

Everything here goes through ``python-chess`` only, never through the code under test, so the
tests compare the dataset against a second, independent path to the same numbers.
"""

import random
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import NamedTuple

import chess
import zstandard


def _sans(text: str) -> list[str]:
    return text.split()


# Each game starts from the standard position (the reader rejects anything else).
EN_PASSANT_WHITE = _sans("e4 a6 e5 d5 exd6 Nf6 Nf3 Nc6 Be2 exd6 O-O Be7 d4 O-O")
CASTLE_QUEENSIDE = _sans("d4 d5 Nc3 Nc6 Bf4 Bf5 Qd2 Qd7 O-O-O O-O-O Kb1 Kb8")
EN_PASSANT_BLACK = _sans("a3 d5 a4 d4 e4 dxe3 fxe3 e6")
WHITE_UNDERPROMOTION = _sans("e4 d5 exd5 c6 dxc6 Nf6 cxb7 Nbd7 bxa8=N Nb6 Nc3 Nxa8")
BLACK_PROMOTIONS = _sans("a3 h5 a4 h4 a5 h3 a6 hxg2 axb7 gxh1=N bxa8=Q Nf6")
BLACK_QUEEN_PROMOTION = _sans("a3 h5 a4 h4 a5 h3 a6 hxg2 axb7 gxh1=Q bxa8=R Nf6")
# 26 rounds of knight moves: positions repeat and the halfmove clock goes past 100.
KNIGHT_SHUFFLE = _sans("Nf3 Nf6 Ng1 Ng8") * 26
# The evaluation of each position is in the comment of the move before it.
EVAL_GAME = _sans("e4 e5 Nf3 Nc6 Bb5 a6")
EVAL_COMMENTS: list[str | None] = ["0.30", "0.25", "-0.10", "#3", "#-2", "0.99"]

SPECIAL_GAMES: dict[str, list[str]] = {
    "enpassw1": EN_PASSANT_WHITE,
    "castleq1": CASTLE_QUEENSIDE,
    "enpassb1": EN_PASSANT_BLACK,
    "underprw": WHITE_UNDERPROMOTION,
    "blackpro": BLACK_PROMOTIONS,
    "blackqpr": BLACK_QUEEN_PROMOTION,
    "shuffle1": KNIGHT_SHUFFLE,
}


def game_text(
    sans: Sequence[str],
    game_id: str,
    result: str = "1-0",
    evals: Sequence[str | None] | None = None,
    termination: str | None = "Normal",
) -> str:
    """One Lichess-style game. ``evals[i]`` goes in the comment of move ``i`` (white's POV)."""
    headers = [
        ("Event", "Rated Blitz game"),
        ("Site", f"https://lichess.org/{game_id}"),
        ("Result", result),
        ("WhiteElo", "2200"),
        ("BlackElo", "2150"),
        ("TimeControl", "300+3"),
        ("Termination", termination),
    ]
    lines = [f'[{tag} "{value}"]' for tag, value in headers if value is not None]
    parts = []
    for ply, san in enumerate(sans):
        move = f"{ply // 2 + 1}. {san}" if ply % 2 == 0 else san
        value = None if evals is None else evals[ply]
        parts.append(move if value is None else f"{move} {{ [%eval {value}] [%clk 0:05:00] }}")
    return "\n".join(lines) + "\n\n" + " ".join([*parts, result]) + "\n\n"


def random_sans(seed: int, plies: int) -> list[str]:
    """A random legal game of at most ``plies`` moves, as SAN."""
    rng = random.Random(seed)
    board = chess.Board()
    sans = []
    while len(sans) < plies and not board.is_game_over():
        move = rng.choice(list(board.legal_moves))
        sans.append(board.san(move))
        board.push(move)
    return sans


def random_evals(seed: int, count: int) -> list[str | None]:
    rng = random.Random(seed)
    return [
        None if rng.random() < 0.1 else f"{rng.randint(-300, 300) / 100:.2f}" for _ in range(count)
    ]


def write_pgn_zst(path: Path, texts: Sequence[str]) -> Path:
    path.write_bytes(zstandard.ZstdCompressor().compress("".join(texts).encode("utf-8")))
    return path


class Spec(NamedTuple):
    """A game: its id, SAN moves, result and the ``[%eval]`` comment of every move."""

    game_id: str
    sans: list[str]
    result: str
    evals: list[str | None]
    termination: str | None = "Normal"  # None leaves the header out

    @property
    def text(self) -> str:
        return game_text(self.sans, self.game_id, self.result, self.evals, self.termination)


def special_specs() -> list[Spec]:
    results = ["1-0", "0-1", "1/2-1/2", "1-0", "0-1", "1-0", "1/2-1/2"]
    return [
        Spec(name, sans, result, random_evals(i, len(sans)))
        for i, ((name, sans), result) in enumerate(zip(SPECIAL_GAMES.items(), results, strict=True))
    ]


def random_specs(first_seed: int, count: int, prefix: str = "rnd") -> list[Spec]:
    specs = []
    for seed in range(first_seed, first_seed + count):
        sans = random_sans(seed, 60)
        result = ("1-0", "0-1", "1/2-1/2")[seed % 3]
        specs.append(Spec(f"{prefix}{seed:05d}", sans, result, random_evals(seed, len(sans))))
    return specs


def write_specs(path: Path, specs: Sequence[Spec]) -> Path:
    return write_pgn_zst(path, [spec.text for spec in specs])


def replay(sans: Sequence[str]) -> Iterator[tuple[chess.Board, chess.Move]]:
    """Each board *before* its move (with the move stack, so repetitions work) and the move."""
    board = chess.Board()
    for san in sans:
        move = board.parse_san(san)
        yield board.copy(), move
        board.push(move)
