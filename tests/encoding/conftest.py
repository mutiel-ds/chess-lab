import random

import chess
import pytest

# Positions that random games rarely reach: promotions (with captures, both colors),
# en passant, and partial castling rights.
SPECIAL_FENS = [
    "1n2k3/P6P/8/8/8/8/p6p/1N2K3 w - - 0 1",
    "1n2k3/P6P/8/8/8/8/p6p/1N2K3 b - - 0 1",
    "r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R w KQkq - 0 1",
    "r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R b Kq - 0 1",
    "rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3",
    "rnbqkbnr/pppp1ppp/8/8/3Pp3/8/PPP1PPPP/RNBQKBNR b KQkq d3 0 2",
]


def random_game_positions(seed: int, every: int = 5) -> list[chess.Board]:
    """Boards (with move stack) sampled from one random game."""
    rng = random.Random(seed)
    board = chess.Board()
    sampled = []
    while not board.is_game_over():
        if board.ply() % every == 0:
            sampled.append(board.copy())
        board.push(rng.choice(list(board.legal_moves)))
    return sampled


def all_positions() -> list[chess.Board]:
    boards = [chess.Board(fen) for fen in SPECIAL_FENS]
    for board in boards:
        assert board.is_valid(), board.fen()
    for seed in range(20):
        boards.extend(random_game_positions(seed))
    return boards


@pytest.fixture(scope="session")
def positions() -> list[chess.Board]:
    """Mixed set of positions with both colors to move."""
    boards = all_positions()
    assert any(b.turn == chess.BLACK for b in boards)
    return boards
