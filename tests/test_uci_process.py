"""The adapter as a real engine process, driven by python-chess as a GUI would."""

import sys

import chess
import chess.engine
import pytest

COMMAND = [sys.executable, "-m", "chess_engine.uci", "--player", "random", "--seed", "1"]
# Upper bound for every exchange with the process, so CI can never hang.
TIMEOUT_SECONDS = 30.0


@pytest.fixture
def engine():
    engine = chess.engine.SimpleEngine.popen_uci(COMMAND, timeout=TIMEOUT_SECONDS)
    try:
        yield engine
        if not engine.protocol.returncode.done():  # some tests quit themselves
            engine.quit()
    finally:
        engine.close()  # kills the process if quit did not end it


def test_engine_process_plays_legal_moves(engine):
    board = chess.Board()
    assert engine.id["name"] == "chess-lab random(seed=1)"

    for _ in range(12):
        if board.is_game_over():
            break
        result = engine.play(board, chess.engine.Limit(time=0.1), game="one")
        assert result.move is not None
        assert board.is_legal(result.move)
        board.push(result.move)

    assert board.move_stack
    engine.ping()


def test_engine_process_exits_cleanly_on_quit(engine):
    engine.quit()

    assert engine.protocol.returncode.result() == 0


def test_alphabeta_engine_process_plays_legal_moves():
    command = [sys.executable, "-m", "chess_engine.uci", "--player", "alphabeta", "--depth", "2"]
    engine = chess.engine.SimpleEngine.popen_uci(command, timeout=TIMEOUT_SECONDS)
    try:
        assert engine.id["name"] == "chess-lab alphabeta(d=2,q=1)"
        board = chess.Board()
        for _ in range(6):
            result = engine.play(board, chess.engine.Limit(time=0.1))
            assert result.move is not None
            assert board.is_legal(result.move)
            board.push(result.move)
        engine.quit()
    finally:
        engine.close()
