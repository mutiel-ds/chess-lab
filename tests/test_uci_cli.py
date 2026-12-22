"""The ``python -m chess_engine.uci`` command line, called in-process."""

import io

import chess
import pytest

from chess_engine.uci.__main__ import main


def run(*args: str, commands: str = "uci\nquit\n") -> list[str]:
    output = io.StringIO()
    main(list(args), io.StringIO(commands), output)
    return output.getvalue().splitlines()


def test_default_player_is_random():
    assert "id name chess-lab random(seed=0)" in run()


def test_seed_is_passed_to_the_random_player():
    assert "id name chess-lab random(seed=5)" in run("--player", "random", "--seed", "5")


def test_alphabeta_player_with_its_depth():
    lines = run("--player", "alphabeta", "--depth", "2")

    assert "id name chess-lab alphabeta(d=2,q=1)" in lines


def test_alphabeta_default_depth_is_three():
    assert "id name chess-lab alphabeta(d=3,q=1)" in run("--player", "alphabeta")


def test_alphabeta_plays_a_legal_move():
    (line,) = run("--player", "alphabeta", "--depth", "1", commands="go\nquit\n")

    move = chess.Move.from_uci(line.removeprefix("bestmove "))
    assert move in chess.Board().legal_moves


def test_depth_is_rejected_for_the_random_player():
    with pytest.raises(SystemExit):
        run("--player", "random", "--depth", "2")


def test_invalid_depth_is_a_usage_error():
    with pytest.raises(SystemExit):
        run("--player", "alphabeta", "--depth", "0")


def test_unknown_player_is_a_usage_error():
    with pytest.raises(SystemExit):
        run("--player", "stockfish")


def test_help_documents_the_options(capsys):
    with pytest.raises(SystemExit) as exit_info:
        run("--help")

    assert exit_info.value.code == 0
    text = " ".join(capsys.readouterr().out.split())
    assert (
        "--seed SEED seed of the random or network player "
        "--depth DEPTH search depth of alphabeta" in text
    )
    assert "{alphabeta,network,random}" in text
    for option in ("--checkpoint", "--device", "--temperature"):
        assert option in text


def test_unknown_player_lists_the_choices(capsys):
    with pytest.raises(SystemExit):
        run("--player", "stockfish")

    assert "invalid choice: 'stockfish'" in capsys.readouterr().err


def test_invalid_depth_reports_the_reason(capsys):
    with pytest.raises(SystemExit):
        run("--player", "alphabeta", "--depth", "0")

    assert "depth must be at least 1" in capsys.readouterr().err


def test_depth_for_the_random_player_reports_the_reason(capsys):
    with pytest.raises(SystemExit):
        run("--player", "random", "--depth", "2")

    assert "--depth only applies to --player alphabeta" in capsys.readouterr().err
