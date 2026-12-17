import chess
import pytest

from chess_engine.players.registry import create_player


def test_random_player_with_its_seed():
    player = create_player({"type": "random", "seed": 7}, default_seed=1)

    assert player.name == "random(seed=7)"
    assert player.select_move(chess.Board()) in chess.Board().legal_moves


def test_default_seed_is_used_when_none_is_given():
    assert create_player({"type": "random"}, default_seed=5).name == "random(seed=5)"


def test_name_can_be_overridden():
    player = create_player({"type": "random", "name": "baseline"}, default_seed=1)

    assert player.name == "baseline"


def test_spec_is_not_modified():
    spec = {"type": "random", "name": "x"}

    create_player(spec, default_seed=1)

    assert spec == {"type": "random", "name": "x"}


@pytest.mark.parametrize(
    ("spec", "message"),
    [
        ({"type": "stockfish"}, "Unknown player type"),
        ({}, "Unknown player type"),
        ({"type": "random", "depth": 3}, "Invalid options"),
    ],
)
def test_bad_specs_are_rejected(spec, message):
    with pytest.raises(ValueError, match=message):
        create_player(spec, default_seed=1)
