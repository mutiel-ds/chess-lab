"""Choosing a move from an evaluation: most probable by default, sampled with a temperature."""

import chess
import numpy as np
import pytest

from chess_engine.encoding.moves import move_to_index
from chess_engine.players.evaluation import Evaluation
from chess_engine.players.search import NoSearch

START = chess.Board()
E4, D4, NF3, C4 = (chess.Move.from_uci(uci) for uci in ("e2e4", "d2d4", "g1f3", "c2c4"))
WDL = np.array([0.3, 0.4, 0.3])


def evaluation(moves, priors):
    return Evaluation(moves=tuple(moves), priors=np.array(priors, dtype=np.float64), wdl=WDL)


def sample_many(search, board, ev, count):
    return [search.choose(board, ev) for _ in range(count)]


def test_default_is_the_most_probable_move():
    ev = evaluation([E4, D4, NF3], [0.2, 0.7, 0.1])

    assert NoSearch().choose(START, ev) == D4


def test_the_most_probable_move_is_chosen_whatever_the_order_of_the_moves():
    ev = evaluation([NF3, D4, E4], [0.1, 0.7, 0.2])

    assert NoSearch().choose(START, ev) == D4


def test_ties_go_to_the_lowest_policy_index_whatever_the_order():
    moves = [E4, D4, NF3, C4]
    lowest = min(moves, key=lambda move: move_to_index(move, chess.WHITE))
    for ordering in (moves, moves[::-1], [D4, NF3, C4, E4]):
        ev = evaluation(ordering, [0.25] * 4)

        assert NoSearch().choose(START, ev) == lowest


def test_ties_are_broken_with_the_orientation_of_black():
    board = chess.Board("4k3/8/8/8/8/8/8/R3K2R b - - 0 1")
    black_moves = list(board.legal_moves)
    lowest = min(black_moves, key=lambda move: move_to_index(move, chess.BLACK))
    ev = evaluation(black_moves, [1 / len(black_moves)] * len(black_moves))

    assert NoSearch().choose(board, ev) == lowest


def test_default_choice_does_not_depend_on_the_seed():
    ev = evaluation([E4, D4], [0.4, 0.6])

    assert {NoSearch(seed=seed).choose(START, ev) for seed in range(5)} == {D4}


def test_zero_temperature_does_not_consume_the_random_stream():
    ev = evaluation([E4, D4, NF3], [0.4, 0.35, 0.25])
    used, fresh = NoSearch(0.0, seed=1), NoSearch(0.0, seed=1)
    for _ in range(5):
        used.choose(START, ev)
    used.temperature = fresh.temperature = 1.0

    assert sample_many(used, START, ev, 20) == sample_many(fresh, START, ev, 20)


def test_sampling_is_reproducible_with_the_same_seed():
    ev = evaluation([E4, D4, NF3, C4], [0.25] * 4)

    first = sample_many(NoSearch(1.0, seed=7), START, ev, 40)
    second = sample_many(NoSearch(1.0, seed=7), START, ev, 40)

    assert first == second


def test_sampling_differs_between_seeds():
    ev = evaluation([E4, D4, NF3, C4], [0.25] * 4)

    first = sample_many(NoSearch(1.0, seed=1), START, ev, 40)
    second = sample_many(NoSearch(1.0, seed=2), START, ev, 40)

    assert first != second


def test_the_stream_advances_between_calls():
    ev = evaluation([E4, D4, NF3, C4], [0.25] * 4)

    picks = sample_many(NoSearch(1.0, seed=3), START, ev, 40)

    assert len(set(picks)) > 1


def test_temperature_one_samples_the_priors():
    ev = evaluation([E4, D4], [0.7, 0.3])

    picks = sample_many(NoSearch(1.0, seed=0), START, ev, 4000)

    assert picks.count(E4) / 4000 == pytest.approx(0.7, abs=0.03)


def test_temperature_sharpens_and_flattens_by_the_power_of_one_over_t():
    ev = evaluation([E4, D4], [0.8, 0.2])
    expected_half = 0.8**2 / (0.8**2 + 0.2**2)  # T = 0.5 squares the priors
    expected_two = 0.8**0.5 / (0.8**0.5 + 0.2**0.5)  # T = 2 takes the square root

    half = sample_many(NoSearch(0.5, seed=0), START, ev, 4000)
    two = sample_many(NoSearch(2.0, seed=0), START, ev, 4000)

    assert half.count(E4) / 4000 == pytest.approx(expected_half, abs=0.02)
    assert two.count(E4) / 4000 == pytest.approx(expected_two, abs=0.03)


def test_a_move_with_zero_probability_is_never_sampled():
    ev = evaluation([E4, D4], [1.0, 0.0])

    assert set(sample_many(NoSearch(1.0, seed=0), START, ev, 200)) == {E4}


def test_tiny_temperature_is_the_most_probable_move_without_nan():
    ev = evaluation([E4, D4, NF3], [0.3, 0.45, 0.25])

    assert set(sample_many(NoSearch(1e-12, seed=0), START, ev, 50)) == {D4}


def test_underflowing_priors_still_sample_the_rest():
    ev = evaluation([E4, D4, NF3], [1.0, 1e-320, 0.0])

    assert set(sample_many(NoSearch(1.0, seed=0), START, ev, 100)) == {E4}


@pytest.mark.parametrize("bad", [-0.1, float("nan"), float("inf"), float("-inf")])
def test_invalid_temperatures_are_rejected(bad):
    with pytest.raises(ValueError, match="temperature"):
        NoSearch(bad)


def test_select_move_evaluates_once_and_chooses(forced):
    import torch

    from chess_engine.players.network_evaluator import NetworkEvaluator

    board = chess.Board()
    forced.prefer(D4, chess.WHITE)

    move = NoSearch().select_move(board, NetworkEvaluator(forced, torch.device("cpu")))

    assert move == D4
    assert forced.calls == 1


def test_select_move_does_not_modify_the_board(forced):
    import torch

    from chess_engine.players.network_evaluator import NetworkEvaluator

    board = chess.Board()
    board.push_uci("e2e4")
    before = (board.fen(), list(board.move_stack))

    NoSearch().select_move(board, NetworkEvaluator(forced, torch.device("cpu")))

    assert (board.fen(), list(board.move_stack)) == before


def test_default_seed_is_zero_and_is_kept():
    ev = evaluation([E4, D4, NF3, C4], [0.25] * 4)

    default = NoSearch(1.0)

    assert default.seed == 0
    assert NoSearch(seed=4).seed == 4
    assert sample_many(default, START, ev, 30) == sample_many(NoSearch(1.0, seed=0), START, ev, 30)


@pytest.mark.filterwarnings("error")
def test_a_zero_prior_does_not_warn():
    ev = evaluation([E4, D4], [1.0, 0.0])

    assert NoSearch(1.0).choose(START, ev) == E4
