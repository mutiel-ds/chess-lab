"""Evaluating boards in batches: legal-move priors and WDL of the side to move."""

import math

import chess
import numpy as np
import pytest
import torch
from chess_engine.players.evaluation import Evaluation
from chess_engine.players.network_evaluator import NetworkEvaluator
from netsupport import random_positions

from chess_engine.encoding.moves import move_to_index

CPU = torch.device("cpu")


def legal_logits(board, values):
    """Logits that give ``values[k]`` to the k-th legal move in policy-index order."""
    indices = sorted(move_to_index(move, board.turn) for move in board.legal_moves)
    policy = torch.full((4168,), -5.0)
    for index, value in zip(indices, values, strict=True):
        policy[index] = value
    return policy


def test_one_evaluation_per_board_in_order(forced):
    boards = [chess.Board(), chess.Board("4k3/8/8/8/8/8/8/R3K3 w - - 0 1")]

    evaluations = NetworkEvaluator(forced, CPU).evaluate(boards)

    assert len(evaluations) == 2
    assert all(isinstance(evaluation, Evaluation) for evaluation in evaluations)
    assert {*evaluations[0].moves} == set(boards[0].legal_moves)
    assert {*evaluations[1].moves} == set(boards[1].legal_moves)


def test_moves_come_sorted_by_policy_index(forced):
    board = chess.Board("r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1")

    (evaluation,) = NetworkEvaluator(forced, CPU).evaluate([board])

    indices = [move_to_index(move, board.turn) for move in evaluation.moves]
    assert indices == sorted(indices)
    assert len(set(indices)) == len(indices)


def test_priors_are_the_softmax_over_the_legal_logits_only(forced):
    board = chess.Board()
    forced.policy = legal_logits(board, [math.log(k + 1) for k in range(20)])
    # A huge logit on an illegal move must not take any probability: masked before softmax.
    forced.policy[move_to_index(chess.Move.from_uci("e2e5"), chess.WHITE)] = 1e4

    (evaluation,) = NetworkEvaluator(forced, CPU).evaluate([board])

    assert evaluation.priors.shape == (20,)
    np.testing.assert_allclose(evaluation.priors, [(k + 1) / 210 for k in range(20)], rtol=1e-5)


def test_priors_do_not_overflow_with_huge_logits(forced):
    board = chess.Board()
    forced.policy = legal_logits(board, [1e4] + [0.0] * 19)

    (evaluation,) = NetworkEvaluator(forced, CPU).evaluate([board])

    assert np.isfinite(evaluation.priors).all()
    assert evaluation.priors.sum() == pytest.approx(1.0)
    assert evaluation.priors[0] == pytest.approx(1.0)


def test_wdl_is_the_softmax_of_the_value_logits_in_win_draw_loss_order(forced):
    forced.value = torch.tensor([math.log(1), math.log(2), math.log(5)])

    (evaluation,) = NetworkEvaluator(forced, CPU).evaluate([chess.Board()])

    np.testing.assert_allclose(evaluation.wdl, [1 / 8, 2 / 8, 5 / 8], rtol=1e-5)


def test_batch_gives_the_same_as_one_by_one(tiny_network):
    boards = random_positions(12, seed=4)
    evaluator = NetworkEvaluator(tiny_network, CPU)

    together = evaluator.evaluate(boards)
    apart = [evaluator.evaluate([board])[0] for board in boards]

    for batch_item, single in zip(together, apart, strict=True):
        assert batch_item.moves == single.moves
        np.testing.assert_allclose(batch_item.priors, single.priors, atol=1e-6)
        np.testing.assert_allclose(batch_item.wdl, single.wdl, atol=1e-6)


def test_each_row_uses_its_own_board_and_orientation(forced):
    boards = [chess.Board(), chess.Board("4k3/8/8/8/8/8/8/4K3 b - - 0 1")]

    NetworkEvaluator(forced, CPU).evaluate(boards)

    assert forced.last_input is not None
    assert forced.last_input.shape == (2, 20, 8, 8)
    assert forced.calls == 1  # one forward pass for the whole batch


def test_empty_batch_gives_nothing_and_does_not_call_the_network(forced):
    assert NetworkEvaluator(forced, CPU).evaluate([]) == []
    assert forced.calls == 0


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_non_finite_policy_logits_are_an_error(forced, bad):
    forced.policy[1234] = bad  # not even a legal move: the network is broken anyway

    with pytest.raises(ValueError, match="non-finite"):
        NetworkEvaluator(forced, CPU).evaluate([chess.Board()])


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_non_finite_value_logits_are_an_error(forced, bad):
    forced.value[1] = bad

    with pytest.raises(ValueError, match="non-finite"):
        NetworkEvaluator(forced, CPU).evaluate([chess.Board()])


def test_non_finite_error_says_which_position(forced):
    forced.policy[:] = float("nan")
    board = chess.Board("4k3/8/8/8/8/8/8/R3K3 w - - 0 1")

    with pytest.raises(ValueError, match="non-finite") as error:
        NetworkEvaluator(forced, CPU).evaluate([chess.Board(), board])

    assert board.fen() in str(error.value)


def test_board_without_legal_moves_is_an_error(forced):
    mated = chess.Board("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1")
    assert mated.is_checkmate() or mated.is_stalemate()

    with pytest.raises(ValueError, match="no legal moves"):
        NetworkEvaluator(forced, CPU).evaluate([mated])


def test_boards_are_not_modified(tiny_network):
    boards = random_positions(5, seed=1)
    before = [(board.fen(), list(board.move_stack)) for board in boards]

    NetworkEvaluator(tiny_network, CPU).evaluate(boards)

    assert [(board.fen(), list(board.move_stack)) for board in boards] == before


def test_the_history_of_the_board_feeds_the_repetition_planes(forced):
    board = chess.Board()
    for uci in ("g1f3", "g8f6", "f3g1", "f6g8"):
        board.push_uci(uci)
    bare = chess.Board(board.fen())

    NetworkEvaluator(forced, CPU).evaluate([board, bare])

    assert forced.last_input is not None
    assert forced.last_input[0, 18].min() == 1.0  # seen once before
    assert forced.last_input[1, 18].max() == 0.0  # a bare FEN has no history


def test_runs_in_eval_mode_without_gradients(tiny_network):
    tiny_network.train()
    seen = {}
    original = tiny_network.forward

    def spy(x):
        seen["training"] = tiny_network.training
        seen["grad"] = torch.is_grad_enabled()
        return original(x)

    tiny_network.forward = spy

    NetworkEvaluator(tiny_network, CPU).evaluate([chess.Board()])

    assert seen == {"training": False, "grad": False}


def test_forward_runs_in_inference_mode(forced):
    NetworkEvaluator(forced, CPU).evaluate([chess.Board()])

    assert forced.inference_mode_seen


def test_network_and_input_are_moved_to_the_device(forced):
    evaluator = NetworkEvaluator(forced, CPU)

    evaluator.evaluate([chess.Board()])

    assert forced.last_input is not None
    assert forced.last_input.device.type == "cpu"
    assert forced.last_input.dtype == torch.float32


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_cuda_gives_the_same_as_the_cpu(tiny_network):
    boards = random_positions(8, seed=2)
    cpu = NetworkEvaluator(tiny_network, CPU).evaluate(boards)

    cuda = NetworkEvaluator(tiny_network, torch.device("cuda")).evaluate(boards)

    for a, b in zip(cpu, cuda, strict=True):
        assert a.moves == b.moves
        np.testing.assert_allclose(a.priors, b.priors, atol=1e-4)
        np.testing.assert_allclose(a.wdl, b.wdl, atol=1e-4)
