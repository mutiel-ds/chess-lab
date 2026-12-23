"""The network player: only legal moves, right decoding for both colours, determinism, games."""

import io

import chess
import pytest
import torch
from netsupport import random_positions

from chess_engine.encoding.moves import move_to_index
from chess_engine.eval.game import play_game
from chess_engine.players.network_evaluator import NetworkEvaluator
from chess_engine.players.network_player import NetworkPlayer, load_network_player
from chess_engine.players.random_player import RandomPlayer
from chess_engine.players.search import NoSearch
from chess_engine.uci.adapter import UciAdapter

CPU = torch.device("cpu")

# Positions that exercise the decoding: every legal move must come back exactly as it is.
TRICKY_FENS = {
    "start": chess.STARTING_FEN,
    "black after e4": "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1",
    "white promotions (captures both sides)": "r1b1k3/1P6/8/8/8/8/8/4K3 w - - 0 1",
    "white promotions on the a file": "1n2k3/P7/8/8/8/8/8/4K3 w - - 0 1",
    "white promotions on the h file": "4k1n1/7P/8/8/8/8/8/4K3 w - - 0 1",
    "black promotions (captures both sides)": "4k3/8/8/8/8/8/1p6/R1B1K3 b - - 0 1",
    "black promotions on the a file": "4k3/8/8/8/8/8/p7/1N2K3 b - - 0 1",
    "black promotions on the h file": "4k3/8/8/8/8/8/7p/4K1N1 b - - 0 1",
    "en passant, white": "4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1",
    "en passant, black": "4k3/8/8/8/3Pp3/8/8/4K3 b - d3 0 1",
    "castling, white": "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1",
    "castling, black": "r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1",
    "in check": "4k3/8/8/8/8/8/4r3/4K2R w - - 0 1",
}


def player_for(network, **kwargs):
    return NetworkPlayer(NoSearch(**kwargs), NetworkEvaluator(network, CPU), name="net")


@pytest.mark.parametrize("fen", TRICKY_FENS.values(), ids=TRICKY_FENS.keys())
def test_every_legal_move_decodes_to_itself(forced, fen):
    board = chess.Board(fen)
    player = player_for(forced)
    legal = list(board.legal_moves)
    assert legal

    for move in legal:
        forced.prefer(move, board.turn)

        assert player.select_move(board) == move, move.uci()


def test_tricky_positions_cover_what_they_claim():
    def moves(name):
        return list(chess.Board(TRICKY_FENS[name]).legal_moves)

    assert (
        sum(m.promotion == chess.KNIGHT for m in moves("white promotions (captures both sides)"))
        == 3
    )
    assert (
        sum(m.promotion == chess.ROOK for m in moves("black promotions (captures both sides)")) == 3
    )
    assert any(
        chess.Board(TRICKY_FENS["en passant, white"]).is_en_passant(m)
        for m in moves("en passant, white")
    )
    assert any(
        chess.Board(TRICKY_FENS["en passant, black"]).is_en_passant(m)
        for m in moves("en passant, black")
    )
    for name in ("castling, white", "castling, black"):
        board = chess.Board(TRICKY_FENS[name])
        assert sum(board.is_castling(m) for m in moves(name)) == 2


def test_an_illegal_move_with_the_largest_logit_is_never_played(forced):
    board = chess.Board()
    forced.policy[:] = -1.0
    forced.policy[move_to_index(chess.Move.from_uci("e2e5"), chess.WHITE)] = 1e4  # illegal
    forced.policy[move_to_index(chess.Move.from_uci("d2d4"), chess.WHITE)] = -50.0

    move = player_for(forced).select_move(board)

    assert move in board.legal_moves


@pytest.mark.parametrize("temperature", [0.0, 1.0, 5.0])
def test_an_illegal_preference_is_never_sampled_either(forced, temperature):
    board = chess.Board("r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1")
    forced.policy[:] = -1e3
    forced.policy[move_to_index(chess.Move.from_uci("a1a8"), chess.WHITE)] = (
        1e4  # not even oriented
    )
    forced.policy[move_to_index(chess.Move.from_uci("e1e5"), chess.BLACK)] = 1e4
    player = player_for(forced, temperature=temperature, seed=0)

    assert {player.select_move(board) in board.legal_moves for _ in range(30)} == {True}


@pytest.mark.parametrize("temperature", [0.0, 1.0])
def test_only_legal_moves_in_many_positions(tiny_network, temperature):
    player = player_for(tiny_network, temperature=temperature, seed=1)

    for board in random_positions(150, seed=2):
        if board.is_game_over():
            continue
        assert player.select_move(board) in board.legal_moves


def test_black_decoding_uses_the_mirrored_orientation(forced):
    board = chess.Board()
    board.push_uci("e2e4")
    reply = chess.Move.from_uci("e7e5")
    forced.policy[:] = -1.0
    # In oriented coordinates Black's e7e5 is the index of e2e4 for White.
    forced.policy[move_to_index(chess.Move.from_uci("e2e4"), chess.WHITE)] = 10.0

    assert player_for(forced).select_move(board) == reply


def test_the_board_is_not_modified(tiny_network):
    board = chess.Board()
    for uci in ("e2e4", "e7e5", "g1f3"):
        board.push_uci(uci)
    before = (board.fen(), board.move_stack[:], board.ep_square)

    player_for(tiny_network).select_move(board)

    assert (board.fen(), board.move_stack, board.ep_square) == before


def test_the_history_of_the_board_reaches_the_network(forced):
    board = chess.Board()
    for uci in ("g1f3", "g8f6", "f3g1", "f6g8"):
        board.push_uci(uci)

    player_for(forced).select_move(board)

    assert forced.last_input is not None
    assert forced.last_input[0, 18].min() == 1.0


def test_same_position_same_move(tiny_network):
    board = chess.Board()
    player = player_for(tiny_network)

    assert len({player.select_move(board) for _ in range(5)}) == 1


def test_two_players_from_the_same_checkpoint_agree(tiny_checkpoint):
    one = load_network_player(tiny_checkpoint, device="cpu")
    two = load_network_player(tiny_checkpoint, device="cpu")

    for board in random_positions(30, seed=3):
        if not board.is_game_over():
            assert one.select_move(board) == two.select_move(board)


def test_sampling_with_a_seed_is_reproducible_and_new_game_does_not_reseed(tiny_checkpoint):
    boards = [board for board in random_positions(60, seed=5) if not board.is_game_over()]
    kwargs = {"device": "cpu", "temperature": 2.0, "seed": 9}
    plain = load_network_player(tiny_checkpoint, **kwargs)
    with_new_games = load_network_player(tiny_checkpoint, **kwargs)

    expected = [plain.select_move(board) for board in boards]
    got = []
    for index, board in enumerate(boards):
        if index % 10 == 0:
            with_new_games.new_game()
        got.append(with_new_games.select_move(board))

    assert got == expected


def test_sampling_differs_between_seeds_and_between_games(tiny_checkpoint):
    board = chess.Board()
    a = load_network_player(tiny_checkpoint, device="cpu", temperature=50.0, seed=1)
    b = load_network_player(tiny_checkpoint, device="cpu", temperature=50.0, seed=2)

    first_game = [a.select_move(board) for _ in range(30)]
    a.new_game()
    second_game = [a.select_move(board) for _ in range(30)]

    assert first_game != second_game
    assert first_game != [b.select_move(board) for _ in range(30)]


def test_load_network_player_builds_name_from_the_file_and_options(tiny_checkpoint):
    greedy = load_network_player(tiny_checkpoint, device="cpu")
    sampling = load_network_player(tiny_checkpoint, device="cpu", temperature=0.5, seed=4)

    assert greedy.name == "network(tiny)"
    assert sampling.name == "network(tiny,T=0.5,seed=4)"
    assert str(tiny_checkpoint.parent) not in greedy.name


def test_load_network_player_puts_the_network_in_eval_mode(tiny_checkpoint):
    player = load_network_player(tiny_checkpoint, device="cpu")

    assert isinstance(player.evaluator, NetworkEvaluator)
    assert not player.evaluator.network.training


def test_missing_checkpoint_is_a_clear_error(tmp_path):
    missing = tmp_path / "nope.pt"

    with pytest.raises(ValueError, match="not found") as error:
        load_network_player(missing, device="cpu")

    assert "nope.pt" in str(error.value)


def test_unavailable_device_is_an_error_and_not_a_silent_fallback(tiny_checkpoint):
    if torch.cuda.is_available() and torch.backends.mps.is_available():
        pytest.skip("both accelerators are available")
    unavailable = "mps" if not torch.backends.mps.is_available() else "cuda"

    with pytest.raises(RuntimeError, match="not available"):
        load_network_player(tiny_checkpoint, device=unavailable)


@pytest.mark.parametrize("start", [chess.WHITE, chess.BLACK])
def test_full_games_against_the_random_player(tiny_checkpoint, start):
    network = load_network_player(tiny_checkpoint, device="cpu", temperature=1.0, seed=1)
    opponent = RandomPlayer(seed=2)
    white, black = (network, opponent) if start == chess.WHITE else (opponent, network)

    record = play_game(white, black, claim_draws=True)  # raises if a move is illegal

    assert record.result in ("1-0", "0-1", "1/2-1/2")
    assert record.moves


def test_a_game_by_uci(tiny_checkpoint):
    player = load_network_player(tiny_checkpoint, device="cpu")
    board = chess.Board()
    output = io.StringIO()

    for _ in range(6):
        moves = " ".join(move.uci() for move in board.move_stack)
        commands = f"ucinewgame\nposition startpos moves {moves}\ngo\nquit\n"
        output = io.StringIO()
        UciAdapter(player, name="chess-lab net", author="test").run(io.StringIO(commands), output)
        (line,) = output.getvalue().splitlines()
        move = chess.Move.from_uci(line.removeprefix("bestmove "))
        assert move in board.legal_moves
        board.push(move)

    assert len(board.move_stack) == 6


def test_defaults_are_auto_device_zero_temperature_and_seed_zero(tiny_checkpoint, monkeypatch):
    from chess_engine.players import network_player

    requested = []

    def fake_resolve(name):
        requested.append(name)
        return CPU

    monkeypatch.setattr(network_player, "resolve_device", fake_resolve)

    player = load_network_player(tiny_checkpoint)

    assert requested == ["auto"]
    assert player.search.temperature == 0.0
    assert player.search.seed == 0
    assert load_network_player(tiny_checkpoint, temperature=1.0).name == "network(tiny,T=1,seed=0)"
