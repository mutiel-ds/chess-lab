import io

import chess
import chess.pgn
import pytest

from chess_engine.eval.arena import run_match, to_pgn
from chess_engine.players import RandomPlayer

OTHER_FEN = "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1"


class ScriptedPlayer:
    def __init__(self, name: str, *moves: str) -> None:
        self.name = name
        self.games = 0
        self._moves = iter(moves)

    def new_game(self) -> None:
        self.games += 1

    def select_move(self, board: chess.Board) -> chess.Move:
        return chess.Move.from_uci(next(self._moves))


def double_winner():
    """Scripts in which ``a`` mates as white and then mates as black."""
    a = ScriptedPlayer("a", "e2e4", "b1c3", "d1h5", "e7e5", "d8h4")
    b = ScriptedPlayer("b", "g7g5", "f7f5", "f2f3", "g2g4")
    return a, b


def test_each_opening_is_played_with_both_colours():
    a, b = double_winner()

    result = run_match(a, b, [chess.STARTING_FEN], pairs=1)

    (pair,) = result.pairs
    assert pair.opening == chess.STARTING_FEN
    assert pair.a_as_white.result == "1-0"
    assert pair.a_as_black.result == "0-1"
    assert pair.points == 2
    assert (a.games, b.games) == (2, 2)
    assert result.wdl == (2, 0, 0)


def test_points_are_counted_for_the_first_player():
    # The winner is now the second player: black in game one, white in game two.
    loser = ScriptedPlayer("loser", "f2f3", "g2g4", "g7g5", "f7f5")
    winner = ScriptedPlayer("winner", "e7e5", "d8h4", "e2e4", "b1c3", "d1h5")

    result = run_match(loser, winner, [chess.STARTING_FEN], pairs=1)

    assert result.pairs[0].points == 0
    assert result.wdl == (0, 0, 2)


def test_draws_count_half_a_point_and_claims_are_on_by_default():
    a = ScriptedPlayer("a", *["g1f3", "f3g1"] * 2, *["g8f6", "f6g8"] * 2)
    b = ScriptedPlayer("b", *["g8f6", "f6g8"] * 2, *["g1f3", "f3g1"] * 2)

    result = run_match(a, b, [chess.STARTING_FEN], pairs=1)

    assert result.pairs[0].points == 1
    assert result.wdl == (0, 2, 0)
    assert all(game.termination == chess.Termination.THREEFOLD_REPETITION for game in result.games)


def test_claim_draws_can_be_turned_off():
    result = run_match(
        RandomPlayer(0),
        RandomPlayer(1),
        ["7k/8/8/8/8/8/8/R5K1 w - - 100 80"],
        pairs=1,
        claim_draws=False,
    )

    assert all(game.moves for game in result.games)


def test_openings_are_cycled_in_order():
    openings = [chess.STARTING_FEN, OTHER_FEN]

    result = run_match(RandomPlayer(0), RandomPlayer(1), openings, pairs=3)

    assert [pair.opening for pair in result.pairs] == [chess.STARTING_FEN, OTHER_FEN, openings[0]]
    assert [game.start_fen for game in result.games] == [
        fen for pair in result.pairs for fen in (pair.opening, pair.opening)
    ]
    assert result.pair_points == tuple(pair.points for pair in result.pairs)
    assert sum(result.wdl) == 6
    assert (result.player_a, result.player_b) == ("random(seed=0)", "random(seed=1)")


@pytest.mark.parametrize(
    ("openings", "pairs", "message"),
    [([], 1, "^A match needs at least one opening$"), ([chess.STARTING_FEN], 0, "one pair, got 0")],
)
def test_empty_match_is_rejected(openings, pairs, message):
    with pytest.raises(ValueError, match=message):
        run_match(RandomPlayer(0), RandomPlayer(1), openings, pairs=pairs)


def test_pgn_keeps_opening_colours_moves_and_termination():
    a, b = double_winner()
    ok = run_match(a, b, [chess.STARTING_FEN], pairs=1)
    custom = run_match(RandomPlayer(0), RandomPlayer(1), [OTHER_FEN], pairs=1)

    stream = io.StringIO(to_pgn(ok) + to_pgn(custom))
    games = [chess.pgn.read_game(stream) for _ in range(4)]

    assert chess.pgn.read_game(stream) is None
    assert [g.headers["White"] for g in games[:2]] == ["a", "b"]
    assert [g.headers["Black"] for g in games[:2]] == ["b", "a"]
    assert [g.headers["Result"] for g in games[:2]] == ["1-0", "0-1"]
    assert [g.headers["Round"] for g in games[:2]] == ["1.1", "1.2"]
    assert games[0].headers["Termination"] == "checkmate"
    assert {g.headers["Event"] for g in games} == {"chess-lab arena"}
    for game, record in zip(games, ok.games + custom.games, strict=True):
        assert not game.errors
        assert game.board().fen() == record.start_fen
        assert tuple(m.uci() for m in game.mainline_moves()) == record.moves
        assert game.headers["Result"] == record.result


def test_pgn_spells_out_multiword_terminations():
    a = ScriptedPlayer("a", *["g1f3", "f3g1"] * 2, *["g8f6", "f6g8"] * 2)
    b = ScriptedPlayer("b", *["g8f6", "f6g8"] * 2, *["g1f3", "f3g1"] * 2)

    pgn = to_pgn(run_match(a, b, [chess.STARTING_FEN], pairs=1))

    assert pgn.count('[Termination "threefold repetition"]') == 2
