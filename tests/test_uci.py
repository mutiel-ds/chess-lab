import io

import chess
import pytest

from chess_engine.players import RandomPlayer
from chess_engine.uci import UciAdapter
from chess_engine.uci.__main__ import main

# Both sides may castle either way.
CASTLING_FEN = "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1"
# White pawn about to promote. The black pawn keeps minor promotions from being a dead draw.
PROMOTION_FEN = "8/4P3/8/8/8/8/k6p/4K3 w - - 0 1"
MATED_FEN = "R5k1/5ppp/8/8/8/8/8/6K1 b - - 1 1"
STALEMATE_FEN = "7k/5Q2/6K1/8/8/8/8/8 b - - 0 1"
# King and knight against king: drawn, but moves are still available.
DEAD_DRAW_FEN = "8/8/8/4k3/8/8/8/4KN2 w - - 0 1"


class SpyPlayer:
    """Records every call and plays the given moves, or the first legal move."""

    name = "spy"

    def __init__(self, *moves: str) -> None:
        self._moves = list(moves)
        self.boards: list[chess.Board] = []
        self.new_games = 0

    def new_game(self) -> None:
        self.new_games += 1

    def select_move(self, board: chess.Board) -> chess.Move:
        self.boards.append(board.copy())
        if self._moves:
            return chess.Move.from_uci(self._moves.pop(0))
        return next(iter(board.legal_moves))


class FailingPlayer(SpyPlayer):
    def __init__(self, message: str = "boom") -> None:
        super().__init__()
        self.message = message

    def new_game(self) -> None:
        raise RuntimeError(self.message)

    def select_move(self, board: chess.Board) -> chess.Move:
        raise RuntimeError(self.message)


def talk(player, *commands: str) -> list[str]:
    """Run the adapter over the commands and return the output lines."""
    output = io.StringIO()
    adapter = UciAdapter(player, name="Test Engine", author="Test Author")
    adapter.run(io.StringIO("".join(f"{command}\n" for command in commands)), output)
    return output.getvalue().splitlines()


def board_seen(*commands: str) -> chess.Board:
    """The board the player receives after the given commands."""
    player = SpyPlayer()
    talk(player, *commands, "go")
    assert len(player.boards) == 1
    return player.boards[0]


def played(start_fen: str, *moves: str) -> chess.Board:
    board = chess.Board(start_fen)
    for move in moves:
        board.push_uci(move)
    return board


def assert_error(line: str, *fragments: str) -> None:
    assert line.startswith("info string ")
    for fragment in fragments:
        assert fragment in line


def test_uci_identifies_the_engine():
    assert talk(SpyPlayer(), "uci") == [
        "id name Test Engine",
        "id author Test Author",
        "uciok",
    ]


def test_isready():
    assert talk(SpyPlayer(), "isready") == ["readyok"]


def test_ucinewgame_resets_the_player():
    player = SpyPlayer()

    assert talk(player, "ucinewgame", "ucinewgame") == []
    assert player.new_games == 2


def test_ucinewgame_resets_the_board():
    assert board_seen("position startpos moves e2e4", "ucinewgame") == chess.Board()


def test_go_without_position_uses_the_start_position():
    assert board_seen() == chess.Board()


def test_go_answers_with_the_player_move():
    assert talk(SpyPlayer("e2e4"), "position startpos", "go") == ["bestmove e2e4"]


def test_position_startpos_with_moves_keeps_the_history():
    board = board_seen("position startpos moves e2e4 e7e5 g1f3")

    assert board == played(chess.STARTING_FEN, "e2e4", "e7e5", "g1f3")
    assert [move.uci() for move in board.move_stack] == ["e2e4", "e7e5", "g1f3"]


def test_position_fen():
    board = board_seen(f"position fen {CASTLING_FEN}")

    assert board.fen() == CASTLING_FEN
    assert not board.move_stack


def test_position_fen_with_moves():
    board = board_seen(f"position fen {PROMOTION_FEN} moves e1d2 a2a3")

    assert board == played(PROMOTION_FEN, "e1d2", "a2a3")
    assert [move.uci() for move in board.move_stack] == ["e1d2", "a2a3"]


@pytest.mark.parametrize(
    ("white", "black"),
    [("e1g1", "e8c8"), ("e1c1", "e8g8"), ("e1h1", "e8a8")],
)
def test_castling_in_moves(white, black):
    board = board_seen(f"position fen {CASTLING_FEN} moves {white} {black}")

    assert board.fen() == played(CASTLING_FEN, white, black).fen()
    assert board.piece_type_at(chess.E1) is None
    assert board.piece_type_at(chess.E8) is None


@pytest.mark.parametrize(
    ("letter", "piece"),
    [("q", chess.QUEEN), ("r", chess.ROOK), ("b", chess.BISHOP), ("n", chess.KNIGHT)],
)
def test_promotion_in_moves(letter, piece):
    board = board_seen(f"position fen {PROMOTION_FEN} moves e7e8{letter}")

    assert board.piece_at(chess.E8) == chess.Piece(piece, chess.WHITE)


def test_repetition_is_preserved():
    shuffle = "g1f3 g8f6 f3g1 f6g8"

    board = board_seen(f"position startpos moves {shuffle} {shuffle}")

    assert board.is_repetition(3)


def test_new_position_replaces_the_previous_one():
    board = board_seen("position startpos moves e2e4", "position startpos moves d2d4")

    assert board == played(chess.STARTING_FEN, "d2d4")


def test_player_cannot_corrupt_the_adapter_board():
    class Vandal(SpyPlayer):
        def select_move(self, board):
            move = super().select_move(board)
            board.push(move)
            board.clear_stack()
            return move

    player = Vandal()

    lines = talk(player, "position startpos moves e2e4", "go", "go")

    assert player.boards[0] == player.boards[1]
    assert lines[0] == lines[1]


@pytest.mark.parametrize(
    "go",
    [
        "go",
        "go wtime 1000 btime 1000 winc 10 binc 10",
        "go movetime 100",
        "go movestime 100",
        "go depth 3",
        "go nodes 1000",
        "go infinite",
        "go wtime 1000 btime 1000 movestogo 40",
        "go searchmoves d2d4",
    ],
)
def test_go_tolerates_search_limits(go):
    assert talk(SpyPlayer("e2e4"), go, "isready") == ["bestmove e2e4", "readyok"]


def test_bestmove_uses_standard_castling_notation():
    assert talk(SpyPlayer("e1h1"), f"position fen {CASTLING_FEN}", "go") == ["bestmove e1g1"]


def test_bestmove_keeps_the_promotion_piece():
    assert talk(SpyPlayer("e7e8n"), f"position fen {PROMOTION_FEN}", "go") == ["bestmove e7e8n"]


@pytest.mark.parametrize("fen", [MATED_FEN, STALEMATE_FEN])
def test_go_without_legal_moves_sends_the_null_move(fen):
    player = SpyPlayer()

    assert talk(player, f"position fen {fen}", "go") == ["bestmove 0000"]
    assert not player.boards


def test_go_in_a_finished_game_with_legal_moves_does_not_ask_the_player():
    # The Player contract forbids calling select_move once the game is over.
    player = SpyPlayer()

    (line,) = talk(player, f"position fen {DEAD_DRAW_FEN}", "go")

    move = chess.Move.from_uci(line.removeprefix("bestmove "))
    assert chess.Board(DEAD_DRAW_FEN).is_legal(move)
    assert not player.boards


@pytest.mark.parametrize("command", ["", "   ", "joho", "stop", "debug on", "ponderhit"])
def test_command_without_reply(command):
    assert talk(SpyPlayer(), command, "isready") == ["readyok"]


def test_setoption_has_no_effect():
    player = SpyPlayer()

    lines = talk(player, "setoption name Hash value 16", "setoption name Clear Hash", "isready")

    assert lines == ["readyok"]
    assert not player.boards
    assert player.new_games == 0


def test_surrounding_whitespace_is_ignored():
    assert talk(SpyPlayer(), "  isready \t\r") == ["readyok"]


def test_quit_stops_processing():
    assert talk(SpyPlayer(), "isready", "quit", "isready") == ["readyok"]


def test_end_of_input_returns():
    output = io.StringIO()

    UciAdapter(SpyPlayer(), "n", "a").run(io.StringIO("isready"), output)

    assert output.getvalue() == "readyok\n"


def test_every_reply_is_flushed_before_reading_the_next_command():
    class Buffered(io.StringIO):
        flushed = ""

        def flush(self):
            self.flushed = self.getvalue()

    output = Buffered()
    visible: list[str] = []

    def commands():
        for command in ("uci", "isready", "go", "position nonsense"):
            yield f"{command}\n"
            assert output.flushed == output.getvalue()
            visible.append(output.flushed)

    UciAdapter(SpyPlayer(), "n", "a").run(commands(), output)

    assert len(visible) == 4
    assert len(set(visible)) == 4  # each command produced new, already visible output


@pytest.mark.parametrize("illegal", ["e2e5", "e7e5", "0000"])
def test_illegal_move_from_the_player_is_reported(illegal):
    lines = talk(SpyPlayer(illegal), "go", "isready")

    assert_error(lines[0], "illegal", illegal, "spy")
    assert lines[1:] == ["bestmove 0000", "readyok"]


def test_player_exception_is_reported():
    lines = talk(FailingPlayer("boom"), "go", "isready")

    assert_error(lines[0], "RuntimeError", "boom")
    assert lines[1:] == ["bestmove 0000", "readyok"]


def test_error_report_is_a_single_ascii_line():
    # A newline would break the protocol; non-ASCII can crash a Windows pipe.
    lines = talk(FailingPlayer("first\r\nsecond ♞"), "go")

    assert len(lines) == 2
    assert lines[0] == "info string player spy failed: RuntimeError: first second \\u265e"


def test_new_game_exception_is_reported():
    lines = talk(FailingPlayer("boom"), "ucinewgame", "isready")

    assert_error(lines[0], "RuntimeError", "boom")
    assert lines[1:] == ["readyok"]


BAD_POSITIONS = [
    "position",
    "position nonsense",
    "position startpos e2e4",
    "position fen",
    "position fen not a fen",
    "position fen 8/8/8/8/8/8/8/8 w - - 0 1",
    "position startpos moves e2e5",
    "position startpos moves e2e4 xyz",
    "position startpos moves 0000",
]


@pytest.mark.parametrize("command", BAD_POSITIONS)
def test_bad_position_is_reported_and_never_searched(command):
    # Keeping the previous board would answer for the wrong position.
    player = SpyPlayer()

    lines = talk(player, "position startpos moves e2e4", command, "go", "isready")

    assert_error(lines[0], "position")
    assert lines[1:] == ["bestmove 0000", "readyok"]
    assert not player.boards


@pytest.mark.parametrize(
    ("command", "reason"),
    [
        ("position startpos e2e4", "expected startpos or fen, got 'startpos e2e4'"),
        ("position fen 8/8/8/8/8/8/8/8 w - - 0 1", "impossible position 8/8/8/8/8/8/8/8 w - - 0 1"),
        ("position startpos moves 0000", "null move in the move list"),
    ],
)
def test_bad_position_report_says_why(command, reason):
    (line,) = talk(SpyPlayer(), command)

    assert line.startswith(f"info string invalid position: {reason}")


@pytest.mark.parametrize("recovery", ["position startpos", "ucinewgame"])
def test_recovers_after_a_bad_position(recovery):
    lines = talk(SpyPlayer("e2e4"), "position nonsense", recovery, "go")

    assert lines[1:] == ["bestmove e2e4"]


def run_main(argv: list[str], commands: str) -> list[str]:
    output = io.StringIO()
    main(argv, io.StringIO(commands), output)
    return output.getvalue().splitlines()


def test_main_identifies_the_engine():
    lines = run_main(["--player", "random", "--seed", "7"], "uci\n")

    assert lines == ["id name chess-lab random(seed=7)", "id author mutiel-ds", "uciok"]


@pytest.mark.parametrize("seed", [1, 2])
def test_main_seeds_the_random_player(seed):
    expected = RandomPlayer(seed).select_move(chess.Board())

    lines = run_main(["--player", "random", "--seed", str(seed)], "go\n")

    assert lines == [f"bestmove {expected.uci()}"]


def test_main_defaults_to_a_random_player_with_seed_zero():
    assert run_main([], "uci\n")[0] == "id name chess-lab random(seed=0)"


def test_main_rejects_an_unknown_player(capsys):
    with pytest.raises(SystemExit) as error:
        run_main(["--player", "stockfish"], "")

    assert error.value.code == 2
    assert "stockfish" in capsys.readouterr().err


def test_main_help_describes_the_command(capsys):
    with pytest.raises(SystemExit):
        run_main(["--help"], "")

    help_text = capsys.readouterr().out
    assert help_text.startswith("usage: python -m chess_engine.uci ")
    assert "Command line entry point" in help_text


def test_main_uses_the_standard_streams(monkeypatch, capsys):
    monkeypatch.setattr("sys.stdin", io.StringIO("isready\n"))

    main(["--player", "random"])

    assert capsys.readouterr().out == "readyok\n"
