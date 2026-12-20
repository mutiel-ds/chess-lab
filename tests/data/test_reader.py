"""Reading the stored games back as python-chess games, failing loudly on PGN errors."""

import json

import chess.pgn
import pytest
import zstandard
from conftest import dump_bytes, make_game

from chess_engine.data.filters import Filters
from chess_engine.data.lichess import FetchConfig, PgnError, fetch_games, iter_games, read_manifest


def store(tmp_path, games, quota=None, name="sample"):
    dump = tmp_path / "dump.pgn.zst"
    dump.write_bytes(dump_bytes(games))
    config = FetchConfig(name, str(dump), quota or len(games), Filters())
    return fetch_games(config, tmp_path / "out")


def test_stored_games_come_back_as_chess_games(tmp_path):
    result = store(tmp_path, [make_game("aaaaaaaa"), make_game("bbbbbbbb", result="0-1")])

    games = list(iter_games(result.pgn_path))

    assert all(isinstance(g, chess.pgn.Game) for g in games)
    assert [g.headers["Site"].rsplit("/", 1)[1] for g in games] == ["aaaaaaaa", "bbbbbbbb"]
    assert [g.headers["Result"] for g in games] == ["1-0", "0-1"]
    assert games[0].headers["White"] == "Zoë"  # UTF-8, whatever the platform default is
    assert [len(list(g.mainline_moves())) for g in games] == [6, 6]


def test_evals_and_clocks_are_available_on_the_nodes(tmp_path):
    result = store(tmp_path, [make_game()])

    (game,) = iter_games(result.pgn_path)

    first = game.next()
    assert first is not None
    assert first.eval() is not None
    assert first.clock() == 300.0


def test_the_games_are_produced_lazily(tmp_path):
    result = store(tmp_path, [make_game(i) for i in ["aaaaaaaa", "bbbbbbbb", "cccccccc"]])

    stream = iter_games(result.pgn_path)

    assert next(stream).headers["Site"].endswith("aaaaaaaa")
    assert next(stream).headers["Site"].endswith("bbbbbbbb")


def test_the_file_is_released_when_the_iteration_stops_early(tmp_path):
    result = store(tmp_path, [make_game("aaaaaaaa"), make_game("bbbbbbbb")])
    stream = iter_games(result.pgn_path)
    next(stream)

    stream.close()
    result.pgn_path.unlink()

    assert not result.pgn_path.exists()


def test_every_zstd_frame_is_read(tmp_path):
    path = tmp_path / "multi.pgn.zst"
    path.write_bytes(dump_bytes([make_game(f"game000{i}") for i in range(6)], frames=3))

    assert len(list(iter_games(path))) == 6


def test_an_empty_file_has_no_games(tmp_path):
    path = tmp_path / "empty.pgn.zst"
    path.write_bytes(zstandard.ZstdCompressor().compress(b""))

    assert list(iter_games(path)) == []


def test_a_missing_file_is_reported(tmp_path):
    with pytest.raises(FileNotFoundError):
        list(iter_games(tmp_path / "nothing.pgn.zst"))


def test_an_illegal_move_raises_instead_of_truncating_the_game(tmp_path):
    bad = make_game("badgame1").replace("2. Nf3", "2. Ke4")
    path = tmp_path / "bad.pgn.zst"
    path.write_bytes(dump_bytes([make_game("aaaaaaaa"), bad, make_game("cccccccc")]))
    stream = iter_games(path)

    assert next(stream).headers["Site"].endswith("aaaaaaaa")
    with pytest.raises(PgnError) as error:
        next(stream)

    message = str(error.value)
    assert "badgame1" in message
    assert "Ke4" in message


def test_a_garbled_token_raises(tmp_path):
    bad = make_game("badgame2").replace("Bb5", "Zz9")
    path = tmp_path / "bad.pgn.zst"
    path.write_bytes(dump_bytes([bad]))

    with pytest.raises(PgnError, match="badgame2"):
        list(iter_games(path))


def test_pgn_error_is_a_value_error(tmp_path):
    assert issubclass(PgnError, ValueError)


# --- Manifest --------------------------------------------------------------------------------


def test_the_manifest_is_read_back(tmp_path):
    result = store(tmp_path, [make_game(i) for i in ["aaaaaaaa", "bbbbbbbb"]])

    assert read_manifest(result.manifest_path) == result.manifest


def test_the_number_of_stored_games_matches_the_manifest(tmp_path):
    result = store(tmp_path, [make_game(f"game000{i}") for i in range(5)], quota=4)

    manifest = read_manifest(result.manifest_path)

    assert len(list(iter_games(result.pgn_path))) == manifest["selected"] == 4
    assert len(manifest["game_ids"]) == 4


def test_an_unknown_manifest_version_is_rejected(tmp_path):
    path = tmp_path / "m.json"
    path.write_text(json.dumps({"format_version": 99}), encoding="utf-8")

    with pytest.raises(ValueError, match="format_version"):
        read_manifest(path)


def test_a_manifest_without_version_is_rejected(tmp_path):
    path = tmp_path / "m.json"
    path.write_text("{}", encoding="utf-8")

    with pytest.raises(ValueError, match="format_version"):
        read_manifest(path)
