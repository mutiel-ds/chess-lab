"""Splitting a decompressed PGN stream into games without building python-chess games."""

import io

import pytest
from conftest import make_game

from chess_engine.data.rawgames import (
    PgnFormatError,
    TruncatedDumpError,
    parse_header_line,
    split_games,
)


def split(text: str, **kwargs):
    return list(split_games(io.BytesIO(text.encode("utf-8")), **kwargs))


def test_splits_a_stream_into_games_with_their_headers():
    text = make_game("aaaaaaaa") + make_game("bbbbbbbb", white_elo="2500")

    games = split(text)

    assert [g.headers["Site"] for g in games] == [
        "https://lichess.org/aaaaaaaa",
        "https://lichess.org/bbbbbbbb",
    ]
    assert games[1].headers["WhiteElo"] == "2500"
    assert games[0].headers["TimeControl"] == "300+3"


def test_the_original_text_is_kept_byte_for_byte():
    text = make_game("aaaaaaaa") + make_game("bbbbbbbb", with_eval=False)

    games = split(text)

    assert b"".join(g.raw for g in games) == text.encode("utf-8")
    assert b"[%eval 0.1] [%clk 0:05:00]" in games[0].raw


def test_non_ascii_header_values_are_decoded_as_utf8():
    (game,) = split(make_game())

    assert game.headers["White"] == "Zoë"


def test_result_of_every_game_is_found_in_the_headers():
    games = split(make_game("aaaaaaaa", result="0-1") + make_game("bbbbbbbb", result="1/2-1/2"))

    assert [g.headers["Result"] for g in games] == ["0-1", "1/2-1/2"]


def test_has_eval_looks_only_at_the_movetext():
    with_eval, without = split(
        make_game("aaaaaaaa")
        + make_game("bbbbbbbb", with_eval=False, extra_headers=[("Note", "x")])
    )

    assert with_eval.has_eval
    assert not without.has_eval


def test_an_eval_in_a_header_does_not_count():
    (game,) = split(
        make_game(with_eval=False, extra_headers=[("Comment", "[%eval 1.0]")]),
    )

    assert not game.has_eval


@pytest.mark.parametrize("chunk_size", [1, 2, 7, 64, 1 << 20])
def test_the_result_does_not_depend_on_how_the_stream_is_chunked(chunk_size):
    text = "".join(make_game(f"game{i:04d}") for i in range(5))

    games = split(text, chunk_size=chunk_size)

    assert b"".join(g.raw for g in games) == text.encode("utf-8")
    assert len(games) == 5


def test_the_last_game_may_lack_the_final_blank_line():
    games = split(make_game("aaaaaaaa") + make_game("bbbbbbbb").rstrip("\n"))

    assert len(games) == 2
    assert games[1].raw.endswith(b"1-0\n\n")


def test_a_game_without_movetext_does_not_swallow_the_next_one():
    headers_only = '[Event "x"]\n[Site "https://lichess.org/empty000"]\n\n'
    games = split(headers_only + make_game("bbbbbbbb"))

    assert [g.headers["Site"] for g in games] == [
        "https://lichess.org/empty000",
        "https://lichess.org/bbbbbbbb",
    ]


def test_leading_blank_lines_are_ignored():
    assert len(split("\n\n" + make_game())) == 1


def test_an_empty_stream_has_no_games():
    assert split("") == []


def test_text_before_the_first_header_is_an_error():
    with pytest.raises(PgnFormatError, match="before the first header"):
        split("1. e4 e5\n" + make_game())


def test_windows_line_endings_are_tolerated():
    text = make_game().replace("\n", "\r\n")

    (game,) = split(text)

    assert game.headers["Result"] == "1-0"
    assert game.raw == text.encode("utf-8")


def test_header_values_may_contain_quotes_and_brackets():
    (game,) = split(make_game(extra_headers=[("Opening", 'King\'s "Gambit" [B]')]))

    assert game.headers["Opening"] == 'King\'s "Gambit" [B]'


def test_a_last_game_cut_in_the_middle_of_the_movetext_is_an_error():
    cut = make_game().split(" 2. Nf3")[0]

    with pytest.raises(TruncatedDumpError, match="aaaaaaaa"):
        split(make_game("zzzzzzzz") + cut)


def test_a_last_game_cut_inside_the_headers_is_an_error():
    cut = make_game("bbbbbbbb")[:90]

    with pytest.raises(TruncatedDumpError):
        split(make_game("aaaaaaaa") + cut)


def test_games_before_a_truncation_are_still_yielded():
    cut = make_game().split(" 2. Nf3")[0]
    stream = split_games(io.BytesIO((make_game("zzzzzzzz") + cut).encode("utf-8")))

    assert next(stream).headers["Site"].endswith("zzzzzzzz")
    with pytest.raises(TruncatedDumpError):
        next(stream)


def test_an_unfinished_game_marked_with_a_star_result_is_not_truncated():
    (game,) = split(make_game(result="*"))

    assert game.headers["Result"] == "*"


@pytest.mark.parametrize(
    ("line", "expected"),
    [
        (b'[Event "Rated Blitz game"]\n', ("Event", "Rated Blitz game")),
        (b'  [Event "x"]  \r\n', ("Event", "x")),
        (b'[Event ""]', ("Event", "")),
        (b'[Event "]', ("Event", '"')),
        (b'[Event x"]', ("Event", 'x"')),
        (b'[Event "x]', ("Event", '"x')),
        (b"[Event x]", ("Event", "x")),
        (b"[Event]", ("Event", "")),
        (b'[Event "a b c"]', ("Event", "a b c")),
    ],
)
def test_parse_header_line(line, expected):
    assert parse_header_line(line) == expected


@pytest.mark.parametrize(
    "line", [b'Event "x"]', b'[Event "x"', b"1. e4 e5", b"", b"\n", b'[Site "https://lich']
)
def test_a_line_that_is_not_a_complete_tag_is_not_a_header(line):
    assert parse_header_line(line) is None


def test_invalid_utf8_in_a_header_is_replaced_not_fatal():
    assert parse_header_line(b'[Wh\xffite "Zo\xff"]') == ("Wh\ufffdite", "Zo\ufffd")


def test_a_truncated_game_without_a_site_is_reported_as_such():
    with pytest.raises(TruncatedDumpError, match=r"\(unknown site\)"):
        split('[Event "x"]\n')


def test_the_error_for_text_before_the_first_header_shows_the_first_60_bytes():
    junk = "x" * 100

    with pytest.raises(PgnFormatError) as error:
        split(junk + "\n" + make_game())

    assert str(error.value) == f"text before the first header: {junk[:60].encode()!r}"
