"""Move-by-move comparison of two sets of games (our arena against fastchess)."""

from chess_engine.eval.compare import compare_games, format_comparison
from chess_engine.eval.fastchess import PgnGame

START = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
OTHER = "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1"


def game(white, black, moves, result="1/2-1/2", fen=START, pair=1, detail="", termination="normal"):
    return PgnGame(
        pair=pair,
        white=white,
        black=black,
        start_fen=fen,
        moves=tuple(moves),
        result=result,
        termination=termination,
        detail=detail,
    )


def test_identical_games_match():
    a = [game("x", "y", ["e2e4", "e7e5"]), game("y", "x", ["d2d4", "d7d5"], pair=1)]
    b = [game("x", "y", ["e2e4", "e7e5"]), game("y", "x", ["d2d4", "d7d5"], pair=1)]

    comparison = compare_games(a, b, player="x")

    assert comparison.total == 2
    assert comparison.identical == 2
    assert comparison.differences == ()
    assert comparison.unmatched == ()


def test_games_are_matched_by_position_and_colour_not_by_order_or_names():
    arena = [game("ab2", "ab3", ["e2e4"]), game("ab3", "ab2", ["d2d4"])]
    fast = [game("ab3", "ab2", ["d2d4"], pair=7), game("ab2", "ab3", ["e2e4"], pair=7)]

    assert compare_games(arena, fast, player="ab2").identical == 2


def test_the_same_opening_with_the_same_player_as_white_twice_is_not_ambiguous():
    first = [game("x", "y", ["e2e4"], fen=START), game("x", "y", ["d2d4"], fen=OTHER)]
    second = [game("x", "y", ["d2d4"], fen=OTHER), game("x", "y", ["e2e4"], fen=START)]

    assert compare_games(first, second, player="x").identical == 2


def test_diverging_game_reports_the_first_different_move():
    arena = [game("x", "y", ["e2e4", "e7e5", "g1f3", "b8c6"])]
    fast = [game("x", "y", ["e2e4", "e7e5", "b1c3", "b8c6"])]

    comparison = compare_games(arena, fast, player="x")

    assert comparison.identical == 0
    (difference,) = comparison.differences
    assert difference.ply == 3  # 1-based index of the first different ply
    assert difference.arena_move == "g1f3"
    assert difference.other_move == "b1c3"
    assert difference.start_fen == START
    assert difference.white == "x"
    assert "ply 3" in difference.cause
    assert "jugada distinta" in difference.cause


def test_a_game_that_stops_early_is_explained_by_how_it_ended():
    arena = [game("x", "y", ["e2e4", "e7e5", "g1f3", "b8c6"], result="1/2-1/2")]
    fast = [
        game(
            "x",
            "y",
            ["e2e4", "e7e5"],
            result="1/2-1/2",
            detail="Draw by adjudication",
            termination="adjudication",
        )
    ]

    (difference,) = compare_games(arena, fast, player="x").differences

    assert difference.ply == 3
    assert difference.arena_move == "g1f3"
    assert difference.other_move is None
    assert "Draw by adjudication" in difference.cause
    assert "termina antes" in difference.cause


def test_a_longer_fastchess_game_is_explained_by_the_arena_ending():
    arena = [game("x", "y", ["e2e4"], detail="")]
    fast = [game("x", "y", ["e2e4", "e7e5"], detail="")]

    (difference,) = compare_games(arena, fast, player="x").differences

    assert difference.arena_move is None
    assert difference.other_move == "e7e5"
    assert "arena" in difference.cause


def test_same_moves_but_different_result_is_reported():
    arena = [game("x", "y", ["e2e4"], result="1-0")]
    fast = [game("x", "y", ["e2e4"], result="1/2-1/2")]

    (difference,) = compare_games(arena, fast, player="x").differences

    assert difference.ply is None
    assert "resultado" in difference.cause


def test_a_game_present_on_one_side_only_is_unmatched():
    arena = [game("x", "y", ["e2e4"]), game("y", "x", ["e2e4"])]
    fast = [game("x", "y", ["e2e4"])]

    comparison = compare_games(arena, fast, player="x")

    assert comparison.total == 2
    assert comparison.identical == 1
    assert len(comparison.unmatched) == 1


def test_the_report_lists_counts_and_each_difference():
    arena = [game("x", "y", ["e2e4", "e7e5"]), game("y", "x", ["d2d4"])]
    fast = [game("x", "y", ["e2e4", "c7c5"]), game("y", "x", ["d2d4"])]

    text = format_comparison(compare_games(arena, fast, player="x"))

    assert "Partidas idénticas: 1 de 2" in text
    assert "Partidas distintas: 1" in text
    assert "e7e5" in text
    assert "c7c5" in text
    assert START in text


def test_how_the_other_side_ended_is_the_cause_when_it_has_no_comment():
    arena = [game("x", "y", ["e2e4", "e7e5"])]
    other = [game("x", "y", ["e2e4"], termination="time forfeit", detail="")]

    (difference,) = compare_games(arena, other, player="x").differences

    assert difference.cause == "fastchess termina antes (ply 1): time forfeit"


def test_an_unexplained_early_end_says_so():
    arena = [game("x", "y", ["e2e4", "e7e5"])]
    other = [game("x", "y", ["e2e4"], termination="")]

    (difference,) = compare_games(arena, other, player="x").differences

    assert difference.cause == "fastchess termina antes (ply 1): sin motivo"


def test_the_arena_side_is_explained_the_same_way():
    detailed = [game("x", "y", ["e2e4"], detail="Draw by x")]
    plain = [game("x", "y", ["e2e4"], termination="adjudication", detail="")]
    empty = [game("x", "y", ["e2e4"], termination="")]
    longer = [game("x", "y", ["e2e4", "e7e5"])]

    causes = [
        compare_games(side, longer, player="x").differences[0].cause
        for side in (detailed, plain, empty)
    ]

    assert causes == [
        "la arena termina antes (ply 1): Draw by x",
        "la arena termina antes (ply 1): adjudication",
        "la arena termina antes (ply 1): sin motivo",
    ]


def test_a_detail_wins_over_the_termination_header():
    arena = [game("x", "y", ["e2e4", "e7e5"])]
    other = [game("x", "y", ["e2e4"], termination="normal", detail="White mates")]

    (difference,) = compare_games(arena, other, player="x").differences

    assert difference.cause.endswith("White mates")


def test_difference_keeps_both_names():
    arena = [game("x", "y", ["e2e4"])]
    other = [game("x", "y", ["d2d4"])]

    (difference,) = compare_games(arena, other, player="x").differences

    assert (difference.white, difference.black) == ("x", "y")


def test_three_games_of_the_same_opening_and_colour_are_all_compared():
    first = [game("x", "y", [m]) for m in ("e2e4", "d2d4", "c2c4")]
    second = [game("x", "y", [m]) for m in ("e2e4", "d2d4", "g1f3")]

    comparison = compare_games(first, second, player="x")

    assert comparison.total == 3
    assert comparison.identical == 2
    assert len(comparison.differences) == 1


def test_differences_are_sorted_by_opening_then_colour():
    fens = [START, OTHER, "8/8/8/8/8/8/8/K6k w - - 0 1"]
    arena = [game("x", "y", ["e2e4"], fen=fen) for fen in reversed(fens)]
    other = [game("x", "y", ["d2d4"], fen=fen) for fen in fens]

    differences = compare_games(arena, other, player="x").differences

    assert [d.start_fen for d in differences] == sorted(fens)


def test_the_report_is_exact():
    arena = [game("x", "y", ["e2e4", "e7e5"]), game("y", "x", ["d2d4"], fen=OTHER)]
    other = [game("x", "y", ["e2e4", "c7c5"])]

    text = format_comparison(compare_games(arena, other, player="x"))

    assert text.splitlines() == [
        "Partidas idénticas: 0 de 2",
        "Partidas distintas: 1",
        "Partidas sin pareja: 1",
        "",
        f"- Apertura: {START}",
        "  Blancas: x; negras: y",
        "  Primera jugada distinta: ply 2; arena e7e5; fastchess c7c5",
        "  Causa probable: jugada distinta en ply 2: arena e7e5 contra fastchess c7c5",
        "",
        f"- Sin pareja: y contra x desde {OTHER}",
    ]
    assert text.endswith(f"desde {OTHER}\n")
