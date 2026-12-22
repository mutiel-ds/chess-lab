"""Header-level filters, applied without building python-chess games."""

import pytest
from conftest import make_game, raw_game, to_raw

from chess_engine.data.filters import REASONS, Filters, discard_reason, estimated_seconds, game_id

DEFAULT = Filters()


def reason(filters=DEFAULT, **game):
    return discard_reason(filters, raw_game(**game))


def test_a_game_that_passes_every_filter_has_no_reason():
    assert reason() is None


def test_reasons_are_listed_in_the_order_they_are_checked():
    assert REASONS == (
        "not_standard",
        "no_site",
        "elo_missing",
        "elo_too_low",
        "bot",
        "time_control_unknown",
        "bullet",
        "correspondence",
        "result",
        "termination",
        "no_eval",
    )


# --- Elo -------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("white", "black", "expected"),
    [
        ("2001", "2001", None),
        ("2000", "2500", "elo_too_low"),
        ("2500", "2000", "elo_too_low"),
        ("1999", "2500", "elo_too_low"),
        ("2500", "1500", "elo_too_low"),
        ("2500", "?", "elo_missing"),
        ("?", "2500", "elo_missing"),
        (None, "2500", "elo_missing"),
        ("2500", None, "elo_missing"),
        ("abc", "2500", "elo_missing"),
    ],
)
def test_elo_must_be_strictly_above_the_threshold_for_both_players(white, black, expected):
    assert reason(white_elo=white, black_elo=black) == expected


def test_a_missing_elo_wins_over_a_low_one():
    assert reason(white_elo="?", black_elo="1500") == "elo_missing"
    assert reason(white_elo="1500", black_elo="?") == "elo_missing"


def test_the_elo_threshold_is_configurable():
    strict = Filters(elo_above=2200)

    assert reason(strict, white_elo="2200", black_elo="2300") == "elo_too_low"
    assert reason(strict, white_elo="2201", black_elo="2300") is None


# --- BOT -------------------------------------------------------------------------------------


@pytest.mark.parametrize("side", ["white_title", "black_title"])
def test_games_with_a_bot_are_discarded(side):
    assert reason(**{side: "BOT"}) == "bot"


def test_other_titles_are_kept():
    assert reason(white_title="GM", black_title="IM") is None


def test_excluded_titles_are_configurable():
    assert reason(Filters(exclude_titles=()), white_title="BOT") is None
    assert reason(Filters(exclude_titles=("BOT", "GM")), black_title="GM") == "bot"


# --- Time control ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("time_control", "expected"),
    [
        ("300+3", 420),
        ("60+0", 60),
        ("0+1", 40),
        ("180+0", 180),
        ("600+5", 800),
        ("15+0", 15),
    ],
)
def test_estimated_duration_is_base_plus_forty_times_the_increment(time_control, expected):
    assert estimated_seconds(time_control, 40) == expected


def test_the_increment_factor_is_a_parameter():
    assert estimated_seconds("60+2", 20) == 100


@pytest.mark.parametrize("time_control", ["-", "?", "", "abc", "300", "300+", "+3", "3+x", "1/2+3"])
def test_unreadable_or_absent_time_controls_have_no_duration(time_control):
    assert estimated_seconds(time_control, 40) is None


@pytest.mark.parametrize(
    ("time_control", "expected"),
    [
        ("60+0", "bullet"),
        ("29+0", "bullet"),
        ("179+0", "bullet"),
        ("60+2", "bullet"),  # 60 + 80 = 140
        ("120+1", "bullet"),  # 160
        ("60+3", None),  # 180 exactly is blitz
        ("180+0", None),
        ("300+3", None),
        ("600+0", None),
        ("0+0", "bullet"),
    ],
)
def test_bullet_is_below_180_estimated_seconds(time_control, expected):
    assert reason(time_control=time_control) == expected


def test_speed_comes_from_time_control_not_from_the_event_text():
    # The Event text of the fixture says Blitz, yet 60+0 is bullet.
    assert reason(time_control="60+0") == "bullet"
    # And a long game stays even if Event says Bullet.
    game = raw_game(time_control="600+0")
    game.headers["Event"] = "Rated Bullet game"
    assert discard_reason(DEFAULT, game) is None


def test_the_bullet_threshold_is_configurable():
    rapid_only = Filters(min_estimated_seconds=480)

    assert reason(rapid_only, time_control="300+3") == "bullet"
    assert reason(rapid_only, time_control="480+0") is None


def test_a_missing_time_control_is_unknown():
    game = raw_game()
    del game.headers["TimeControl"]

    assert discard_reason(DEFAULT, game) == "time_control_unknown"


def test_a_garbled_time_control_is_unknown():
    assert reason(time_control="?") == "time_control_unknown"


def test_correspondence_is_kept_by_default():
    assert reason(time_control="-") is None


def test_correspondence_can_be_dropped():
    assert reason(Filters(correspondence="drop"), time_control="-") == "correspondence"


# --- Result, termination, eval, variant ------------------------------------------------------


@pytest.mark.parametrize("result", ["1-0", "0-1", "1/2-1/2"])
def test_decisive_and_drawn_results_are_kept(result):
    assert reason(result=result) is None


@pytest.mark.parametrize("result", ["*", "", "2-0"])
def test_other_results_are_discarded(result):
    assert reason(result=result) == "result"


@pytest.mark.parametrize("termination", ["Abandoned", "Rules infraction"])
def test_abandoned_games_and_rule_infractions_are_discarded(termination):
    assert reason(termination=termination) == "termination"


@pytest.mark.parametrize("termination", ["Normal", "Time forfeit", "Unterminated"])
def test_other_terminations_are_kept(termination):
    assert reason(termination=termination) is None


def test_excluded_terminations_are_configurable():
    assert reason(Filters(exclude_terminations=()), termination="Abandoned") is None
    assert reason(Filters(exclude_terminations=("Time forfeit",)), termination="Time forfeit") == (
        "termination"
    )


def test_a_missing_termination_is_kept():
    game = raw_game()
    del game.headers["Termination"]

    assert discard_reason(DEFAULT, game) is None


def test_games_without_eval_are_discarded():
    assert reason(with_eval=False) == "no_eval"


def test_the_eval_requirement_can_be_turned_off():
    assert reason(Filters(require_eval=False), with_eval=False) is None


def test_clock_comments_alone_are_not_evals():
    text = make_game(with_eval=False).replace("1. e4", "1. e4 { [%clk 0:05:00] }")

    assert discard_reason(DEFAULT, to_raw(text)) == "no_eval"


@pytest.mark.parametrize(
    "extra",
    [
        [("FEN", "8/8/8/8/8/8/8/K6k w - - 0 1")],
        [("SetUp", "1")],
    ],
)
def test_games_from_a_custom_position_are_discarded(extra):
    assert reason(extra_headers=extra) == "not_standard"


@pytest.mark.parametrize("variant", ["Chess960", "Crazyhouse", "From Position"])
def test_other_variants_are_discarded(variant):
    assert reason(variant=variant) == "not_standard"


def test_a_missing_variant_is_accepted():
    assert reason(variant=None) is None


def test_the_site_must_be_a_lichess_game_url():
    game = raw_game()
    game.headers["Site"] = "?"

    assert discard_reason(DEFAULT, game) == "no_site"


def test_a_missing_site_is_a_reason():
    game = raw_game()
    del game.headers["Site"]

    assert discard_reason(DEFAULT, game) == "no_site"


# --- Precedence ------------------------------------------------------------------------------


def test_the_first_matching_reason_is_the_one_reported():
    assert reason(white_elo="1500", time_control="60+0", with_eval=False) == "elo_too_low"
    assert reason(time_control="60+0", with_eval=False) == "bullet"
    assert reason(white_title="BOT", time_control="60+0") == "bot"
    assert reason(result="*", termination="Abandoned", with_eval=False) == "result"
    assert reason(termination="Abandoned", with_eval=False) == "termination"
    assert reason(variant="Chess960", white_elo="1500") == "not_standard"


# --- game_id ---------------------------------------------------------------------------------


def test_game_id_is_the_last_part_of_the_site():
    assert game_id(raw_game("AbCd1234").headers) == "AbCd1234"


def test_game_id_of_the_site_format_used_since_october_2026():
    """Lichess dumps moved from ``lichess.org/<id>`` to ``lichess.org/game/<id>``."""
    assert game_id({"Site": "https://lichess.org/game/Q8ku5wgM"}) == "Q8ku5wgM"


@pytest.mark.parametrize(
    "site",
    [
        "?",
        "",
        "https://example.com/abcdefgh",
        "https://lichess.org/",
        "https://lichess.org/game/",
        "https://lichess.org/study/abcdefgh",
    ],
)
def test_game_id_of_a_foreign_site_is_none(site):
    assert game_id({"Site": site}) is None


def test_game_id_without_site_is_none():
    assert game_id({}) is None


# --- Filters ---------------------------------------------------------------------------------


def test_defaults_are_the_ones_of_the_spec():
    assert Filters().to_dict() == {
        "elo_above": 2000,
        "min_estimated_seconds": 180,
        "increment_factor": 40,
        "correspondence": "keep",
        "require_eval": True,
        "exclude_titles": ["BOT"],
        "exclude_terminations": ["Abandoned", "Rules infraction"],
    }


def test_from_mapping_fills_in_defaults():
    assert Filters.from_mapping({"elo_above": 2200}) == Filters(elo_above=2200)
    assert Filters.from_mapping({}) == Filters()


def test_to_dict_round_trips():
    filters = Filters(
        elo_above=2100,
        min_estimated_seconds=300,
        increment_factor=30,
        correspondence="drop",
        require_eval=False,
        exclude_titles=("BOT", "NM"),
        exclude_terminations=(),
    )

    assert Filters.from_mapping(filters.to_dict()) == filters


def test_lists_in_the_mapping_become_tuples():
    assert Filters.from_mapping({"exclude_titles": ["BOT", "GM"]}).exclude_titles == ("BOT", "GM")


@pytest.mark.parametrize("key", ["elo_above", "min_estimated_seconds", "increment_factor"])
def test_zero_is_a_valid_number(key):
    assert getattr(Filters.from_mapping({key: 0}), key) == 0


def test_unknown_keys_are_rejected():
    with pytest.raises(ValueError, match="elo_abov"):
        Filters.from_mapping({"elo_abov": 2000})


@pytest.mark.parametrize(
    "bad",
    [
        {"elo_above": "2000"},
        {"elo_above": True},
        {"elo_above": -1},
        {"min_estimated_seconds": 1.5},
        {"increment_factor": -1},
        {"correspondence": "maybe"},
        {"require_eval": "yes"},
        {"exclude_titles": "BOT"},
        {"exclude_titles": [1]},
        {"exclude_terminations": "Abandoned"},
    ],
)
def test_wrong_values_are_rejected(bad):
    with pytest.raises(ValueError, match=next(iter(bad))):
        Filters.from_mapping(bad)


def test_filters_are_immutable():
    with pytest.raises(AttributeError):
        Filters().elo_above = 1  # type: ignore[misc]
