import math

import pytest

from chess_engine.eval.stats import analyze, elo_from_score, pentanomial, wilson_interval

Z = 1.959963984540054


def elo(score):
    return -400 * math.log10(1 / score - 1)


def test_pentanomial_counts_pairs_from_zero_to_two_points():
    points = [0, 0.5, 0.5, 1, 1, 1, 1.5, 1.5, 1.5, 1.5, 2, 2, 2, 2, 2]

    assert pentanomial(points) == (1, 2, 3, 4, 5)


@pytest.mark.parametrize("bad", [-0.5, 0.25, 2.5])
def test_impossible_pair_points_are_rejected(bad):
    with pytest.raises(ValueError, match="A pair is worth"):
        pentanomial([1, bad])


def test_no_pairs_is_rejected():
    with pytest.raises(ValueError, match="^No pairs to analyze$"):
        analyze([])


@pytest.mark.parametrize(
    ("score", "expected"),
    [(0.5, 0.0), (0.75, 190.848501887865), (0.25, -190.848501887865), (10 / 11, 400.0)],
)
def test_elo_from_score(score, expected):
    assert elo_from_score(score) == pytest.approx(expected, abs=1e-9)


@pytest.mark.parametrize("score", [0.0, 1.0, -0.1, 1.1])
def test_elo_is_undefined_outside_the_open_interval(score):
    with pytest.raises(ValueError, match="Elo is undefined"):
        elo_from_score(score)


def test_score_interval_uses_the_variance_between_pairs():
    # Per-pair scores 1, .75, .5, .25: mean .625, population variance .078125.
    stats = analyze([2, 1.5, 1, 0.5])
    half = Z * math.sqrt(0.078125 / 4)

    assert stats.pairs == 4
    assert stats.pentanomial == (0, 1, 1, 1, 1)
    assert stats.score == pytest.approx(0.625)
    assert stats.score_low == pytest.approx(0.625 - half)
    assert stats.score_high == pytest.approx(0.625 + half)
    assert stats.elo.method == "normal"
    assert stats.elo.value == pytest.approx(elo(0.625))
    assert stats.elo.lower == pytest.approx(elo(0.625 - half))
    assert stats.elo.upper == pytest.approx(elo(0.625 + half))


def test_wilson_interval_of_two_out_of_four():
    low, high = wilson_interval(0.5, 4)

    assert low == pytest.approx(0.1500, abs=1e-4)
    assert high == pytest.approx(0.8500, abs=1e-4)


def test_wilson_interval_of_a_perfect_score():
    low, high = wilson_interval(1.0, 10)

    assert low == pytest.approx(10 / (10 + Z**2))
    assert high == 1.0


def test_wilson_interval_of_a_zero_score():
    low, high = wilson_interval(0.0, 10)

    assert low == 0.0
    assert high == pytest.approx(Z**2 / (10 + Z**2))


def test_an_even_score_is_not_a_negative_zero():
    assert math.copysign(1, elo_from_score(0.5)) == 1


def test_wilson_ends_at_a_perfect_or_zero_score_are_exact():
    # Rounding leaves these a few ulps off for some sample sizes.
    for n in range(1, 200):
        assert wilson_interval(0.0, n)[0] == 0.0
        assert wilson_interval(1.0, n)[1] == 1.0


def test_winning_every_pair_gives_only_a_lower_bound():
    stats = analyze([2] * 10)
    low = 10 / (10 + Z**2)

    assert stats.score == 1.0
    assert (stats.score_low, stats.score_high) == (pytest.approx(low), 1.0)
    assert stats.elo.method == "wilson"
    assert stats.elo.value is None
    assert stats.elo.lower == pytest.approx(elo(low))
    assert stats.elo.upper is None


def test_losing_every_pair_gives_only_an_upper_bound():
    stats = analyze([0] * 10)

    assert stats.score == 0.0
    assert stats.elo.value is None
    assert stats.elo.lower is None
    assert stats.elo.upper == pytest.approx(elo(Z**2 / (10 + Z**2)))


def test_interval_reaching_one_gives_only_a_lower_bound():
    # Mean .875 over two pairs: the normal interval passes 1.
    stats = analyze([2, 1.5])

    assert stats.elo.value is None
    assert stats.elo.upper is None
    assert stats.elo.lower == pytest.approx(elo(wilson_interval(0.875, 2)[0]))


def test_interval_reaching_zero_gives_only_an_upper_bound():
    stats = analyze([0, 0.5])

    assert stats.elo.value is None
    assert stats.elo.lower is None
    assert stats.elo.upper == pytest.approx(elo(wilson_interval(0.125, 2)[1]))


def test_interval_reaching_both_ends_keeps_both_wilson_bounds():
    stats = analyze([0, 2])
    low, high = wilson_interval(0.5, 2)

    assert stats.elo.value is None
    assert stats.elo.lower == pytest.approx(elo(low))
    assert stats.elo.upper == pytest.approx(elo(high))


def test_identical_interior_pairs_do_not_claim_certainty():
    # Zero variance would give a zero-width interval.
    stats = analyze([1] * 4)
    low, high = wilson_interval(0.5, 4)

    assert stats.elo.method == "wilson"
    assert stats.elo.value == pytest.approx(0.0)
    assert stats.elo.lower == pytest.approx(elo(low))
    assert stats.elo.upper == pytest.approx(elo(high))


def test_a_nearly_perfect_score_never_gives_a_stronger_bound_than_a_perfect_one():
    perfect = analyze([2] * 100)
    nearly = analyze([2] * 99 + [1.5])

    assert nearly.elo.lower < perfect.elo.lower


@pytest.mark.parametrize("points", [[0], [2], [1], [0.5], [0, 0], [2, 2], [0, 2], [1.5, 2]])
def test_estimates_are_always_finite_or_absent(points):
    stats = analyze(points)

    assert 0 <= stats.score_low <= stats.score <= stats.score_high <= 1
    for number in (stats.elo.value, stats.elo.lower, stats.elo.upper):
        assert number is None or math.isfinite(number)
