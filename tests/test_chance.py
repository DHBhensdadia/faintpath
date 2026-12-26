from dataclasses import replace

import numpy as np
import pytest
from test_orbit_search import (
    BODY,
    DETECTORS,
    EMPTY,
    IMAGES,
    SEARCH,
    STEP,
    VIEWS,
    WEIGHT,
    add,
    light,
    noise,
)

from faintpath import chance as module
from faintpath.chance import ALARM, COVERED, EACH, STEEP, Chance, enough_searches, false_signals
from faintpath.motion import Viewpoints


def strongest(images: np.ndarray, count: int = 3, processes: int = 1) -> list[float]:
    """Return the strongest false signal of some searches."""
    search = replace(SEARCH, processes=processes)
    found = search(images, WEIGHT, VIEWS, DETECTORS)
    return [s[0] for s in false_signals(search, images, WEIGHT, VIEWS, DETECTORS, found, count)]


def false(rng: np.random.Generator, many: float, area: float) -> np.ndarray:
    """Return the signals of an empty search, where strong ones cover weaker ones around them."""
    signals = np.sort(4 + rng.exponential(1 / STEEP, rng.poisson(many * area)))[::-1]
    side, reach = np.sqrt(area), np.sqrt(COVERED)
    places = rng.uniform(0, side, (len(signals), 2))
    kept: list[int] = []
    for k, place in enumerate(places):
        away = np.abs(places[kept] - place)
        away = np.minimum(away, side - away)  # without borders
        if not np.any(np.all(away < reach / 2, axis=1)):
            kept.append(k)
    return signals[kept]


@pytest.mark.parametrize(("many", "side"), [(0.001, 500), (0.01, 500), (0.03, 350), (0.003, 200)])
def test_the_law_knows_that_signals_cover_each_other(many: float, side: float):
    rng = np.random.default_rng(1)
    area = side**2
    searches = [false(rng, many, area) for _ in range(400)]
    count = enough_searches(area)

    stated = [Chance.of(searches[k : k + count], area) for k in range(0, 400 - count, count)]

    level = np.quantile([one.max(initial=0) for one in searches], 0.9)
    assert np.mean([Chance(c.start, c.count, c.covered)(level) for c in stated]) == pytest.approx(
        0.1, abs=0.04
    )


def test_stronger_signals_are_less_likely_chance():
    chance = Chance(5.2, 10, 0.04)
    assert chance.expected(5.2) == pytest.approx(10)

    signals = np.arange(3, 12, 0.1).tolist()
    values = [chance(signal) for signal in signals]
    assert all(np.diff(values) <= 0)
    assert values[0] == pytest.approx(1, abs=0.001)
    assert 0 <= values[-1] < 1e-6
    assert chance(chance.level()) == pytest.approx(ALARM, abs=0.001)
    assert chance(chance.level(0.5)) == pytest.approx(0.5, abs=0.001)


def test_what_several_searches_show_is_never_called_rare():
    usual = Chance(5.2, 10, 0.04)
    signal = usual.level(0.02)

    # One accident says nothing.
    assert Chance(5.2, 10, 0.04, (signal + 0.1, *[5.5] * 9))(signal) == usual(signal)
    two = Chance(5.2, 10, 0.04, (signal + 0.1, signal, *[5.5] * 8))
    assert not two.unusual()
    assert two(signal) == 0.2
    assert two.level() == pytest.approx(signal, abs=0.001)
    assert two(signal + 0.2) == usual(signal + 0.2)


def test_where_the_law_is_wrong_the_searches_tell_what_is_usual():
    """The strongest signals of a place like Polaris, and what the chance of another one is there."""
    rng = np.random.default_rng(3)
    usual = Chance(5.2, 10, 0.04)
    stated = []
    for _ in range(400):
        *tops, another = (9 + 0.8 * rng.gumbel(size=11)).tolist()
        place = replace(usual, tops=tuple(tops))
        assert place.unusual()
        stated.append(place(another))
        assert place(another) >= usual(another)
    # The law alone would call nearly all of them impossible.
    assert usual(9) < 1e-5
    shares = [np.mean(np.array(stated) < limit) for limit in (0.05, 0.2, 0.5)]
    np.testing.assert_allclose(shares, [0.05, 0.2, 0.5], atol=0.06)
    assert np.mean(np.array(stated) < 0.001) < 0.02
    # A body that is much stronger is still found.
    assert np.median([replace(usual, tops=(9.0, 9.6, 10.4, 8.7, 11.2))(30)]) < 1e-6


def test_equal_signals_do_not_make_a_place_too_sure():
    chance = Chance(5.2, 10, 0.04, (9.0,) * 10)
    assert chance.unusual()
    assert chance(9.1) == pytest.approx(1 - np.exp(-np.exp(-0.1 * STEEP - np.euler_gamma)))
    assert not Chance(5.2, 10, 0.04).unusual()
    assert Chance(5.2, 10, 0.04, (9.0,))(9.1) == Chance(5.2, 10, 0.04)(9.1)


def test_covered_signals_count_too():
    """Two signals in a small field have covered some others. Strong ones come from all of them."""
    chance = Chance.of([np.array([5.5, 5.0, 4.5, 4.2])] * 10, 2 * EACH)

    assert chance.start == 5
    assert chance.expected(5) == pytest.approx(2)
    share = COVERED / (2 * EACH)
    every = np.expm1(2 * share) / share
    assert every == pytest.approx(2.46, abs=0.01)
    assert chance.expected(7) == pytest.approx(every * np.exp(-2 * STEEP), rel=0.01)


def test_searches_that_find_nothing_at_all():
    chance = Chance.of([np.zeros(0)] * 10, 250_000)
    assert chance(4) == pytest.approx(0.1, abs=0.01)
    assert chance.level() < 4.5


def test_small_fields_are_searched_more_often():
    assert enough_searches(600.0**2) == enough_searches(300.0**2) == 10
    assert enough_searches(200.0**2) == 16
    assert enough_searches(20.0**2) == 40


def test_more_weak_signals_make_a_strong_one_less_special():
    calm, difficult = Chance(5, 2, 0.04), Chance(5, 20, 0.04)
    assert difficult(6.5) > 10 * calm(6.5)
    assert difficult.level() > calm.level() + 0.5


def test_the_light_of_a_strong_candidate_does_not_count_as_chance(monkeypatch: pytest.MonkeyPatch):
    images = light(add(EMPTY, BODY, 10))
    hidden, again = strongest(images), strongest(images, processes=2)
    monkeypatch.setattr(module, "STRONG", 999)
    shown = strongest(images)

    assert hidden == again
    assert 3 < min(hidden) <= max(hidden) < 6.5
    assert max(shown) > max(hidden)


def test_a_body_that_is_not_hidden_is_lost_in_another_order(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(module, "STRONG", 99)
    images = light(add(EMPTY, BODY, 2))

    others = strongest(images, 6)

    assert SEARCH(images, WEIGHT, VIEWS, DETECTORS).signal[0] > 8
    assert max(others) < 0.85 * SEARCH(images, WEIGHT, VIEWS, DETECTORS).signal[0]
    assert len(set(others)) == 6


def test_errors_that_stay_for_days_still_count():
    """Beside a star the same error is often there for some days, and then another one."""
    steps = STEP * (np.arange(121) - 60)
    images = noise(2)
    for k, row in enumerate(range(0, IMAGES, 6)):
        north, west = 40 * np.cos(k), 6.0 * k - 12
        away = (steps[:, None] - north) ** 2 + (steps - west) ** 2
        images[row : row + 6] += 2.4 * np.exp(-away / 34)
    images = light(images)

    in_blocks = strongest(images, 8)
    rng = np.random.default_rng(1)
    orders = [rng.permutation(IMAGES // 2).repeat(2) * 2 for _ in range(8)]
    each = [
        SEARCH(images, WEIGHT, Viewpoints(VIEWS.mjd[o], VIEWS.place[o]), DETECTORS).signal[0]
        for o in orders
    ]

    assert np.mean(in_blocks) > np.mean(each) + 0.2


def test_pure_noise_seldom_gives_an_alarm():
    stated = []
    for seed in range(20):
        images = light(noise(100 + seed))
        found = SEARCH(images, WEIGHT, VIEWS, DETECTORS)
        searches = false_signals(SEARCH, images, WEIGHT, VIEWS, DETECTORS, found, 4)
        stated.append(Chance.of([*searches], SEARCH.area)(found.signal[0]))
    assert np.mean(np.array(stated) < ALARM) <= 0.15
    assert np.median(stated) > 0.2
