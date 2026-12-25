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
from faintpath.chance import ALARM, WEAK, Chance, false_signals
from faintpath.motion import Viewpoints


def strongest(images: np.ndarray, count: int = 3, processes: int = 1) -> list[float]:
    """Return the strongest false signal of some searches."""
    search = replace(SEARCH, processes=processes)
    found = search(images, WEIGHT, VIEWS, DETECTORS)
    return [s[0] for s in false_signals(search, images, WEIGHT, VIEWS, DETECTORS, found, count)]


def test_stronger_signals_are_less_likely_chance():
    searches = [np.array([6.2, 5.5, 5.1, 4.9]), np.array([5.3]), np.zeros(0)]
    chance = Chance.of(searches)
    assert chance.weak == pytest.approx(5 / 3)  # one more than counted, to be careful
    assert chance.expected(WEAK) == pytest.approx(chance.weak)

    signals = np.arange(3, 12, 0.1).tolist()
    values = [chance(signal) for signal in signals]
    assert all(np.diff(values) <= 0)
    assert values[0] == pytest.approx(1, abs=0.001)
    assert 0 <= values[-1] < 1e-6
    law = Chance(chance.weak)
    assert law(law.level()) == pytest.approx(ALARM, abs=0.001)
    assert law(law.level(0.5)) == pytest.approx(0.5, abs=0.001)


def test_what_several_searches_show_is_never_called_rare():
    usual = Chance(12)
    signal = usual.level(0.01)

    assert Chance(12, (signal + 1, *[5.5] * 9))(signal) == usual(signal)
    assert Chance(12, (signal + 1, signal, *[5.5] * 8))(signal) == 0.2
    unusual = Chance(12, (8.0, 7.5, 7.0, *[5.5] * 7))
    assert unusual(7.4) == 0.2
    assert unusual.level() == pytest.approx(7.5, abs=0.001)
    assert unusual(7.6) == usual(7.6)


def test_more_weak_signals_make_a_strong_one_less_special():
    calm, difficult = Chance(3), Chance(30)
    assert difficult(6.5) == pytest.approx(10 * calm(6.5), rel=0.15)
    assert difficult.level() > calm.level() + 0.4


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
        stated.append(Chance.of(searches)(found.signal[0]))
    assert np.mean(np.array(stated) < ALARM) <= 0.15
    assert np.median(stated) > 0.2
