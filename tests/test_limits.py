import csv

import numpy as np
import pytest

from faintpath.limits import COLOURS, HALF, MOST, Limits, light_of_a_unit
from faintpath.planet import Planet
from faintpath.planting import Places
from faintpath.reflection import KINDS

DISTANCE = np.geomspace(30, 500, 400)
NEEDED = 1e-8
PLACES = np.random.default_rng(5).uniform(-190, 190, (400, 2))


def limits(spread: float = 0, never: int = 0, **more: object) -> Limits:
    """Return limits for planets that all need about the same light.

    A planet with the radius of the Earth gives a light of 1 / distance**4, and must have 1e-8.
    """
    rng = np.random.default_rng(3)
    needed = np.tile(NEEDED * DISTANCE**4 * 10 ** (0.4 * rng.normal(0, spread, 400)), (11, 1))
    needed[0] = 25 * 10 ** (0.4 * rng.normal(0, spread, 400))
    needed[:, rng.permutation(400)[:never]] = np.inf
    seen = np.array([True] * 20 + [False] * 10)
    values = {"searched": (30.0, 500.0), "predicted": seen, "found": np.roll(seen, 1)} | more
    return Limits(DISTANCE, PLACES, needed, **values)  # ty: ignore[invalid-argument-type]


def test_light_of_grey_planets():
    waves = np.array([0.551, 0.93, 1.37, 2.0, np.nan])
    places = Places(np.zeros((5, 2)), np.isfinite(waves), waves, waves / 40)

    light = light_of_a_unit([places], np.full(5, 100.0))[0, 0]

    # Magnitudes of the Sun (AB): 4.81 in V, and 4.51, 4.60 and 5.00 in the detectors 1 to 3.
    assert light == pytest.approx([1, 1.318, 1.213, 0.839, 0], rel=0.05)


def test_light_of_the_darkest_and_the_brightest_planet():
    waves = np.array([0.93, 1.6, 2.0])
    places = Places(np.zeros((3, 2)), np.ones(3, bool), waves, waves / 40)
    distance = np.array([100.0, 200, 400])

    light = light_of_a_unit([places, places], distance)

    assert light.shape == (len(COLOURS), 2, 3)
    for name, kind in KINDS.items():
        dark, bright = (
            light[COLOURS.index(f"{name}, {end}"), 1] for end in ("darkest", "brightest")
        )
        for k in range(3):
            low, high = Planet(kind, (2.0, 3.0), float(distance[k])).light(waves, waves / 40)
            assert 4 * dark[k] == pytest.approx(low[k])
            assert 9 * bright[k] == pytest.approx(high[k])


def test_the_brightness_of_the_faintest_planets():
    half, spread = limits(0.3).magnitude(HALF)
    most, _ = limits(0.3).magnitude(MOST)

    assert half == pytest.approx(23.9 - 2.5 * np.log10(25), abs=0.05)
    assert half - most == pytest.approx(1.2816 * 0.3, abs=0.06)
    assert spread == pytest.approx(1.2533 * 0.3 / np.sqrt(400), rel=0.35)


def test_the_uncertainty_holds_for_other_planets():
    all_planets = limits(0.3)
    truth = 23.9 - 2.5 * np.log10(25)
    rng = np.random.default_rng(8)
    nothing = np.zeros(0, bool)
    inside = 0
    for _ in range(300):
        needed = 25 * 10 ** (0.4 * rng.normal(0, 0.3, (1, 100)))
        few = Limits(DISTANCE[:100], PLACES[:100], needed, (30, 500), nothing, nothing)
        limit, spread = few.magnitude(HALF)
        inside += abs(limit - truth) < spread

    assert 0.62 < inside / 300 < 0.76
    assert all_planets.magnitude(HALF)[1] < 0.03


def test_planets_beside_a_candidate_say_nothing():
    some = limits(never=30)
    some.needed[:, :100] = np.nan
    left = np.count_nonzero(~np.isnan(some.needed[0]))

    assert some.count == left == 300
    assert "measured with 300 synthetic planets:\n" in some.text()


def test_planets_that_are_never_found_count():
    some, spread = limits(0.3, never=100).magnitude(HALF)
    assert some == pytest.approx(23.9 - 2.5 * np.log10(25) - 0.43 * 0.3, abs=0.06)
    assert spread > 0

    many, unknown = limits(0.3, never=100).magnitude(MOST)
    assert many == -np.inf
    assert np.isnan(unknown)


def test_planets_beside_a_real_candidate_do_not_count():
    clear = limits(0.3)
    needed = clear.needed.copy()
    needed[:, ::2] = np.nan

    half, _ = Limits(DISTANCE, PLACES, needed, (30, 500), clear.predicted, clear.found).magnitude(
        HALF
    )

    assert half == pytest.approx(clear.magnitude(HALF)[0], abs=0.06)


def test_size_and_distance():
    even = limits()
    radius = even.smallest("rock, darkest", np.array([50.0, 100, 200]), MOST)

    # 1e-8 = radius**2 / distance**4
    assert radius == pytest.approx([0.25, 1, 4])
    assert even.reach("rock, darkest", 1, MOST) == pytest.approx(100, rel=0.04)
    assert even.reach("rock, darkest", 1000, MOST) == pytest.approx(500)
    assert np.isnan(even.reach("rock, darkest", 0.01, MOST))
    assert limits(0.3).reach("rock, darkest", 1, MOST) < even.reach("rock, darkest", 1, MOST)
    assert np.isnan(limits(never=200).reach("rock, darkest", 1000, MOST))


def test_planets_count_for_similar_distances():
    even = limits()
    near = DISTANCE < 100
    needed = np.where(near, 16, 1) * even.needed

    own = Limits(DISTANCE, PLACES, needed, (30, 500), even.predicted, even.found)

    # Sixteen times the light is four times the radius.
    change = own.smallest("rock, darkest", np.array([40.0, 300]), HALF)
    change /= even.smallest("rock, darkest", np.array([40.0, 300]), HALF)
    assert change == pytest.approx([4, 1], rel=0.05)


def test_masses_that_exist():
    small, large = limits().reaches(KINDS["neptune"], 10, MOST) or (0, 0)
    assert 100 < small < large < 500
    assert limits().reaches(KINDS["neptune"], 1, MOST) is None


def test_limits_in_words():
    text = limits(0.1).text()

    assert "measured with 400 synthetic planets:\n" in text
    assert "\n- half of the planets with V 20.40 ± 0.01, and nine of ten with V 20.2" in text
    (row,) = [line for line in text.splitlines() if line.startswith("neptune")]
    assert row.split()[1] == "-"
    assert row.count(" AU") == 3
    assert "0 AU" in row
    assert "1 Earth mass  " in text
    assert "again with 30 planets close to their limit. 20 should be\nfound and 10 missed" in text
    assert "28 of 30 had this result." in text
    assert max(len(line) for line in text.splitlines()) <= 100


def test_limits_where_hardly_anything_is_found():
    text = limits(never=300).text()

    assert "\n- not even half of the planets, however bright they are,\n" in text
    (row,) = [line for line in text.splitlines() if line.startswith("rock")]
    assert row.split() == ["rock", "none", "none", "none", "none"]


def test_limits_where_some_planets_are_never_found():
    text = limits(never=80).text()

    assert "\n- half of the planets with V 20." in text
    assert ", but never nine of ten, however bright they are,\n" in text
    assert max(len(line) for line in text.splitlines()) <= 100


def test_a_large_planet_is_found_up_to_the_end_of_the_search():
    needed = limits().needed * 1e-6

    text = Limits(DISTANCE, PLACES, needed, (30, 500), *[np.ones(3, bool)] * 2).text()

    assert ">500 AU" in text


def test_the_table_for_other_programs(tmp_path):
    file = tmp_path / "limits.csv"

    file.write_text(limits().table())

    with file.open() as lines:
        rows = list(csv.DictReader(lines))
    assert len(rows) == (len(COLOURS) - 1) * 2 * 80
    assert {(row["kind"], row["planet"]) for row in rows} >= {("neptune", "darkest")}
    for row in rows:
        assert float(row["radius_earth"]) == pytest.approx(
            float(row["distance_au"]) ** 2 * 1e-4, rel=0.03, abs=0.002
        )
