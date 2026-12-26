import csv

import numpy as np
import pytest

from faintpath.limits import COLOURS, HALF, MOST, Limits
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


def test_the_brightness_of_the_faintest_planets():
    half, spread = limits(0.3).magnitude(HALF)
    most, _ = limits(0.3).magnitude(MOST)

    assert half == pytest.approx(23.9 - 2.5 * np.log10(25), abs=0.05)
    assert half - most == pytest.approx(1.2816 * 0.3, abs=0.06)
    assert spread == pytest.approx(1.2533 * 0.3 / np.sqrt(400), rel=0.35)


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


def test_masses_that_exist():
    small, large = limits().reaches(KINDS["neptune"], 10, MOST) or (0, 0)
    assert 100 < small < large < 500
    assert limits().reaches(KINDS["neptune"], 1, MOST) is None


def test_limits_in_words():
    text = limits(0.1).text()

    assert "Measured with 400 synthetic planets in these images:" in text
    assert "\nhalf of all planets as bright as V 20.40 ± 0.01 would have been found" in text
    assert "\nnine of ten of all planets as bright as V 20.2" in text
    (row,) = [line for line in text.splitlines() if line.startswith("neptune")]
    assert row.split()[1] == "-"
    assert row.count(" AU") == 3
    assert "again with 30 of these planets" in text
    assert "20 should\nbe found and 10 missed: 28 had this result." in text
    assert max(len(line) for line in text.splitlines()) <= 100


def test_limits_where_hardly_anything_is_found():
    text = limits(never=300).text()

    assert "not even half of all planets would have been found, however bright" in text
    assert "not even nine of ten of all planets" in text
    assert "none" in text


def test_a_large_planet_is_found_up_to_the_end_of_the_search():
    needed = limits().needed * 1e-6

    text = Limits(DISTANCE, PLACES, needed, (30, 500), *[np.ones(3, bool)] * 2).text()

    assert ">500 AU" in text


def test_the_table_for_other_programs(tmp_path):
    file = tmp_path / "limits.csv"

    limits().save(file)

    with file.open() as lines:
        rows = list(csv.DictReader(lines))
    assert len(rows) == (len(COLOURS) - 1) * 2 * 80
    assert {(row["kind"], row["planet"]) for row in rows} >= {("neptune", "darkest")}
    for row in rows:
        assert float(row["radius_earth"]) == pytest.approx(
            float(row["distance_au"]) ** 2 * 1e-4, rel=0.03, abs=0.002
        )
