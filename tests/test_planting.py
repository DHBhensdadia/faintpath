import numpy as np
import pytest
from conftest import VISIT, photo
from test_tracks import views

from faintpath.light import TO_MICROJANSKY
from faintpath.motion import GRAVITY
from faintpath.planting import APART, Places, in_copies, plant, random_orbits
from faintpath.square import SquareField
from faintpath.tracks import Visit

FIELD = SquareField(40, 5, 400)
VIEWS = views()
EQUAL = np.ones(len(VIEWS.mjd))


def test_orbits_are_bound_and_in_the_field():
    orbits = random_orbits(FIELD, VIEWS, EQUAL, 3000, (30, 500), np.random.default_rng(0))

    away = orbits.place - VIEWS.place.mean(axis=0)
    distance = np.linalg.norm(away, axis=1)
    escape = np.sqrt(2 * GRAVITY / np.linalg.norm(orbits.place, axis=1))
    speed = np.linalg.norm(orbits.speed, axis=1) / escape
    ra, dec = np.degrees([np.arctan2(away[:, 1], away[:, 0]), np.arcsin(away[:, 2] / distance)])
    north, west = FIELD.offsets(ra, dec)
    assert 30 <= distance.min() < 31
    assert 480 < distance.max() <= 500
    # As many planets between 30 and 122 AU as between 122 and 500 AU.
    assert np.mean(distance < np.sqrt(30 * 500)) == pytest.approx(0.5, abs=0.03)
    assert speed.max() < 1
    assert np.mean(speed < 0.5) == pytest.approx(1 / 8, abs=0.02)
    for one in (north, west):
        assert np.abs(one).max() <= 200.01
        assert np.mean(one > 0) == pytest.approx(0.5, abs=0.03)


def test_five_numbers_describe_an_orbit_for_one_visit():
    orbits = random_orbits(FIELD, VIEWS, EQUAL, 200, (80, 500), np.random.default_rng(1))
    visit = Visit(FIELD, VIEWS, EQUAL)

    paths = visit.paths(visit.of(orbits))

    true = np.stack(FIELD.offsets(*orbits.seen_from(VIEWS)), axis=-1)
    assert np.hypot(*np.moveaxis(paths - true, -1, 0)).max() < 0.5


def test_planets_are_in_the_field_when_the_search_looks():
    late = np.linspace(0, 1, len(VIEWS.mjd)) ** 4
    orbits = random_orbits(FIELD, VIEWS, late, 500, (30, 500), np.random.default_rng(3))

    def beyond(weights: np.ndarray) -> np.ndarray:
        places = Visit(FIELD, VIEWS, weights).of(orbits)[:, :2]
        return np.abs(places).max(axis=1) - FIELD.size / 2

    # The light needs up to three days, and a body moves a little in this time.
    assert beyond(late).max() < 5
    assert np.mean(beyond(EQUAL) > 5) > 0.2


def test_planets_in_one_copy_never_meet():
    orbits = random_orbits(FIELD, VIEWS, EQUAL, 60, (30, 500), np.random.default_rng(2))
    north, west = FIELD.offsets(*orbits.seen_from(VIEWS))

    copies = in_copies(north, west, 60)

    assert sorted(np.concatenate(copies)) == list(range(60))
    assert len(copies) < 30
    for copy in copies:
        away = np.hypot(north[copy, None] - north[copy], west[copy, None] - west[copy]).min(axis=2)
        assert away[~np.eye(len(copy), dtype=bool)].min(initial=np.inf) > APART


def test_only_so_many_copies_are_made():
    orbits = random_orbits(FIELD, VIEWS, EQUAL, 60, (30, 500), np.random.default_rng(2))
    paths = FIELD.offsets(*orbits.seen_from(VIEWS))

    copies = in_copies(*paths, 3)

    numbers = sorted(np.concatenate(copies))
    assert len(copies) == 3
    assert numbers == list(range(len(numbers)))
    assert 3 <= len(numbers) < 60


@pytest.mark.usefixtures("artificial")
def test_a_planted_point_has_its_light_at_its_place():
    exposure = photo(VISIT, 1)
    ra, dec = exposure.position(np.array([[70.3, 90.8], [20.0, 30.4], [75.0, 900.0]]))
    places = Places.of(exposure, ra, dec)

    (shown,) = plant([exposure], [places], [np.array([500.0, 0.0, 1e9])])

    assert places.shown.tolist() == [True, True, False]
    assert np.isnan(places.wavelength[2])
    more = (shown.image - exposure.image) * exposure.pixel_areas() * TO_MICROJANSKY
    rows, columns = np.indices(more.shape)
    assert more.sum() == pytest.approx(500, rel=0.05)
    # The middle of an artificial star is 0.3 rows after its place and 0.1 columns before it.
    assert (more * rows).sum() / more.sum() == pytest.approx(70.6, abs=0.02)
    assert (more * columns).sum() / more.sum() == pytest.approx(90.7, abs=0.02)
    assert np.abs(more[60:, :80]).max() < 1e-3


@pytest.mark.usefixtures("artificial")
def test_an_image_without_any_planet_stays_the_same():
    exposure = photo(VISIT, 1)
    places = Places.of(exposure, np.array([50.0]), np.array([5.0]))

    assert plant([exposure], [places], [np.array([500.0])])[0] is exposure
