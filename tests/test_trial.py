from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import pytest
from artificial_sky import FIELD, SEARCHED, Sky

from faintpath import trial as module
from faintpath.exposure import Exposure
from faintpath.fixedsky import FixedSky
from faintpath.limits import COLOURS, HALF, MOST, Limits, light_of_a_unit
from faintpath.motion import Orbits, Viewpoints
from faintpath.orbit_search import OrbitSearch
from faintpath.planting import Places, plant, random_orbits
from faintpath.square import SquareField
from faintpath.stack import STEP
from faintpath.trial import Trial

pytestmark = pytest.mark.usefixtures("artificial")

SKY = Sky.random(50, brightest=10)
LEVEL = 6.5
DISTANCES = 80, 500


@dataclass(frozen=True)
class Visit:
    """The searched visit of the artificial sky."""

    fixed: FixedSky
    images: list[Exposure]

    def weights(self) -> np.ndarray:
        """Return how much each image counts."""
        return self.fixed.for_search(self.images)[1].sum(axis=(1, 2))

    def measure(self, count: int = 30, parts: int = 1, processes: int = 1) -> tuple[Trial, Limits]:
        """Return the planets and their limits. The images may be added in several parts."""
        trial = Trial(FIELD, Viewpoints.of(self.images), self.weights(), DISTANCES, count, parts)
        order, maps = [], []
        for k in range(parts):
            own = self.images[k::parts]
            maps.append(self.fixed.for_search(own))
            trial.add(self.fixed, own, *maps[-1])
            order += own
        light, weight = (np.concatenate(one) for one in zip(*maps, strict=True))
        search = OrbitSearch(FIELD, STEP, *DISTANCES, processes)
        rest = Viewpoints.of(order), np.ones(len(order), int)
        noise = search(light, weight, *rest).noise
        return trial, trial.measure(search, light, weight, *rest, noise, LEVEL)

    def finds(self, trial: Trial, planet: int, colour: int, units: float) -> bool:
        """Return whether the complete search finds a planet that is alone in the images."""
        views, detectors = Viewpoints.of(self.images), np.ones(len(self.images), int)
        ra, dec = trial.orbits.seen_from(views)
        places = [Places.of(e, ra[:, k], dec[:, k]) for k, e in enumerate(self.images)]
        light = np.zeros(ra.T.shape)
        light[:, planet] = units * light_of_a_unit(places, trial.distance)[colour, :, planet]
        maps = self.fixed.for_search(plant(self.images, places, list(light)))
        found = OrbitSearch(FIELD, STEP, *DISTANCES)(*maps, views, detectors)
        place = found.visit.of(trial.orbits)[planet, :2]
        near = np.hypot(*(found.bodies[:, :2] - place).T) < module.SAME
        return bool(np.any(found.signal[near] > LEVEL))


@pytest.fixture(scope="module")
def visit(request: pytest.FixtureRequest) -> Visit:
    """Return the images and what is known about the fixed sky."""
    request.getfixturevalue("artificial")
    pieces = SKY.images()
    images = [piece.exposure for piece in pieces if piece.exposure.name in SEARCHED]
    return Visit(FixedSky.fit(FIELD, pieces, SEARCHED, SKY.stars()), images)


@pytest.fixture(scope="module")
def usual(visit: Visit) -> tuple[Trial, Limits]:
    """Return the limits of this visit."""
    return visit.measure()


def test_the_complete_search_agrees(usual: tuple[Trial, Limits]):
    trial, limits = usual

    assert len(limits.found) >= 4
    # A check with invisible planets only would always agree.
    assert 0 < np.count_nonzero(limits.predicted) < len(limits.found)
    assert np.mean(limits.predicted == limits.found) >= 0.8
    assert limits.needed.shape == (len(COLOURS), len(trial.distance))
    assert limits.magnitude(HALF)[0] > limits.magnitude(MOST)[0] > 0


@pytest.mark.parametrize("colour", [0, COLOURS.index("methane-ice, brightest")])
def test_each_planet_needs_just_this_light(visit: Visit, usual: tuple[Trial, Limits], colour: int):
    trial, limits = usual
    needed = limits.needed[colour, :8].tolist()

    more = [visit.finds(trial, k, colour, 1.15 * light) for k, light in enumerate(needed)]
    less = [visit.finds(trial, k, colour, 0.87 * light) for k, light in enumerate(needed)]

    assert np.isfinite(needed).all()
    assert sum(more) >= 7
    assert sum(less) <= 1


def test_a_failed_check_is_told(
    visit: Visit, usual: tuple[Trial, Limits], monkeypatch: pytest.MonkeyPatch
):
    def nothing(_: np.ndarray, candidates: np.ndarray, planets: np.ndarray) -> np.ndarray:
        return np.zeros((len(candidates), len(planets)), bool)

    monkeypatch.setattr(module, "shows", nothing)

    _, limits = visit.measure()

    np.testing.assert_array_equal(limits.predicted, usual[1].predicted)
    assert not limits.found.any()


def test_the_first_guess_does_not_matter(
    visit: Visit, usual: tuple[Trial, Limits], monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(module, "USUAL_LEVEL", 10.0)

    _, other = visit.measure()

    change = 2.5 * np.log10(other.needed[0] / usual[1].needed[0])
    assert np.nanmedian(np.abs(change)) < 0.05


def test_images_may_come_in_parts(visit: Visit, usual: tuple[Trial, Limits]):
    trial, parts = visit.measure(parts=2)

    same = min(len(trial.distance), len(usual[0].distance))
    change = 2.5 * np.log10(parts.needed[0, :same] / usual[1].needed[0, :same])
    assert np.nanmedian(np.abs(change)) < 0.05


def test_several_processes_give_the_same_limits(visit: Visit, usual: tuple[Trial, Limits]):
    _, limits = visit.measure(processes=2)

    # The last digits can depend on where the numbers are in the memory.
    np.testing.assert_allclose(limits.needed, usual[1].needed, rtol=1e-9)
    np.testing.assert_array_equal(limits.found, usual[1].found)


def test_planets_beyond_the_border_do_not_count(visit: Visit, monkeypatch: pytest.MonkeyPatch):
    def wider(field: SquareField, *others: Any) -> Orbits:
        return random_orbits(replace(field, size=field.size + 60), *others)

    monkeypatch.setattr(module, "random_orbits", wider)

    _, limits = visit.measure()

    beyond = np.abs(limits.places).max(axis=1) > FIELD.size / 2 - module.EDGE
    assert 3 < np.count_nonzero(beyond) < len(beyond) - 3
    assert np.isnan(limits.needed[:, beyond]).all()
    assert np.isfinite(limits.needed[0, ~beyond]).mean() > 0.9
    assert limits.count <= np.count_nonzero(~beyond)


def test_limits_need_planted_planets(visit: Visit):
    views = Viewpoints.of(visit.images)
    maps = visit.fixed.for_search(visit.images)

    with pytest.raises(ValueError, match="not planted"):
        Trial(FIELD, views, visit.weights(), DISTANCES).measure(
            OrbitSearch(FIELD, STEP), *maps, views, np.ones(8, int), 1, LEVEL
        )


def test_the_light_with_which_a_planet_is_just_found():
    true = np.array([3.0, 0.02, 40, np.inf])

    found = module._just_found(lambda light: light >= true, np.array([2.0, 2, np.nan, 5]), 0.16)

    change = 2.5 * np.log10(found[:3] / true[:3])
    assert np.all((change >= 0) & (change < module.EXACT))
    assert found[3] == np.inf


def test_every_place_belongs_to_the_nearest_planet():
    paths = np.array([[[0.0, -9], [0, 9]], [[0, 9], [30, 9]]])

    owner = module._nearest(paths, 21)

    assert owner.shape == (2, 21, 21)
    assert owner[0, 10].tolist() == [0] * 11 + [1] * 10
    assert owner[1, 20, 10] == 1
    assert owner[1, 0, 10] == 0


def test_a_candidate_is_the_planet_that_gives_most_of_its_light():
    images = np.zeros((4, 21, 21))
    images[:, 10, 10] = 5, 3, 1, 1  # a planet that stands still in the middle
    images[2:, 10, 20] = 3  # something else
    planets = np.array([np.zeros((4, 2)), np.full((4, 2), 24.0)])
    right = np.zeros((4, 2))
    turned = np.array([[0.0, 0], [0, 0], [0, 30], [0, 30]])
    beside = np.array([[0.0, 60], [0, 0], [0, 30], [0, 30]])  # begins outside of the maps

    touched = np.array([[0.0, 0], [0, 30], [0, 30], [0, 30]])

    shows = module.shows(images, np.array([right, turned, beside, touched]), planets)

    assert shows.tolist() == [[True, False], [True, False], [False, False], [False, False]]
    dark = module.shows(-images, np.array([right, right + 24]), planets)
    assert not dark[0].any(), "less than nothing is no light"
    assert not dark[1, 0]
