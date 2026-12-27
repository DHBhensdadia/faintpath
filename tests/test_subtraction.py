import numpy as np
import pytest
from artificial_sky import FIELD, PIXEL, SEARCHED, Sky, moving
from conftest import DEC, RA, VISIT

from faintpath.bench.planets import draw, earth
from faintpath.bench.run import separation
from faintpath.bench.sharing import load, shared
from faintpath.cli import ENGINES
from faintpath.exposure import Exposure
from faintpath.field import Piece
from faintpath.subtraction import Subtraction

pytestmark = pytest.mark.usefixtures("artificial")

SKY = Sky.random(50, brightest=10)
WORLD = draw("near-circular", 1, seed=4, ra=RA, dec=DEC, size=100, mjd=VISIT, together=1)


def path(mjd: float) -> tuple[float, float]:
    """Return where the world is at a time."""
    ra, dec = WORLD.seen_from(earth(mjd), mjd)
    return float(ra[0]), float(dec[0])


@pytest.fixture(autouse=True)
def no_downloads(monkeypatch: pytest.MonkeyPatch) -> None:
    """Know the glow and the stars without a server."""
    glow = {piece.exposure.name: piece.glow for piece in SKY.images()}
    monkeypatch.setattr("faintpath.subtraction.sky_glow", lambda e: glow[e.name])
    monkeypatch.setattr("faintpath.subtraction.field_stars", lambda *_: (SKY.stars(), None))
    monkeypatch.setattr("faintpath.subtraction.bright_stars", lambda _: (SKY.stars(), ""))


def split(pieces: list[Piece]) -> tuple[list[Exposure], list[Exposure]]:
    """Return the images of the searched visit and the others."""
    exposures = [piece.exposure for piece in pieces]
    searched = [e for e in exposures if e.name in SEARCHED]
    return searched, [e for e in exposures if e.name not in SEARCHED]


def test_a_moving_world_is_found_where_it_is():
    searched, others = split(moving(SKY.images(), path, 0.15))

    first = Subtraction().prepare(FIELD, searched, others)(searched)[0]

    assert first.signal > 7
    assert separation(first, *path(first.mjd)) < 3
    assert first.light
    assert first.distances
    assert first.motion
    # The model explains a part of a slow world as fixed light.
    assert 0.7 < first.light / (0.15 * PIXEL**2 * 23.504) < 1.05
    (near, far), distance = first.distances, np.linalg.norm(WORLD.position[0] - earth(first.mjd))
    assert near < first.distance < far
    assert 0.6 * near < distance < 1.7 * far
    ra, dec = np.radians([first.ra, first.dec])
    to_east = np.array([-np.sin(ra), np.cos(ra), 0])
    to_north = np.array([-np.sin(dec) * np.cos(ra), -np.sin(dec) * np.sin(ra), np.cos(dec)])
    true = np.array([WORLD.velocity[0] @ to_east, WORLD.velocity[0] @ to_north]) / distance * 206265
    assert np.hypot(*(np.array(first.motion) - true)) < 0.4 * np.hypot(*true)


def test_a_world_is_also_found_if_it_is_planted_later():
    empty, others = split(SKY.images())
    search = Subtraction().prepare(FIELD, empty, others)
    searched, _ = split(moving(SKY.images(), path, 0.15))

    before = search(empty)
    first = search(searched)[0]
    with shared(search) as folder:
        again = load(folder)(searched)

    assert separation(first, *path(first.mjd)) < 6
    assert first.signal > max((c.signal for c in before), default=0) + 2
    assert again[0] == first


def test_images_with_too_few_usable_pixels_are_left_out(monkeypatch: pytest.MonkeyPatch):
    searched, others = split(moving(SKY.images(), path, 0.15))
    bad = {searched[2].name, others[3].name}
    glow = {piece.exposure.name: piece.glow for piece in SKY.images()}

    def known(exposure: Exposure) -> np.ndarray:
        if exposure.name in bad:
            raise ValueError(f"too few pixels of {exposure.name} are usable")
        return glow[exposure.name]

    monkeypatch.setattr("faintpath.subtraction.sky_glow", known)

    search = Subtraction().prepare(FIELD, searched, others)
    _, weight = search.sky.for_search(searched)
    first = search(searched)[0]

    assert [k for k, one in enumerate(weight) if not one.any()] == [2]
    assert separation(first, *path(first.mjd)) < 6
    assert first.signal > 7


def test_the_engine_can_be_tested_in_the_bench():
    assert ENGINES["fixed-sky"]() == Subtraction()
    assert Subtraction().name == "fixed-sky"
