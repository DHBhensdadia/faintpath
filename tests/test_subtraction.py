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
    # The model explains a part of a slow world as fixed light.
    assert 0.7 < first.light / (0.15 * PIXEL**2 * 23.504) < 1.05
    (near, far), distance = first.distances, np.linalg.norm(WORLD.position[0] - earth(first.mjd))
    assert near < first.distance < far
    assert 0.6 * near < distance < 1.7 * far
    east, north = first.motion
    circular = 3548 / distance**1.5  # arcseconds per day of a circular orbit around the Sun
    assert np.hypot(east, north) < 1.6 * circular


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


def test_the_engine_can_be_tested_in_the_bench():
    assert ENGINES["fixed-sky"]() == Subtraction()
    assert Subtraction().name == "fixed-sky"
