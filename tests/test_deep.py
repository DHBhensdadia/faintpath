from functools import cache

import numpy as np
import pytest
from artificial_sky import FIELD, SEARCHED, Sky
from test_painting import UNIT, at, few_stars

from faintpath import deep
from faintpath.deep import DeepImage, magnitude
from faintpath.fixedsky import FixedSky
from faintpath.painting import Painter

pytestmark = pytest.mark.usefixtures("artificial")


def painter(shown: Sky, known: Sky, count: int = 22) -> Painter:
    (part,) = FixedSky.fit(FIELD, shown.images()[:count], SEARCHED, known.stars()).parts
    return Painter(part)


@cache
def calm() -> DeepImage:
    return DeepImage.of(painter(few_stars(), few_stars()))


def test_more_images_show_fainter_things():
    fewer = DeepImage.of(painter(few_stars(), few_stars(), 14))

    noise = [float(np.nanmedian(image.noise)) for image in (fewer, calm())]

    assert noise[0] / noise[1] == pytest.approx(np.sqrt(22 / 14), rel=0.05)
    assert calm().depth >= deep.CERTAIN * noise[1]


def test_a_crowd_of_faint_stars_ends_the_gain():
    rng = np.random.default_rng(4)
    crowded = few_stars()
    for north, west in rng.uniform(-20, 20, (250, 2)).tolist():
        crowded = crowded.add(north, west, float(rng.exponential(0.06)))

    crowd = DeepImage.of(painter(crowded, few_stars()))

    assert crowd.crowd > 3 * calm().crowd
    assert crowd.useful < 22 < calm().useful
    assert crowd.depth > 2 * calm().depth


def test_an_unknown_faint_source_is_in_the_deep_image():
    shown = DeepImage.of(painter(few_stars().add(4, -5, 0.15), few_stars()))

    assert shown.light[at(4, -5)] == pytest.approx(0.15 * UNIT, rel=0.15)
    assert shown.light[at(4, -5)] > shown.depth


def test_a_field_with_stars_everywhere():
    crowded = few_stars()
    for north, west in np.random.default_rng(4).uniform(-22, 22, (500, 2)).tolist():
        crowded = crowded.add(north, west, 1.0)

    image = DeepImage.of(painter(crowded, crowded))

    assert np.isfinite(image.depth)
    assert image.depth > calm().depth


def test_images_that_show_nothing(monkeypatch: pytest.MonkeyPatch):
    empty = painter(few_stars(), few_stars())
    points = empty.points([0])
    nothing = type(points)(*(np.full_like(points.light, np.nan),) * 3)
    monkeypatch.setattr(empty, "points", lambda *_, **__: nothing)

    image = DeepImage.of(empty)

    assert np.isnan(image.crowd)
    assert np.isnan(image.depth)
    assert image.useful == np.inf


def test_magnitudes():
    assert magnitude(3631e6) == pytest.approx(0, abs=0.001)
    assert magnitude(1) == pytest.approx(23.9, abs=0.001)
    assert magnitude(0) == np.inf
