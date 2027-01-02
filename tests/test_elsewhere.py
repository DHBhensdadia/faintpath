"""Other visits that can show a candidate, and the fields in which it is looked for."""

from dataclasses import replace

import numpy as np
import pytest
from artificial_sky import FIELD, SEARCHED, TIMES, moving, name_of, offer
from test_possible import GROUND, POSSIBLE
from test_subtraction import SKY, path

from faintpath.archive import ArchiveError
from faintpath.elsewhere import (
    AROUND,
    ENOUGH,
    LARGEST,
    SMALLEST,
    Remains,
    maps,
    order,
    other_visits,
)
from faintpath.image_index import EXPOSURE, STRANGE, ImageList
from faintpath.motion import Viewpoints, civil_time, dynamical_time, earth
from faintpath.orbit_search import MOST, limit, together
from faintpath.possible import Possible
from faintpath.stack import STEP
from faintpath.study import NoStudyError, Order, StarLists, Used
from faintpath.visits import days

MIDDLE = float(civil_time(GROUND.visit.mjd))
MONTHS = 0, 182, 366
"""Days after the search at which SPHEREx comes back."""


def best_place(mjd: float) -> tuple[float, float]:
    """Return where the best orbit is at a time."""
    k = [POSSIBLE.best]
    moment = np.atleast_1d(dynamical_time(mjd))
    orbit = POSSIBLE.visit.real(POSSIBLE.bodies[k], POSSIBLE.leaving[k])
    ra, dec = orbit.seen_from(Viewpoints(moment, earth(moment)))
    return float(ra[0, 0]), float(dec[0, 0])


@pytest.fixture(scope="module")
def listed() -> ImageList:
    """Return a list in which the camera points around the best orbit, in three visits."""
    lines = []
    for month, after in enumerate(MONTHS):
        for k in range(12):
            mjd = MIDDLE + after - 3 + k / 2
            ra, dec = best_place(mjd)
            for east in np.arange(-5, 6, 1.5):
                line = np.zeros(1, EXPOSURE)[0]
                line["period"], line["number"] = f"2026W{month + 1:02d}_1A", k
                line["pointing"], line["mjd"] = len(lines) % 100, mjd
                line["ra"], line["dec"] = ra + east / np.cos(np.radians(dec)), dec
                line["folder"] = month
                lines.append(line)
    table = np.array(lines, EXPOSURE)
    folders = tuple(f"qr/level2/2026W{k + 1:02d}_1A/l2b-v20-2026-001" for k in range(3))
    return ImageList("2026-12-27T06:00:00", folders, table, np.zeros(0, STRANGE))


def test_the_next_visits_are_found(listed: ImageList):
    found = other_visits(POSSIBLE, listed, (1, 2, 3), set())

    assert sorted(round(visit.after) for visit in found) == pytest.approx(list(MONTHS), abs=2)
    assert [visit.long for visit in found] == sorted(visit.long for visit in found)
    for visit in found:
        places = POSSIBLE.places(visit.parts[0].field, _views(MIDDLE + visit.after))[:, 0]
        inside = np.zeros(len(places), bool)
        for part in visit.parts:
            assert SMALLEST <= part.field.size <= LARGEST
            own = np.stack(
                part.field.offsets(*visit.parts[0].field.places(places[:, 0], places[:, 1]))
            )
            inside |= np.abs(own).max(axis=0) < part.field.size / 2 - AROUND + 5
        share = POSSIBLE.share / POSSIBLE.share.sum()
        assert share[inside].sum() > ENOUGH - 0.03
        assert sum(part.share for part in visit.parts) > ENOUGH
        assert [part.share for part in visit.parts] == sorted(
            (part.share for part in visit.parts), reverse=True
        )


def _views(mjd: float) -> Viewpoints:
    moment = np.atleast_1d(dynamical_time(mjd))
    return Viewpoints(moment, earth(moment))


def test_the_visit_of_the_candidate_is_left_out(listed: ImageList):
    own = listed.entries(listed.follow(_path, detectors=(1,), last=MIDDLE + 20))
    found = other_visits(POSSIBLE, listed, (1, 2, 3), {own[0].name})
    assert sorted(round(visit.after) for visit in found) == pytest.approx(list(MONTHS[1:]), abs=2)


def _path(mjd: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ra, dec = np.transpose([best_place(one) for one in np.atleast_1d(mjd)])
    return ra, dec


def test_near_bodies_are_spread_over_a_longer_strip(listed: ImageList):
    distance = 1 / POSSIBLE.bodies[:, 4]

    def only(own: np.ndarray) -> Possible:
        some = {name: getattr(POSSIBLE, name)[own] for name in ("bodies", "leaving", "signal")}
        return replace(POSSIBLE, **some)

    def longest(possible: Possible) -> float:
        return max(visit.long for visit in other_visits(possible, listed, (1, 2, 3), set()))

    assert longest(only(distance < 90)) > longest(only(distance > 120))


def test_the_images_of_a_field_come_from_its_visit(
    listed: ImageList, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(StarLists, "around", lambda *_: "stars")
    visit = next(
        one for one in other_visits(POSSIBLE, listed, (1, 2, 3), set()) if 150 < one.after < 200
    )

    wanted = order(visit.parts[0], visit, MIDDLE, listed, (1, 2, 3))

    assert wanted is not None
    assert wanted.field == visit.parts[0].field
    searched = {image.name.split("/")[2] for image in wanted.images if image.part}
    assert searched == {"2026W02_1A"}
    assert {image.name.split("/")[2] for image in wanted.images} > searched


def test_a_field_without_images_of_other_times_cannot_be_studied(listed: ImageList):
    only = replace(listed, exposures=listed.exposures[listed.exposures["mjd"] > MIDDLE + 300])
    (visit,) = other_visits(POSSIBLE, only, (1, 2, 3), set())
    assert order(visit.parts[0], visit, MIDDLE, only, (1, 2, 3)) is None


@pytest.mark.usefixtures("artificial")
def test_what_does_not_move_is_removed(monkeypatch: pytest.MonkeyPatch):
    """Only the body is left of 50 stars, and it is where it has to be."""
    offer(monkeypatch, SKY, moving(SKY.images(), path, 0.15))
    images = tuple(Used(name_of(mjd), int(name_of(mjd) in SEARCHED), None) for mjd in TIMES)
    wanted = Order(field=FIELD, when="", images=images, stars=StarLists(SKY.stars(), SKY.stars()))

    left = maps(wanted)
    area, detectors = left.area("own", FIELD)

    assert len(left.exposures) == len(SEARCHED)
    assert detectors.tolist() == [1] * len(area.light)
    here = np.array([FIELD.offsets(*map(np.array, path(e.mjd))) for e in left.exposures])
    _, light, weight, _ = area.ground().along(here.reshape(1, -1, 2))
    assert light.sum() / np.sqrt(weight.sum()) > 7
    signal = (area.light / np.sqrt(np.maximum(area.weight, 1e-9)))[area.weight > 0]
    assert 0.6 < signal.std() < 1.5
    assert np.mean(np.abs(signal) > MOST) < 0.02
    assert area.step == STEP

    other = [replace(image, detector=2 + k % 2) for k, image in enumerate(left.exposures)]
    pairs = Remains(
        [*other[::-1], *left.exposures, *other],
        np.concatenate([left.light[::-1], left.light, 30 * left.light]),
        np.concatenate([left.weight[::-1], left.weight, left.weight]),
    )
    area, detectors = pairs.area("own", FIELD)
    shown, whole, moments, kinds = together(
        limit(pairs.light, pairs.weight, MOST),
        pairs.weight,
        Viewpoints.of(pairs.exposures),
        pairs.detectors,
    )
    assert detectors.tolist() == kinds.tolist()
    np.testing.assert_allclose(area.views.mjd, moments.mjd)
    np.testing.assert_allclose(area.ground().light, shown, atol=1e-4 * np.abs(shown).max())
    np.testing.assert_allclose(area.ground().weight, whole, rtol=1e-5)


@pytest.mark.parametrize(("share", "told"), [(0.2, "of 48 images could"), (1, "no image could")])
def test_images_that_do_not_arrive_are_no_empty_visit(
    share: float, told: str, monkeypatch: pytest.MonkeyPatch
):
    """Otherwise a broken connection would look like a place where nothing is."""
    lost = {name_of(mjd): "no answer" for mjd in TIMES[: round(share * len(TIMES))]}
    offer(monkeypatch, SKY, SKY.images(), failed=lost)
    images = tuple(Used(name_of(mjd), int(name_of(mjd) in SEARCHED), None) for mjd in TIMES)
    wanted = Order(field=FIELD, when="", images=images, stars=StarLists(SKY.stars(), SKY.stars()))
    with pytest.raises((ArchiveError, NoStudyError)) as problem:
        maps(wanted)
    found = problem.value.__cause__ or problem.value
    assert isinstance(found, ArchiveError)
    assert told.replace("48", str(len(TIMES))) in str(found)


def test_a_visit_without_images_is_no_study():
    with pytest.raises(NoStudyError):
        maps(Order(field=FIELD, when="", images=(), stars=StarLists(SKY.stars(), SKY.stars())))


def test_days_are_written_out(listed: ImageList):
    visit = other_visits(POSSIBLE, listed, (1, 2, 3), set())[0]
    first, last = MIDDLE + visit.after - 3, MIDDLE + visit.after + 2.5
    assert visit.when == days(first, last)
