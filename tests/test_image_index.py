from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from real_sky_maps import HEADERS, SKY_MAPS, beginning, name_of, sky_map

from faintpath import index_update
from faintpath.archive import ArchiveError
from faintpath.image_index import NAME, ImageList, code
from faintpath.index_update import listed, outline
from faintpath.square import SquareField


@pytest.fixture(scope="module")
def images() -> ImageList:
    """Return a list of 18 real images."""
    there, outlines = {}, {}
    with pytest.MonkeyPatch.context() as patch:
        for name in HEADERS:
            patch.setattr(index_update.RemoteFile, "read", lambda *_, name=name: beginning(name))
            p = NAME.fullmatch(name)
            assert p
            key = p["period"], int(p["number"]), int(p["pointing"])
            there.setdefault(key, {})[int(p["detector"])] = p["folder"], code(name)
            outlines.setdefault(key, {})[int(p["detector"])] = outline(name)
    return listed("2026-12-20T00:00:00", there, outlines)


def around(exposure: str, count: int, seed: int) -> list[tuple[float, float]]:
    """Return random places that are up to eight degrees away from an exposure."""
    rng = np.random.default_rng(seed)
    ra, dec = sky_map(exposure, 2).wcs.crval
    field = SquareField(ra, dec, 0)
    north, west = rng.uniform(-8, 8, (2, count)) * 3600
    return list(zip(*(p.tolist() for p in field.places(north, west)), strict=True))


@pytest.mark.parametrize("exposure", SKY_MAPS)
def test_places_are_found_in_the_same_images_as_with_nasas_sky_maps(
    images: ImageList, exposure: str
):
    inside = 0
    for ra, dec in around(exposure, 150, seed=2):
        found = images.find(SquareField(ra, dec, 0))
        shown = {e.name: place for e, place in zip(images.entries(found), found.place, strict=True)}
        for detector in range(1, 7):
            name = name_of(exposure, detector)
            column, row = sky_map(exposure, detector).all_world2pix(ra, dec, 0, quiet=True)
            to_the_edge = min(row + 0.5, 2039.5 - row, column + 0.5, 2039.5 - column)
            if abs(to_the_edge) > 1.5:  # closer, both answers can be right
                assert (name in shown) == (to_the_edge > 0)
            if name in shown:
                np.testing.assert_allclose(shown[name], (row, column), atol=2.5)
                inside += 1
    assert inside > 30


def test_a_wrong_sky_map_does_not_move_the_place(images: ImageList):
    """NASA's map of one of these images is up to ten pixels off, and stars agree with ours."""
    wrong, good = (sky_map("2026W16_1A_0108_4", detector) for detector in (6, 3))
    ra, dec = good.all_pix2world(2030, 2030, 0)

    found = images.find(SquareField(float(ra), float(dec), 0), detectors=[3, 6])

    assert found.detector.tolist() == [3, 6], "both see the same part of the sky"
    np.testing.assert_allclose(found.place[0], [2030, 2030], atol=0.5)
    assert np.hypot(*(found.place[1] - wrong.all_world2pix(ra, dec, 0)[::-1])) > 3


def test_every_image_that_shows_a_part_of_a_field_is_found(images: ImageList):
    exposure = SKY_MAPS[0]
    kinds = set()
    for (ra, dec), size in zip(around(exposure, 120, seed=3), [600, 3600] * 60, strict=True):
        field = SquareField(ra, dec, size)
        shown = {e.name for e in images.entries(images.find(field))}
        for detector in range(1, 7):
            columns, rows = sky_map(exposure, detector).all_world2pix(
                *field.grid(31), 0, quiet=True
            )
            deep = np.minimum(np.minimum(rows, 2039 - rows), np.minimum(columns, 2039 - columns))
            step = size / 30 / 6.15
            if deep.max() > 1:
                assert name_of(exposure, detector) in shown
                kinds.add("a part" if deep.min() < 0 else "all of it")
            elif deep.max() < -step:
                assert name_of(exposure, detector) not in shown
                kinds.add("nothing")
    assert kinds == {"a part", "all of it", "nothing"}


def test_images_can_be_chosen_by_time_and_detector(images: ImageList):
    ra, dec = sky_map(SKY_MAPS[0], 3).wcs.crval
    field = SquareField(ra, dec, 60)
    (exposure,) = images.find(field, detectors=[3]).exposure
    begin = images.exposures["mjd"][exposure]

    assert images.find(field).detector.tolist() == [3, 6], "they see the same part of the sky"
    assert not len(images.find(field, detectors=[1, 2]).exposure)
    assert len(images.find(field, first=begin - 1, last=begin + 1).exposure)
    assert len(images.find(field, first=begin + 0.001).exposure), "it was still running"
    assert not len(images.find(field, first=begin + 0.002).exposure)
    assert not len(images.find(field, last=begin - 0.001).exposure)


def test_a_missing_image_is_not_found(images: ImageList):
    ra, dec = sky_map(SKY_MAPS[0], 3).wcs.crval
    exposures = images.exposures.copy()
    exposures["folder"][:, 2] = -1
    rest = replace(images, exposures=exposures)

    assert rest.images == 15
    assert rest.detectors(0) == [1, 2, 4, 5, 6]
    assert rest.find(SquareField(ra, dec, 0)).detector.tolist() == [6]
    assert not rest.entries(rest.find(SquareField(ra + 90, dec, 0))), "nothing at all is near"


def test_images_are_in_the_order_in_which_they_were_taken(images: ImageList):
    exposures = np.repeat(images.exposures[:1], 3)
    exposures["mjd"] = 60002, 60001, 60003
    three = ImageList(images.date, images.folders, exposures, images.strange[:0])
    ra, dec = sky_map(SKY_MAPS[0], 1).wcs.crval

    assert three.find(SquareField(ra, dec, 0), detectors=[1]).exposure.tolist() == [1, 0, 2]


def test_a_stored_list_is_the_same(images: ImageList, tmp_path: Path):
    path = tmp_path / "folder" / "images.fits.gz"
    images.save(path)
    again = ImageList.read(path)

    assert (again.date, again.folders, again.images) == (images.date, images.folders, 18)
    assert sorted(again.name(e, d) for e in range(3) for d in again.detectors(e)) == sorted(HEADERS)
    for name in ("period", "number", "pointing", "mjd", "folder", "code"):
        np.testing.assert_array_equal(again.exposures[name], images.exposures[name])
    for name in ("ra", "dec", "roll"):
        np.testing.assert_allclose(again.exposures[name], images.exposures[name], atol=2e-7)
    np.testing.assert_array_equal(again.strange, images.strange)
    assert len(again.strange) == 2
    assert list(path.parent.iterdir()) == [path]


@pytest.mark.parametrize("damage", ["cut", "other file", "empty", "missing"])
def test_a_damaged_list_is_an_error(images: ImageList, tmp_path: Path, damage: str):
    path = tmp_path / "images.fits.gz"
    images.save(path)
    data = path.read_bytes()
    path.write_bytes({"cut": data[:-500], "other file": b"<html>"}.get(damage, b""))
    if damage == "missing":
        path.unlink()

    with pytest.raises(ArchiveError, match="cannot be read"):
        ImageList.read(path)


def test_changed_images_are_recognised(images: ImageList):
    first, second, third, fourth, fifth = sorted(HEADERS)[:5]
    exposures = images.exposures.copy()
    p = NAME.fullmatch(fifth)
    assert p
    line = images.names().index((p["period"], int(p["number"]), int(p["pointing"])))
    exposures["folder"][line, int(p["detector"]) - 1] = -1
    now = replace(images, exposures=exposures)
    older = third.replace(third.split("/")[3], "l2b-v20-2025-251")
    unknown = fourth.replace("_0496_", "_0497_").replace("_0140_", "_0141_").replace("0108", "0109")

    found = now.differences(
        [
            (first, f'"{first}"'),  # the servers put quotation marks around it
            (second, "another version"),
            (older, "whatever"),
            (unknown, "whatever"),
            (fifth, fifth),
            (third, ""),  # NASA's own server does not name a version
        ]
    )

    assert found.exchanged == [second]
    assert found.replaced == [older]
    assert found.withdrawn == [unknown, fifth]
    assert not images.differences((name, name) for name in HEADERS)
    assert not images.differences((name, code(name)) for name in HEADERS)
    assert images.differences([(first, code(first)), (second, 0)]).exchanged == [second]
    assert not images.differences([(first, None)])
    with pytest.raises(ValueError, match="unknown kind"):
        images.differences([("picture.png", "")])


def test_a_moving_target_is_found_where_it_is_at_each_moment(images: ImageList):
    """The answer is the same as for a fixed place that is asked for at every single moment."""
    exposures = np.repeat(images.exposures[:1], 60)
    exposures["mjd"] = 61000 + np.linspace(0, 30, 60)
    exposures["ra"] = 30 + np.linspace(0, 9, 60)  # the telescope follows, but not exactly
    exposures["number"] = np.arange(60)
    exposures["dec"] = 1.0 + np.arange(60) % 5 - 2
    exposures["roll"], exposures["folder"] = np.arange(60) % 3 * 60, 0
    many = replace(images, exposures=exposures)

    def places(mjd: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        days = mjd - 61000
        return 28 + 0.4 * days + 0.5 * np.sin(days / 5), 0.2 * days - 1

    seen = many.follow(places)

    expected = []
    for k, start in enumerate(exposures["mjd"].tolist()):
        ra, dec = places(np.array(start + 115.12 / 2 / 86400))
        one = replace(many, exposures=exposures[k : k + 1])
        found = one.find(SquareField(float(ra), float(dec), 0))
        expected += [
            (k, d, *p) for d, p in zip(found.detector.tolist(), found.place.tolist(), strict=True)
        ]
    ours = np.column_stack([seen.exposure, seen.detector, seen.place])
    assert 10 < len(expected) < 300
    assert len({d for _, d, *_ in expected}) > 2
    np.testing.assert_allclose(ours, expected, atol=1e-6)

    late = many.follow(places, detectors=[2, 3], first=61010, last=61020)
    chosen = [e for e in expected if e[1] in {2, 3} and 61010 <= exposures["mjd"][e[0]] <= 61020]
    assert late.exposure.tolist() == [e[0] for e in chosen]
    assert not len(replace(images, exposures=exposures[:0]).follow(places).exposure)
