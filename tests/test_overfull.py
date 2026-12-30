from dataclasses import replace

import numpy as np
import pytest
from artificial_sky import GLOW, PIXEL, TIMES, Sky, place

from faintpath.apart import measure_apart
from faintpath.field import Piece
from faintpath.flags import Flag
from faintpath.overfull import HALF_FULL, MOST, SPILLS, SPOILED, in_time, without_spilled
from faintpath.stars import Stars

pytestmark = pytest.mark.usefixtures("artificial")

UNIT = PIXEL**2 * 23.504
HALF = HALF_FULL[1]
NOWHERE = Sky.empty().stars()


def shares(piece: Piece, north: float = 0, west: float = 0) -> np.ndarray:
    """Return the share of the light of a star that each pixel gets."""
    alone = replace(piece, exposure=replace(piece.exposure, image=piece.exposure.image * 0))
    sky = Sky.empty().add(north, west, 1.0)
    return sky._light(alone.exposure, np.zeros(7))


def camera(piece: Piece, north: float = 0, west: float = 0) -> Piece:
    """Return what the camera makes of an image with a bright star.

    A pixel that is half full stops. If the brightest one is completely full, all pixels with much
    less light become too bright, and nobody tells. A pixel that stops at once has no value.
    """
    exposure = piece.exposure
    image, flags = exposure.image.copy(), exposure.flags.copy()
    times = image / HALF
    if times.max() > SPILLS:
        rows, columns = np.indices(image.shape)
        middle = exposure.pixel(*(np.array([value]) for value in place(north, west)))[0]
        near = np.hypot(rows - middle[0], columns - middle[1]) < SPOILED - 1
        image[near & (times < 0.45 * times.max())] *= 2
    flags[times > 1] |= int(Flag.OVERFLOW)
    flags[times > 20] |= int(Flag.SUR_ERROR)
    image[times > 20] = np.nan
    return replace(piece, exposure=replace(exposure, image=image, flags=flags))


def star(times: float, noise: float = 0.2, count: int = 8) -> tuple[list[Piece], np.ndarray]:
    """Return images of a star that fills its brightest pixel so often by half, and its light."""
    pieces = []
    light = []
    for k, mjd in enumerate(TIMES[:count]):
        top = shares(Sky.empty().image(k, mjd)).max()
        light.append((times * HALF - GLOW) / top)
        pieces.append(camera(Sky.empty().add(0, 0, light[-1]).image(k, mjd, noise=noise)))
    return pieces, np.array(light)


def where(count: int, north: float = 0, west: float = 0) -> tuple[np.ndarray, np.ndarray]:
    ra, dec = place(north, west)
    return np.full(count, ra), np.full(count, dec)


def measured(pieces: list[Piece]) -> tuple[np.ndarray, np.ndarray]:
    """Return the light of the star in the middle, and the share of it on good pixels."""
    (found,) = measure_apart(pieces, *where(len(pieces)), NOWHERE)
    return found.light / UNIT, found.seen


def test_half_full_pixels_are_right_if_nothing_spills():
    pieces, light = star(1.6)
    assert not measured(pieces)[1].any()

    after, filling = in_time(pieces, *where(8))

    np.testing.assert_allclose(filling.times, 1.6, rtol=0.03)
    assert not filling.seen.any()
    assert not filling.least.any()
    seen, share = measured(after)
    np.testing.assert_allclose(seen, light, rtol=0.03)
    assert share.min() > 0.9
    for old, new in zip(pieces, after, strict=True):
        assert new.exposure.usable().all()
        np.testing.assert_array_equal(old.exposure.image, new.exposure.image)


@pytest.mark.parametrize("times", [3.0, 11.0])
def test_only_the_middle_is_right_if_a_star_spills(times: float):
    pieces, light = star(times)

    after, filling = in_time(pieces, *where(8))

    np.testing.assert_allclose(filling.times, times, rtol=0.03)
    np.testing.assert_allclose(measured(after)[0], light, rtol=0.04)
    for piece, share in zip(after, filling.seen, strict=True):
        every = shares(piece)
        good = piece.exposure.usable()
        rows, columns = np.indices(good.shape)
        middle = piece.exposure.pixel(*where(1))[0]
        near = np.hypot(rows - middle[0], columns - middle[1]) < SPOILED
        assert good[~near].all()
        assert every[good & near].min() > 0.45 * every.max()
        assert share == pytest.approx(every[good & near].sum(), rel=0.02)
        assert 0.1 < share < 0.9


def test_with_all_pixels_a_star_that_spills_would_be_wrong():
    pieces, light = star(8.0)
    blind = [
        replace(p, exposure=replace(p.exposure, flags=np.zeros_like(p.exposure.flags)))
        for p in pieces
    ]

    assert abs(np.median(measured(blind)[0] / light) - 1) > 0.1


@pytest.mark.parametrize("times", [14.0, 60.0])
def test_a_star_that_fills_its_pixels_too_fast_is_refused(times: float):
    pieces, light = star(times)

    after, filling = in_time(pieces, *where(8))

    assert np.isinf(filling.times).all()
    assert not filling.seen.any()
    assert not measured(after)[1].any()
    least = filling.least / UNIT
    np.testing.assert_allclose(least, light * MOST / times, rtol=0.03)


def test_something_else_can_fill_a_pixel():
    pieces, _ = star(0.3)
    hits = (
        (np.nan, Flag.OVERFLOW | Flag.SUR_ERROR),
        (np.nan, Flag.OVERFLOW | Flag.SUR_ERROR | Flag.SNOWBALL),
        (500.0, Flag.OVERFLOW | Flag.TRANSIENT),
        (0.3 * HALF, Flag.OVERFLOW),
    )
    for value, flag in hits:
        hit = []
        for piece in pieces:
            row, column = np.rint(piece.exposure.pixel(*where(1))[0]).astype(int)
            image, flags = piece.exposure.image.copy(), piece.exposure.flags.copy()
            image[row, column], flags[row, column] = value, int(flag)
            hit.append(replace(piece, exposure=replace(piece.exposure, image=image, flags=flags)))

        after, filling = in_time(hit, *where(8))

        assert not filling.times.any()
        assert not filling.least.any()
        for old, new in zip(hit, after, strict=True):
            np.testing.assert_array_equal(old.exposure.flags, new.exposure.flags)


def test_a_jump_in_the_middle_of_a_bright_star_is_left_out():
    pieces, light = star(5.0)
    hit = []
    for piece in pieces:
        row, column = np.rint(piece.exposure.pixel(*where(1))[0]).astype(int)
        image, flags = piece.exposure.image.copy(), piece.exposure.flags.copy()
        image[row, column] *= 1.5
        flags[row, column] |= int(Flag.TRANSIENT)
        hit.append(replace(piece, exposure=replace(piece.exposure, image=image, flags=flags)))

    after, filling = in_time(hit, *where(8))

    np.testing.assert_allclose(filling.times, 5, rtol=0.05)  # seen from the pixels beside it
    for old, new in zip(hit, after, strict=True):
        jumped = (old.exposure.flags & int(Flag.TRANSIENT)) != 0
        assert not new.exposure.usable()[jumped].any()
    np.testing.assert_allclose(measured(after)[0], light, rtol=0.05)


def neighbours(north: float, west: float) -> Stars:
    return Sky.empty().add(north, west, 1).stars()


def test_what_a_neighbour_spills_is_left_out():
    sky = Sky.empty().add(4, 3, 6 * HALF / 0.4).add(0, 0, 2)
    pieces = [camera(piece, 4, 3) for piece in sky.images(TIMES[:4], noise=0.2)]

    after = without_spilled(pieces, neighbours(4, 3))

    for old, new in zip(pieces, after, strict=True):
        marked = (new.exposure.flags & int(Flag.SPILLED)) != 0
        middle = old.exposure.pixel(*where(1, 4, 3))[0]
        rows, columns = np.nonzero(marked)
        assert 60 < marked.sum() < np.pi * SPOILED**2 + 10
        assert np.hypot(rows - middle[0], columns - middle[1]).max() < SPOILED
    assert without_spilled([], neighbours(4, 3)) == []
    assert without_spilled(pieces, NOWHERE) == pieces


def test_an_empty_place_beside_a_star_that_spills_is_not_too_bright_itself():
    sky = Sky.empty().add(0, 0, 30 * HALF / 0.4)
    pieces = [camera(piece) for piece in sky.images(TIMES[:4], noise=0.2)]
    beside = where(4, 0.7, 0)

    _, alone = in_time(pieces, *beside)
    after, filling = in_time(without_spilled(pieces, neighbours(0, 0)), *beside)

    assert np.all(alone.least > 0)
    assert not filling.times.any()
    assert not filling.least.any()
    (found,) = measure_apart(after, *beside, neighbours(0, 0))
    assert not np.any(found.seen > 0)


def test_a_neighbour_beside_another_one_still_spills():
    north = 4
    sky = Sky.empty().add(0, 0, 6 * HALF / 0.4).add(north, 0, 6 * HALF / 0.4)
    pieces = [camera(piece) for piece in sky.images(TIMES[:4], noise=0.2)]

    after = without_spilled(pieces, Sky.empty().add(0, 0, 1).add(north, 0, 1).stars())

    for piece in after:
        rows, columns = np.indices(piece.exposure.image.shape)
        first, second = (
            np.hypot(rows - row, columns - column)
            for row, column in (piece.exposure.pixel(*where(1, n))[0] for n in (0, north))
        )
        behind = (second < SPOILED - 0.5) & (first > SPOILED + 0.5)
        assert behind.sum() > 10
        assert np.all(piece.exposure.flags[behind] & int(Flag.SPILLED))


def test_a_faint_neighbour_cannot_spill():
    pieces, _ = star(6.0, count=4)
    beside = neighbours(0.5, 0)
    faint, bright = (replace(beside, g=np.array([g])) for g in (14.0, 9.0))

    assert without_spilled(pieces, faint) == pieces
    for stars in (bright, beside):  # one of them has no known brightness
        after = without_spilled(pieces, stars)
        assert all(np.any(piece.exposure.flags & int(Flag.SPILLED)) for piece in after)


def test_a_star_outside_of_the_image_changes_nothing():
    pieces, _ = star(5.0, count=2)

    after, filling = in_time(pieces, *where(2, 80, 0))

    assert after == pieces
    assert not filling.times.any()


def test_a_star_at_the_edge_of_an_image():
    # The middle of the star is on the last row, so a part of its pixels does not exist.
    first = Sky.empty().image(0, TIMES[0])
    ra, dec = first.exposure.position(np.array([[80.0, 40.0]]))
    zero = np.zeros(1)
    top = Sky(ra, dec, zero + 1, zero)._light(first.exposure, np.zeros(7)).max()
    sky = Sky(ra, dec, zero + 5 * HALF / top, zero)
    piece = sky.image(0, TIMES[0], noise=0.2)
    flags = np.where(piece.exposure.image > HALF, int(Flag.OVERFLOW), 0).astype(np.int32)
    piece = replace(piece, exposure=replace(piece.exposure, flags=flags))

    (after,), filling = in_time([piece], ra, dec)

    assert filling.times[0] == pytest.approx(5, rel=0.05)
    assert after.exposure.usable()[:70].all()
    assert 1 <= after.exposure.usable()[76:, 37:44].sum() < 5


def spoiled(pieces: list[Piece], value: float | None, flag: Flag, share: float) -> list[Piece]:
    """Return images in which the pixels are hit that get this share of the brightest one."""
    hit = []
    for piece in pieces:
        around = shares(piece) >= share * shares(piece).max()
        image, flags = piece.exposure.image.copy(), piece.exposure.flags.copy()
        flags[around] |= int(flag)
        if value is not None:
            image[around] = value
        hit.append(replace(piece, exposure=replace(piece.exposure, image=image, flags=flags)))
    return hit


@pytest.mark.parametrize(
    ("share", "flag"),
    [(0.5, Flag.OVERFLOW | Flag.SUR_ERROR), (1e-4, Flag.OVERFLOW | Flag.SUR_ERROR | Flag.SNOWBALL)],
    ids=["its other pixels are too faint", "a large hit by a particle"],
)
def test_a_large_hit_is_no_bright_star(share: float, flag: Flag):
    hit = spoiled(star(0.3)[0], np.nan, flag, share)

    after, filling = in_time(hit, *where(8))

    assert not filling.times.any()
    assert after == hit


def test_how_bright_a_star_is_at_least_needs_a_reason():
    """All good pixels are hit by a particle. Then nobody knows how much it is too bright."""
    after, filling = in_time(spoiled(star(5)[0], None, Flag.TRANSIENT, 0.5), *where(8))

    assert np.isinf(filling.times).all()
    assert not filling.least.any()
    assert not measured(after)[1].any()
