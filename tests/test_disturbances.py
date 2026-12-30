from dataclasses import replace

import numpy as np
import pytest
from artificial_sky import TIMES, Sky, place

from faintpath import disturbances as module
from faintpath.disturbances import (
    AFTERGLOW,
    CAUSES,
    COPY,
    DEFECT,
    EDGE,
    HIT,
    NEIGHBOUR,
    REFLECTION,
    SATELLITE,
    SPLITTER,
    STRANGE,
    TOO_BRIGHT,
    Cause,
    disturbances,
    main_causes,
    strange_light,
)
from faintpath.exposure import Exposure
from faintpath.flags import HARMLESS, Flag

pytestmark = pytest.mark.usefixtures("artificial")

MIDDLE = tuple(np.array([value]) for value in place(0, 0))


def marked(flags: int, reach: float = 9, name: str = "") -> Exposure:
    """Return an image with a mark on all pixels up to a distance from the middle."""
    exposure = Sky.empty().image(0, TIMES[0]).exposure
    middle = exposure.pixel(*MIDDLE)[0]
    rows, columns = np.indices(exposure.flags.shape)
    near = np.hypot(rows - middle[0], columns - middle[1]) < reach
    return replace(
        exposure, flags=np.where(near, flags, 0).astype(np.int32), name=name or exposure.name
    )


def touched(exposure: Exposure, full: float = 0) -> dict[Cause, float]:
    (row,) = disturbances([exposure], *MIDDLE, np.array([full]))
    return {cause: value for cause, value in zip(CAUSES, row.tolist(), strict=True) if value > 1e-9}


def test_a_moving_object_is_looked_for_at_its_own_place_in_each_image():
    hit = marked(int(Flag.TRANSIENT), reach=5)
    ra, dec = np.array([place(0, 0), place(15, 0), place(0, 15)]).T

    found = disturbances([hit, hit, hit], ra, dec)[:, CAUSES.index(HIT)]

    assert found == pytest.approx([1, 0, 0], abs=0.02)


@pytest.mark.parametrize(
    ("flags", "cause"),
    [
        (Flag.TRANSIENT, HIT),
        (Flag.SNOWBALL | Flag.OVERFLOW, HIT),
        (Flag.HALO, HIT),
        (Flag.STREAK, SATELLITE),
        (Flag.SATELLITE_HALO, SATELLITE),
        (Flag.PERSIST, AFTERGLOW),
        (Flag.GHOST, REFLECTION),
        (Flag.GHOST_EXT, REFLECTION),
        (Flag.CROSSTALK, COPY),
        (Flag.DICHROIC, SPLITTER),
        (Flag.HOT, DEFECT),
        (Flag.NONFUNC | Flag.MISSING_DATA, DEFECT),
        (1 << 5, DEFECT),
        (Flag.OVERFLOW | Flag.BLOOM, NEIGHBOUR),
        (Flag.SPILLED | Flag.TRANSIENT, NEIGHBOUR),
    ],
)
def test_every_mark_has_a_cause(flags: int, cause: Cause):
    found = touched(marked(int(flags)))

    assert found[cause] == pytest.approx(1, abs=1e-6)
    assert set(found) <= {cause, HIT}
    assert set(found) == {cause} or flags & Flag.TRANSIENT


def test_every_flag_of_nasa_is_used():
    named = HARMLESS
    for cause in CAUSES:
        assert not named & cause.flags
        named |= cause.flags

    assert named == Flag(sum(Flag))
    assert len({cause.code for cause in CAUSES}) == len({cause.name for cause in CAUSES}) == 11


def test_an_object_that_is_too_bright_is_its_own_cause():
    flags = Flag.OVERFLOW | Flag.TRANSIENT | Flag.BLOOM

    assert touched(marked(int(flags)), full=5) == {TOO_BRIGHT: pytest.approx(1)}
    assert set(touched(marked(int(flags | Flag.PERSIST)), full=5)) == {TOO_BRIGHT, AFTERGLOW}


def test_only_the_light_on_marked_pixels_counts():
    few, more = (touched(marked(int(Flag.PERSIST), reach))[AFTERGLOW] for reach in (0.9, 2))

    assert 0.1 < few < more < 0.99
    assert touched(marked(int(HARMLESS))) == {}


def test_pixels_without_a_value_do_not_work():
    exposure = marked(0)
    exposure = replace(exposure, image=exposure.image * np.nan)

    assert touched(exposure) == {DEFECT: pytest.approx(1)}


def test_an_object_at_the_edge():
    exposure = marked(0)
    row = round(float(exposure.pixel(*MIDDLE)[0, 0]))
    cut = exposure.part(slice(row + 1, 81), slice(0, 81))

    found = touched(cut)

    assert set(found) == {EDGE}
    assert 0.4 < found[EDGE] < 0.95
    nowhere = np.array([np.nan])
    assert not disturbances([exposure], nowhere, nowhere).any()


@pytest.mark.parametrize(
    ("name", "light"),
    [
        ("level2_2025W17_4B_0007_1D4_spx_l2b-v13-2025-198.fits", "star"),
        ("level2_2025W17_4B_0007_1D1_spx_l2b-v13-2025-198.fits", None),
        ("level2_2026W17_4B_0007_1D4_spx_l2b-v13-2025-198.fits", None),
        ("something else", None),
    ],
)
def test_images_on_the_list_of_nasa(name: str, light: str | None):
    assert strange_light(name) == light
    assert touched(marked(0, name=name)) == ({STRANGE: 1.0} if light else {})


def test_the_list_of_nasa():
    listed = module._listed()

    assert len(listed) == 524
    assert {light for light, _ in listed.values()} == {"star", "moon", "particles", "unknown"}
    assert {len(strength) for _, strength in listed.values()} == {6}


def test_the_main_cause():
    shares = np.zeros((3, len(CAUSES)))
    shares[0, 4], shares[0, 8] = 0.5, 0.2
    shares[1, 3] = 0.01

    assert main_causes(shares) == [AFTERGLOW, None, None]
