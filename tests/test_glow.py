from dataclasses import replace

import numpy as np
import pytest
from conftest import photo, wavelength_table

from faintpath.exposure import Exposure
from faintpath.flags import Flag
from faintpath.glow import glow_waves, sky_glow, unevenness

NOISE = 0.01


def true_glow(height: int, width: int) -> np.ndarray:
    """Return a bright band like that of helium light, brighter on one side.

    With the resolution of SPHEREx, even a sharp line is about 100 rows wide.
    """
    rows, columns = np.mgrid[0:height, 0:width]
    line = np.exp(-(((rows - 0.5 * height + 0.005 * columns) / 45) ** 2))
    return 0.2 + 0.001 * rows + 0.3 * line * (1 + columns / width)


def image_with_glow(height: int = 120, width: int = 260) -> Exposure:
    rng = np.random.default_rng(4)
    table = wavelength_table().data[0]
    image = true_glow(height, width) + rng.normal(0, NOISE, (height, width))
    return replace(
        photo(60000, 1),
        image=image.astype(np.float32),
        flags=np.zeros((height, width), np.int32),
        variance=np.full((height, width), NOISE**2, np.float32),
        row=0,
        column=0,
        wavelength_rows=table["Y"],
        wavelength_columns=table["X"],
        wavelengths=table["VALUES"],
    )


def test_the_glow_is_removed():
    exposure = image_with_glow()

    glow = sky_glow(exposure)

    error = glow - true_glow(*glow.shape)
    assert np.abs(error).max() < NOISE
    assert error.std() < 0.15 * NOISE
    assert unevenness(exposure, glow) < 0.1
    assert unevenness(exposure, np.full_like(glow, glow.mean())) > 5


def test_a_faint_point_keeps_its_light():
    exposure = image_with_glow()
    image = exposure.image.copy()
    image[60, 130] += 5 * NOISE

    swallowed = sky_glow(replace(exposure, image=image)) - sky_glow(exposure)

    assert swallowed[60, 130] < 0.01 * 5 * NOISE


@pytest.mark.parametrize("share", [0.3, 1.0])
def test_stars_and_bad_pixels_do_not_change_the_glow(share: float):
    exposure = image_with_glow()
    rng = np.random.default_rng(6)
    image, flags = exposure.image.copy(), exposure.flags.copy()
    known = rng.random(image.shape) < share
    flags[known] |= Flag.SOURCE
    image[rng.random(image.shape) < 0.03] += 3
    hot = rng.random(image.shape) < 0.1
    image[hot], flags[hot] = 1e4, Flag.HOT
    image[:, 70:75], flags[:, 70:75] = np.nan, Flag.MISSING_DATA

    glow = sky_glow(replace(exposure, image=image, flags=flags))

    assert np.abs(glow - true_glow(*glow.shape)).max() < 1.5 * NOISE


def test_a_gap_without_pixels_is_bridged():
    exposure = image_with_glow()
    flags = exposure.flags.copy()
    flags[80:105] = Flag.DICHROIC

    glow = sky_glow(replace(exposure, flags=flags))

    assert np.abs(glow - true_glow(*glow.shape)).max() < 5 * NOISE


def test_too_few_pixels_are_an_error():
    exposure = image_with_glow()
    flags = np.full_like(exposure.flags, Flag.HOT)
    flags[:3] = 0
    with pytest.raises(ValueError, match="usable"):
        sky_glow(replace(exposure, flags=flags))

    with pytest.raises(ValueError, match="strip"):
        sky_glow(exposure.part(slice(0, 4), slice(0, 200)))


def test_unevenness_is_unknown_when_stars_cover_everything():
    exposure = image_with_glow()
    crowded = replace(exposure, flags=np.full_like(exposure.flags, Flag.SOURCE))

    assert np.isnan(unevenness(crowded, sky_glow(crowded)))


def test_the_waves_can_follow_a_band_of_light():
    height, width = 120, 90
    rows, columns = np.mgrid[0:height, 0:width]
    wavelength = 1 + 0.002 * rows + 1e-5 * columns
    band = np.exp(-(((rows - 50) / 25) ** 2)) * (1 + columns / width)

    waves = glow_waves(wavelength.astype(np.float32))

    assert waves.shape[0] == height * width
    np.testing.assert_allclose(waves[:, 0], 1)
    for k, away in ((1, rows / (height - 1)), (2, columns / (width - 1))):
        np.testing.assert_allclose(waves[:, k], 2 * away.ravel() - 1, atol=1e-6)
    numbers = np.linalg.lstsq(waves.astype(float), band.ravel(), rcond=None)[0]
    assert np.abs(waves @ numbers - band.ravel()).max() < 0.02
    slopes = np.linalg.lstsq(waves[:, :3].astype(float), band.ravel(), rcond=None)[0]
    assert np.abs(waves[:, :3] @ slopes - band.ravel()).max() > 0.5
