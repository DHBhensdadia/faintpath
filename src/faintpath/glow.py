"""The glow of the sky: sunlight on dust, and light from the upper atmosphere of the Earth.

The glow is smooth on the sky, but every detector row sees another wavelength, so it changes
from row to row. In helium light, for example, it is a bright band across the detector. We
follow it with a smooth curve along the wavelength, whose height may change across the columns.
"""

import numpy as np
from numpy.typing import NDArray
from scipy.interpolate import BSpline
from scipy.sparse import csr_array

from faintpath.exposure import Exposure
from faintpath.flags import Flag

KNOTS = 12.0
"""Distance of the knots of the curve, in rows. With 20, a part of the helium line remains."""
WIDTH = 300.0
"""Distance in columns over which the height of the curve may change its slope."""
STIFFNESS = 1e-3
"""Weight of a smooth curve against the measured pixels. It bridges gaps without pixels."""
ENOUGH = 0.03
"""Share of the pixels that has to be free of known stars. Otherwise we use the others too."""
ROUNDS = 15
"""Most repetitions of the fit. In crowded sky it needs several to forget the bright stars."""
FEWEST = 50
"""Pixels that a bump of the curve needs. At least half of the bumps must have them."""
SMALLEST = 5
"""Rows and columns that a piece needs."""
MARGIN = 130
"""Columns to read on each side of a field. A small field alone would lose light of its planets:
with the margin, the curve swallows 0.2 % of the light of a faint point, without it 0.9 %."""


def sky_glow(exposure: Exposure) -> NDArray[np.float32]:
    """Return the glow in every pixel of a piece, in MJy/sr.

    Raises
    ------
    ValueError
        If there are too few usable pixels to know the glow.
    """
    good = exposure.usable()
    empty = good & ((exposure.flags & Flag.SOURCE) == 0)
    if empty.mean() > ENOUGH:
        good = empty
    height, width = good.shape
    if height < SMALLEST or width < SMALLEST:
        raise ValueError(f"{exposure.name} shows only a narrow strip")
    wavelength = exposure.approximate_wavelengths()[..., 0]
    step = np.median(np.abs(np.diff(wavelength, axis=0)))
    curve = _splines((wavelength / step).ravel(), KNOTS, 3)
    if np.mean(curve.T @ good.ravel() > FEWEST) < 0.5:
        raise ValueError(f"too few pixels of {exposure.name} are usable")
    across = _splines(np.tile(np.arange(float(width)), height), WIDTH, 1)
    model = _products(curve, across)
    stiff = np.kron(_bending(curve.shape[1]), np.eye(across.shape[1])).astype(float)
    values = np.where(good, exposure.image, 0).ravel().astype(float)
    weights = np.where(good, 1 / np.where(good, exposure.variance, 1), 0).ravel()
    return (model @ _robust_fit(model, values, weights, stiff)).reshape(height, width).astype("f4")


def glow_waves(wavelength: NDArray[np.floating]) -> NDArray[np.float32]:
    """Return what can be left of the glow in an image, as one column of pixels for each number.

    `sky_glow` looks at one image alone. In a crowded field it cannot know which part of the light
    comes from the glow and which from thousands of faint stars. A fit of all images can, and there
    these columns correct the glow. The first three are a level and two slopes. The others are the
    bumps of the curve along the wavelength, the same as in `sky_glow`, and the bumps with a height
    that changes across the columns.

    Parameters
    ----------
    wavelength
        In µm, for every pixel of the image.
    """
    height, width = wavelength.shape
    step = np.median(np.abs(np.diff(wavelength.astype(float), axis=0)))
    curve = _splines((wavelength / step).ravel().astype(float), KNOTS, 3).toarray()
    down = np.repeat(np.linspace(-1, 1, height), width)[:, None]
    right = np.tile(np.linspace(-1, 1, width), height)[:, None]
    return np.hstack([np.ones_like(down), down, right, curve, curve * right]).astype(np.float32)


def _splines(x: NDArray[np.float64], distance: float, degree: int) -> csr_array:
    """Return smooth bumps with knots at about equal distances, one column for each bump."""
    low, high = x.min(), x.max()
    knots = np.linspace(low, high, max(2, round((high - low) / distance) + 1))
    padded = np.concatenate([[low] * degree, knots, [high] * degree])
    return BSpline.design_matrix(x, padded, degree)


def _products(a: csr_array, b: csr_array) -> csr_array:
    """Return the product of every column of one matrix with every column of another."""
    rows = a.shape[0]
    values = a.data.reshape(rows, -1, 1) * b.data.reshape(rows, 1, -1)
    places = a.indices.reshape(rows, -1, 1) * b.shape[1] + b.indices.reshape(rows, 1, -1)
    each = values[0].size
    starts = np.arange(rows + 1) * each
    return csr_array(
        (values.ravel(), places.ravel(), starts), shape=(rows, a.shape[1] * b.shape[1])
    )


def _bending(count: int) -> NDArray[np.float64]:
    """Return the matrix that measures how strongly neighbouring bumps bend the curve."""
    second = np.diff(np.eye(count), 2, axis=0)
    return second.T @ second


def _robust_fit(
    model: csr_array,
    values: NDArray[np.float64],
    weights: NDArray[np.float64],
    stiff: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Fit the model to the pixels, and repeat it without pixels that are far away from it."""
    kept = weights > 0
    model, values, weights = model[kept], values[kept], weights[kept]
    noise = np.sqrt(1 / weights)
    near = np.ones(len(values), bool)
    for _ in range(ROUNDS):
        weighted = (model * (weights * near)[:, None]).T.tocsr()
        matrix = (weighted @ model).toarray()
        matrix += STIFFNESS * np.trace(matrix) / len(matrix) * stiff
        matrix[np.diag_indices(len(matrix))] += 1e-9 * np.trace(matrix) / len(matrix)
        solution = np.linalg.solve(matrix, weighted @ values)
        away = (values - model @ solution) / noise
        spread = 1.4826 * np.median(np.abs(away[near] - np.median(away[near])))
        before, near = near, np.abs(away) < 3 * spread
        if np.mean(near != before) < 1e-3:
            break
    return solution


def unevenness(exposure: Exposure, glow: NDArray[np.float32]) -> float:
    """Measure what is left of the glow: the scatter of 9 by 9 pixel averages beyond the noise.

    The unit is the noise of one pixel. 0.1 is normal. Above 0.5 the image has a problem.
    """
    side = 9
    height, width = (length // side * side for length in exposure.image.shape)
    clean = exposure.usable() & ((exposure.flags & Flag.SOURCE) == 0)
    rest = np.where(clean, exposure.image - glow, np.nan)[:height, :width]
    blocks = rest.reshape(height // side, side, width // side, side).swapaxes(1, 2)
    blocks = blocks.reshape(-1, side * side)
    blocks = blocks[np.isfinite(blocks).sum(axis=1) > side * side / 2].astype(float)
    if len(blocks) < 10:
        return float("nan")
    middle = np.nanmedian(blocks, axis=1, keepdims=True)
    spread = np.nanmedian(np.nanstd(blocks, axis=1))
    blocks[np.abs(blocks - middle) > 4 * spread] = np.nan
    expected = np.mean(np.nanvar(blocks, axis=1) / np.isfinite(blocks).sum(axis=1))
    beyond = np.var(np.nanmean(blocks, axis=1)) - expected
    noise = np.sqrt(np.nanmedian(exposure.variance[np.isfinite(exposure.image)]))
    return float(np.sqrt(max(beyond, 0)) / noise)
