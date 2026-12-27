"""Where a place on the sky falls on the six detectors of SPHEREx.

The detectors are fixed to each other, and the telescope always bends the light in the same way. So
the direction and the turn of the telescope are enough to know which pixel of which detector sees
a place, usually within 0.1 pixels. `benchmarks/focal_plane.py` measures the map from the sky maps
of NASA's images.

Every exposure has a frame with three axes: z is the direction of the telescope, y goes up the
columns of the detectors, and x is at a right angle to both.
"""

from functools import cache
from importlib.resources import files
from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray

from faintpath.exposure import SIDE, Exposure

DETECTOR_COUNT = 6
ORDER = 4
"""Highest power in the formulas of the map."""
SCALE = 30.0
"""Brings distances on a detector to about 1, so that the formulas are exact."""
EDGES = -0.5, SIDE - 0.5
"""Where the first pixel begins and the last one ends."""
CORNERS = np.array([(r, c) for r, c in zip(np.repeat(EDGES, 2), np.tile(EDGES, 2), strict=True)])
CORNERS = CORNERS[[0, 1, 3, 2]]
"""Row and column of the corners, in the order in which NASA lists them."""
PIXEL = np.radians(6.15 / 3600)
"""Width of a pixel in radians."""
STRANGE = 1.0
"""An image that differs more than this many pixels from the map must not turn the others."""
BENT = 0.4
"""A sky map that is bent by more than this many pixels is wrong. The good ones reach 0.3."""


class Map(NamedTuple):
    """The measured map of the detectors."""

    middles: NDArray[np.float64]
    """Middle of each detector, as x/z and y/z in the frame of the exposure."""
    weights: NDArray[np.float64]
    """For each detector the weights of all powers, for the row and the column."""
    corners: NDArray[np.float64]
    """Direction of each corner of each detector in the frame of the exposure."""


@cache
def detector_map() -> Map:
    """Return the map that comes with this package."""
    with (files("faintpath") / "focal_plane.npz").open("rb") as file, np.load(file) as stored:
        return Map(stored["middles"], stored["weights"], stored["corners"])


def directions(ra: NDArray[np.float64], dec: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return unit vectors for places on the sky in degrees."""
    ra, dec = np.radians(ra), np.radians(dec)
    return np.stack([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)], axis=-1)


def frames(
    ra: NDArray[np.float64], dec: NDArray[np.float64], roll: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Return the axes x, y and z of exposures.

    Parameters
    ----------
    ra, dec
        Direction of the telescope in degrees.
    roll
        Direction of the axis y, in degrees from north to east.
    """
    z = directions(ra, dec)
    east = directions(np.asarray(ra) + 90, np.zeros_like(dec))
    turn = np.radians(roll)[..., None]
    y = np.cos(turn) * np.cross(z, east) + np.sin(turn) * east
    return np.stack([np.cross(y, z), y, z], axis=-2)


def powers(x: NDArray[np.float64], y: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return all products of powers of x and y up to the highest order."""
    pairs = [(i, j) for i in range(ORDER + 1) for j in range(ORDER + 1 - i)]
    return np.stack([x**i * y**j for i, j in pairs], axis=-1)


def pixels(seen: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return row and column on each detector, for directions in the frame of their exposure.

    Counted from 0 at the centre of the first pixel. A place that a detector does not see gets a
    pixel outside of it, and a place behind the telescope gets NaN.

    Parameters
    ----------
    seen
        Vectors, with the axes x, y and z last.

    Returns
    -------
    NDArray
        The shape of `seen` without its last axis, then the detectors, then row and column.
    """
    middles, weights, _ = detector_map()
    forward = np.where(seen[..., 2] > 0, seen[..., 2], np.nan)
    x = (seen[..., 0] / forward)[..., None] - middles[:, 0]
    y = (seen[..., 1] / forward)[..., None] - middles[:, 1]
    return np.einsum("...dk,dkp->...dp", powers(x * SCALE, y * SCALE), weights)


def pointings(
    corners: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Return direction and turn of exposures, from where the corners of their images are.

    An image that does not fit to the others of its exposure is left out.

    Parameters
    ----------
    corners
        Unit vectors with the shape (exposures, 6 detectors, 4 corners, 3). NaN for an image that
        does not exist. Every exposure needs at least one.

    Returns
    -------
    ra, dec, roll
        As in `frames`, in degrees.
    """
    plan = detector_map().corners
    used = np.isfinite(corners).all(axis=(2, 3))
    known = np.where(used[..., None, None], corners, 0.0)
    while True:
        axes = _turns(known * used[..., None, None], plan)
        error = np.linalg.norm(known @ axes.swapaxes(-1, -2)[:, None] - plan, axis=-1).max(axis=-1)
        error = np.where(used, error / PIXEL, 0.0)
        worst = error.argmax(axis=1)
        strange = (error.max(axis=1) > STRANGE) & (used.sum(axis=1) > 2)
        if not strange.any():
            break
        used[strange, worst[strange]] = False
    z = axes[:, 2]
    ra = np.degrees(np.arctan2(z[:, 1], z[:, 0])) % 360
    dec = np.degrees(np.arctan2(z[:, 2], np.hypot(z[:, 0], z[:, 1])))
    east = directions(ra + 90, np.zeros_like(dec))
    y = axes[:, 1]
    roll = np.degrees(np.arctan2((y * east).sum(-1), (y * np.cross(z, east)).sum(-1)))
    return ra, dec, roll % 360


def _turns(places: NDArray[np.float64], plan: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return the rotations that bring places on the sky best to where the plan has them."""
    left, _, right = np.linalg.svd(np.einsum("dcp,ndcs->nps", plan, places))
    left[..., -1] *= np.linalg.det(left @ right)[:, None]
    return left @ right


def bend(exposure: Exposure) -> float:
    """Return how far the sky map of an image is from the shape of its detector, in pixels.

    The telescope can turn, but its detectors cannot change their shape. In 0.3 % of the images,
    NASA's map is off by 1 to 40 pixels at one side, and every one of them has another shape there
    than the usual images.
    """
    corners = directions(*exposure.wcs.all_pix2world(CORNERS[:, ::-1], 0).T)
    plan = detector_map().corners[[exposure.detector - 1]]
    turned = corners @ _turns(corners[None, None], plan)[0].T
    return float(np.linalg.norm(turned - plan[0], axis=1).max() / PIXEL)


def shifts(corners: NDArray[np.float64], axes: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return how far the corners of images are from where the map has them, in pixels.

    The shape is (exposures, 6 detectors, 4 corners, 2). NaN for images that do not exist.
    """
    seen = corners @ axes.swapaxes(-1, -2)[:, None]
    found = np.stack([pixels(seen[:, d])[..., d, :] for d in range(DETECTOR_COUNT)], axis=1)
    return CORNERS - found


def shifted(places: NDArray[np.float64], shift: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return the pixels of an image that differs from the map.

    Parameters
    ----------
    places
        Rows and columns from the map, with the shape (images, places, 2).
    shift
        For each image how far its corners are off, with the shape (images, 4, 2). In between, the
        shift changes evenly.
    """
    row, column = np.moveaxis((places - EDGES[0]) / SIDE, -1, 0)
    shares = np.stack(
        [(1 - row) * (1 - column), (1 - row) * column, row * column, row * (1 - column)], axis=-1
    )
    return places + shares @ shift
