"""Measure the fixed map of the six detectors, and test it with other images.

Every image has its own sky map, which NASA fits to its stars. This program reads the sky maps of
random exposures, finds the one map that fits all of them best, and stores it in the package:

    uv run python benchmarks/focal_plane.py make

The test uses exposures that were not used for the map:

    uv run python benchmarks/focal_plane.py test --exposures 500 --seed 9

Both need about 30 MB for 200 exposures. Images are chosen from the list of `faintpath index`.
"""

import argparse
from collections import defaultdict
from collections.abc import Iterable
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
from astropy.io.fits import Header
from astropy.wcs import WCS

from faintpath import focal_plane
from faintpath.archive import CLOUD_COPY, RemoteFile
from faintpath.focal_plane import CORNERS, DETECTOR_COUNT, EDGES, SCALE, directions, powers
from faintpath.image_index import load
from faintpath.reader import BLOCK

TABLE = Path(__file__).parents[1] / "src/faintpath/focal_plane.npz"
STEPS = np.linspace(*EDGES, 12)
ROWS, COLUMNS = (part.ravel() for part in np.meshgrid(STEPS, STEPS, indexing="ij"))
ON_EDGE = np.isin(ROWS, EDGES) | np.isin(COLUMNS, EDGES)
AT_CORNERS = [
    int(np.flatnonzero((row == ROWS) & (column == COLUMNS))[0]) for row, column in CORNERS
]


def header(name: str) -> str:
    """Read the header of the brightness layer."""
    data = RemoteFile(CLOUD_COPY + name).read(0, 10 * BLOCK)
    start = data.index(b"XTENSION")
    return data[start:].decode("ascii", "replace")


def places(text: str) -> np.ndarray:
    """Return where the pixels of the grid are in the sky."""
    sky = WCS(Header.fromstring(text[: text.index(f"{'END':80s}")])).celestial
    return directions(*sky.all_pix2world(COLUMNS, ROWS, 0))


def exposures(names: Iterable[tuple[int, int, str]]) -> dict[int, dict[int, np.ndarray]]:
    """Return the grid of every image, by exposure and detector."""
    numbers, detectors, chosen = zip(*names, strict=True)
    with ThreadPoolExecutor(32) as pool, ProcessPoolExecutor() as workers:
        grids = list(workers.map(places, pool.map(header, chosen), chunksize=20))
    found: dict[int, dict[int, np.ndarray]] = defaultdict(dict)
    for number, detector, grid in zip(numbers, detectors, grids, strict=True):
        found[number][detector] = grid
    return found


def turn(places: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Return the rotation that brings the places best to the target."""
    left, _, right = np.linalg.svd(target.T @ places)
    left[:, -1] *= np.linalg.det(left @ right)
    return left @ right


def measure(complete: list[np.ndarray]) -> focal_plane.Map:
    """Return the map that fits all exposures best. Each has the shape (6, places, 3)."""
    flat = [sky.reshape(-1, 3) for sky in complete]
    mean = flat[0]
    for _ in range(5):  # the median, because a few images have a strange sky map
        mean = np.median([sky @ turn(sky, mean).T for sky in flat], axis=0)
        mean /= np.linalg.norm(mean, axis=1, keepdims=True)
    grid = mean.reshape(DETECTOR_COUNT, -1, 3)
    z = mean.mean(axis=0) / np.linalg.norm(mean.mean(axis=0))
    up = grid[:, EDGES[1] == ROWS].mean(axis=(0, 1)) - grid[:, EDGES[0] == ROWS].mean(axis=(0, 1))
    y = up - z * (up @ z)
    y /= np.linalg.norm(y)
    grid = grid @ np.stack([np.cross(y, z), y, z]).T
    middles, weights = [], []
    for places in grid:
        x, y = places[:, 0] / places[:, 2], places[:, 1] / places[:, 2]
        middle = (x.max() + x.min()) / 2, (y.max() + y.min()) / 2
        terms = powers((x - middle[0]) * SCALE, (y - middle[1]) * SCALE)
        weight, *_ = np.linalg.lstsq(terms, np.stack([ROWS, COLUMNS], axis=1))
        print(
            f"error of the formulas {abs(terms @ weight - np.stack([ROWS, COLUMNS], 1)).max():.4f} px"
        )
        middles.append(middle)
        weights.append(weight)
    return focal_plane.Map(np.array(middles), np.array(weights), grid[:, AT_CORNERS])


def report(found: dict[int, dict[int, np.ndarray]]) -> None:
    """Compare the map with the sky maps of the images."""
    largest = []
    typical = []
    for grids in found.values():
        sky = np.full((1, DETECTOR_COUNT, len(ROWS), 3), np.nan)
        for detector, grid in grids.items():
            sky[0, detector - 1] = grid
        axes = focal_plane.frames(*focal_plane.pointings(sky[:, :, AT_CORNERS]))
        shift = focal_plane.shifts(sky[:, :, AT_CORNERS], axes)[0]
        for detector, grid in grids.items():
            seen = focal_plane.pixels(grid @ axes[0].T)[:, detector - 1]
            if abs(shift[detector - 1]).max() > 0.5:
                seen = focal_plane.shifted(seen[None], shift[detector - 1][None])[0]
            error = np.hypot(*(seen - np.stack([ROWS, COLUMNS], axis=1)).T)
            typical.append(np.median(error))
            largest.append(error[ON_EDGE].max())
    print(f"{len(typical)} images. Typical error {np.median(typical):.3f} pixels.")
    shares = np.percentile(largest, [50, 99, 100])
    print("Largest error on the edge: half {:.2f}, 99 % {:.2f}, all {:.2f} pixels.".format(*shares))


def main() -> None:
    """Measure or test the map."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=["make", "test"])
    parser.add_argument("--exposures", type=int, default=250)
    parser.add_argument("--seed", type=int, default=1)
    options = parser.parse_args()
    listed = load()
    chosen = np.random.default_rng(options.seed).choice(
        len(listed), options.exposures, replace=False
    )
    found = exposures(
        (exposure, detector, listed.name(exposure, detector))
        for exposure in chosen.tolist()
        for detector in listed.detectors(exposure)
    )
    if options.task == "make":
        complete = [
            np.stack([grids[d] for d in range(1, DETECTOR_COUNT + 1)])
            for grids in found.values()
            if len(grids) == DETECTOR_COUNT
        ]
        middles, weights, corners = measure(complete)
        np.savez_compressed(TABLE, middles=middles, weights=weights, corners=corners)
        focal_plane.detector_map.cache_clear()
    report(found)


if __name__ == "__main__":
    main()
