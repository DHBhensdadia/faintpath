"""Tables that tell where stars and known worlds are in each image of a field.

X and Y count the pixels of the stored piece from 1, as FITS files and their viewers do.
"""

from collections.abc import Collection, Sequence

import numpy as np
from astropy.io import fits

from faintpath.exposure import Exposure
from faintpath.motion import Viewpoints
from faintpath.stars import Stars
from faintpath.worlds import World


def star_tables(
    exposures: Sequence[Exposure], stars: Stars, releases: Collection[str]
) -> list[fits.BinTableHDU]:
    """Return a list of the stars, and a list of the places of each one in the images."""
    numbers, chosen, places = [], [], []
    if exposures:
        ra, dec = stars.seen_from(Viewpoints.of(exposures))
        for k, exposure in enumerate(exposures):
            found, place = exposure.inside(ra[:, k], dec[:, k])
            numbers.append(np.full(len(found), k + 1))
            chosen.append(found)
            places.append(place)
    number, star = _joined(numbers), _joined(chosen)
    y, x = np.concatenate([np.empty((0, 2)), *places]).T + 1
    marked = stars[np.unique(star)]
    catalogue = fits.BinTableHDU.from_columns(
        [
            fits.Column("ID", "K", array=marked.number),
            fits.Column("RA", "D", unit="deg", array=marked.ra),
            fits.Column("DEC", "D", unit="deg", array=marked.dec),
            fits.Column("EPOCH", "D", unit="yr", array=marked.epoch),
            fits.Column("PMRA", "D", unit="mas/yr", array=marked.motion_east),
            fits.Column("PMDEC", "D", unit="mas/yr", array=marked.motion_north),
            fits.Column("PARALLAX", "D", unit="mas", array=marked.parallax),
            fits.Column("G", "E", unit="mag", array=marked.g),
            fits.Column("BP", "E", unit="mag", array=marked.bp),
            fits.Column("RP", "E", unit="mag", array=marked.rp),
        ],
        name="STARS",
    )
    catalogue.header["CATALOG"] = " and ".join(f"Gaia {name}" for name in sorted(releases))
    moved = fits.BinTableHDU.from_columns(
        [
            fits.Column("NUMBER", "J", array=number),
            fits.Column("ID", "K", array=stars.number[star]),
            fits.Column("X", "E", unit="pixel", array=x),
            fits.Column("Y", "E", unit="pixel", array=y),
        ],
        name="STAR_PLACES",
    )
    return [catalogue, moved]


def world_table(exposures: Sequence[Exposure], worlds: Sequence[World]) -> fits.BinTableHDU:
    """Return the places of known worlds in the images that show them."""
    names, rows = [], []
    for world in worlds if exposures else ():
        ra, dec, distance = world.seen_from(Viewpoints.of(exposures))
        for k, exposure in enumerate(exposures):
            for row, column in exposure.inside(ra[[k]], dec[[k]])[1]:
                names.append(world.name)
                rows.append((k + 1, column + 1, row + 1, ra[k], dec[k], distance[k]))
    number, x, y, ra, dec, distance = np.array(rows, float).reshape(-1, 6).T
    return fits.BinTableHDU.from_columns(
        [
            fits.Column("NUMBER", "J", array=number),
            fits.Column("NAME", "A60", array=np.array(names, "U60")),
            fits.Column("X", "E", unit="pixel", array=x),
            fits.Column("Y", "E", unit="pixel", array=y),
            fits.Column("RA", "D", unit="deg", array=ra),
            fits.Column("DEC", "D", unit="deg", array=dec),
            fits.Column("DISTANCE", "D", unit="AU", array=distance),
        ],
        name="WORLD_PLACES",
    )


def whereabouts(world: World, exposures: Sequence[Exposure]) -> str:
    """Tell in one sentence in how many images a world is, or where else it was."""
    if not exposures:
        return f"{world.name}: there are no images."
    ra, dec, distance = world.seen_from(Viewpoints.of(exposures))
    count = sum(len(e.inside(ra[[k]], dec[[k]])[0]) for k, e in enumerate(exposures))
    if count:
        return (
            f"{world.name}: in {count} of {len(exposures)} images, "
            f"{distance.min():.2f} to {distance.max():.2f} AU away."
        )
    middle = len(exposures) // 2
    return (
        f"{world.name}: in none of the images. In the middle of this time, "
        f"it was at {ra[middle]:.4f} {dec[middle]:.4f}."
    )


def _joined(parts: Sequence[np.ndarray]) -> np.ndarray:
    return np.concatenate([np.empty(0, np.int64), *parts])
