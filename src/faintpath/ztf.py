"""What another telescope saw in the same nights: the Zwicky Transient Facility (ZTF).

ZTF takes an image of the whole northern sky every two or three nights, and sees bodies as faint as
20.5 mag in each of them. Its images become public after two to five months. In its difference images
everything that stays the same is already removed. So a body that SPHEREx has seen must be there too,
at the place where its orbit says, and nothing of SPHEREx's noise can be.

Documentation: https://irsa.ipac.caltech.edu/data/ZTF/docs/ztf_explanatory_supplement.pdf
"""

import csv
import io
import warnings
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS, FITSFixedWarning
from numpy.typing import NDArray
from scipy.ndimage import correlate, map_coordinates

from faintpath.again import Area
from faintpath.archive import ArchiveError, ask, data_folder
from faintpath.light import AB_ZERO
from faintpath.motion import Viewpoints, dynamical_time, earth
from faintpath.square import SquareField
from faintpath.storage import clean, used

type Table = NDArray[np.float64]

IMAGES = "https://irsa.ipac.caltech.edu/ibe/data/ztf/products/sci"
SEARCH = "https://irsa.ipac.caltech.edu/ibe/search/ztf/products/sci"

SOUTHEST = -31.0
"""Declination in degrees. ZTF sees nothing below it."""
FIRST_NIGHT = 57754
"""MJD of the night with the number 0."""
NIGHTS = 12
"""Nights for which the list of images is asked at the same time. The server needs long for more."""
MOST = 30
"""Images that are used. If there are more, they are taken evenly from the whole visit."""
CONNECTIONS = 3
"""With more at the same time, the server answers that it is busy."""
BROKEN = 1 << 25
"""From this number on, the sum of warnings of an image says that it cannot be used."""
STEP = 0.8
"""Distance between two places of the raster in arcseconds."""
AROUND = 45.0
"""The area is this much wider than the path of the candidate, on each side, in arcseconds."""
MARGIN = 12.0
"""More that is loaded on each side, for the light of points at the border."""
PIXEL = 1.01
"""In arcseconds."""
OWN = 5.0
"""Light this close to a body belongs to it, in arcseconds."""
FLAT = 0.03
"""Where ZTF has no older image to subtract, all pixels have the same value, far below the sky. Real
sky never has one value in such a share of its pixels, also if the image was compressed."""
SPREAD = 1.0
"""Compressing an image changes such a value by less than this, in counts. The sky varies by more."""
LOWEST = -30.0
"""Pixels that are this many σ below the sky are marks for bad ones."""
STAMP = 7
"""Pixels on each side of a point that belong to its image."""
WHOLE = 0.7
"""Share of the light of a point that has to fall on good pixels."""
COLOURS = {"zg": 0.5, "zr": 1.0, "zi": 1.3}
"""Light of a usual distant body in each filter, compared with the red one."""
NAMES = {"zg": "green", "zr": "red", "zi": "near infrared"}
USUAL = 0.35, 1.6
"""Visible red light of a rocky or icy body, compared with its light between 0.75 and 2.4 µm."""
LARGEST = 20.0
"""The same for a planet with a deep atmosphere. Methane there takes most of the infrared light."""
ATMOSPHERES = 0.2
"""How probable such a planet is."""
FACTORS = 60


@dataclass(frozen=True)
class Shot:
    """One image of ZTF."""

    name: str
    """Name of its files, without the end."""
    mjd: float
    """Middle of the exposure, UTC."""
    band: str
    """Its filter, one of `COLOURS`."""
    seeing: float
    """Width of a star in arcseconds, at half of its height."""

    @property
    def address(self) -> str:
        """Where its difference image is."""
        day = self.name.split("_")[1]
        return f"{IMAGES}/{day[:4]}/{day[4:8]}/{day[8:]}/{self.name}_scimrefdiffimg.fits.fz"


def shots(place: Callable[[float], tuple[float, float]], first: float, last: float) -> list[Shot]:
    """Return the public images that show a moving place, evenly chosen if there are too many.

    Parameters
    ----------
    place
        Returns right ascension and declination in degrees for a moment (MJD, UTC).
    first, last
        First and last moment, MJD, UTC.
    """
    starts = np.arange(np.floor(first), last, NIGHTS).tolist()
    with ThreadPoolExecutor(CONNECTIONS) as pool:
        lists = pool.map(lambda start: _listed(place, start, min(start + NIGHTS, last)), starts)
        found = {shot.name: shot for some in lists for shot in some}
    inside = sorted(
        (shot for shot in found.values() if first <= shot.mjd <= last), key=lambda shot: shot.mjd
    )
    chosen = np.linspace(0, len(inside) - 1, min(MOST, len(inside)))
    return [inside[k] for k in np.rint(chosen).astype(int)]


def _listed(place: Callable[[float], tuple[float, float]], first: float, last: float) -> list[Shot]:
    """Return the images of some nights."""
    ra, dec = place((first + last) / 2)
    nights = (int(moment) - FIRST_NIGHT for moment in (first, last))
    question = {
        "POS": f"{ra:.5f},{dec:.5f}",
        "WHERE": "nid>={} AND nid<={}".format(*nights),
        "ct": "csv",
    }
    status, _, data = ask(SEARCH, fields=question, patience=150, repeat=1, refused=3)
    lines = csv.DictReader(io.StringIO(data.decode(errors="replace")))
    if status != 200 or "filefracday" not in (lines.fieldnames or ()):
        raise ArchiveError(f"the list of ZTF's images failed with status {status}")
    return [
        Shot(
            f"ztf_{line['filefracday']}_{int(line['field']):06d}_{line['filtercode']}"
            f"_c{int(line['ccdid']):02d}_o_q{int(line['qid'])}",
            float(line["obsjd"]) - 2400000.5 + float(line["exptime"]) / 2 / 86400,
            line["filtercode"],
            float(line["seeing"]),
        )
        for line in lines
        if int(line["infobits"]) < BROKEN and line["filtercode"] in COLOURS
    ]


def area(
    shots: Sequence[Shot], place: Callable[[float], tuple[float, float]], unit: float
) -> tuple[Area, list[Shot]] | None:
    """Load the images around a path, and return them as maps for a search.

    Parameters
    ----------
    shots
        The images.
    place
        As for `shots`.
    unit
        µJy of one unit of light in the maps of the candidate.

    Returns
    -------
    area, shown
        The maps and their images, or nothing if no image shows the path.
    """
    if not shots:
        return None
    field = _around([place(shot.mjd) for shot in shots])
    with ThreadPoolExecutor(CONNECTIONS) as pool:
        files = list(pool.map(lambda shot: _load(shot, field), shots))
    used(_folder(field))
    clean()
    if all(data == b"" for data in files):
        raise ArchiveError("the images of ZTF cannot be loaded now")
    found = [
        (shot, *_map(data, shot, field)) for shot, data in zip(shots, files, strict=True) if data
    ]
    found = [(shot, light, weight) for shot, light, weight in found if weight.any()]
    if not found:
        return None
    shown = [shot for shot, _, _ in found]
    mjd = dynamical_time([shot.mjd for shot in shown])
    colours = np.array([COLOURS[shot.band] for shot in shown])[:, None, None]
    weight = np.array([weight for _, _, weight in found]) * (colours * unit) ** 2
    light = np.array([light for _, light, _ in found]) / (colours * unit) * weight
    return Area("ZTF", field, Viewpoints(mjd, earth(mjd)), light, weight, STEP, OWN), shown


def _around(places: Sequence[tuple[float, float]]) -> SquareField:
    """Return the area around a path. Ninety degrees from the Sun, a body slows down and turns."""
    ra, dec = np.array(places).T
    start = SquareField(places[0][0], places[0][1], 0)
    path = np.stack(start.offsets(ra, dec))
    low, high = path.min(axis=1), path.max(axis=1)
    middle = start.places(*((low + high)[:, None] / 2))
    size = float((high - low).max()) + 2 * AROUND
    return SquareField(round(float(middle[0][0]), 5), round(float(middle[1][0]), 5), np.ceil(size))


def factors(light: float, unit: float, best: float) -> Table:
    """Return how much brighter a body can be in the red light than in the maps of the candidate.

    Parameters
    ----------
    light
        Of the candidate in µJy, from the search.
    unit
        As for `area`.
    best
        Its light in the maps. It can be lower, if the light of single images was limited.
    """
    others = round(ATMOSPHERES * FACTORS)
    usual = np.geomspace(*USUAL, FACTORS - others)
    return np.append(usual, np.geomspace(USUAL[1], LARGEST, others)) * light / (unit * best)


def _folder(field: SquareField) -> Path:
    """Return the folder for all images of an area."""
    return data_folder() / "ztf" / f"{field.ra:.5f}_{field.dec:+.5f}_{field.size:.0f}"


def _load(shot: Shot, field: SquareField) -> bytes | None:
    """Return a part of a difference image.

    It is nothing if the image does not show the place, and empty if the server does not give it.
    """
    path = _folder(field) / f"{shot.name}.fits"
    if path.exists():
        return path.read_bytes()
    question = {
        "center": f"{field.ra:.5f},{field.dec:.5f}",
        "size": f"{(field.size + 2 * MARGIN) / 3600:.4f}deg",
        "gzip": "false",
    }
    try:
        status, _, data = ask(shot.address, fields=question, patience=60, repeat=2, refused=8)
    except ArchiveError:
        return b""
    if status == 404 or b"does not overlap" in data:
        return None
    if status != 200:
        return b""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as unfinished:
        unfinished.write(data)
    Path(unfinished.name).replace(path)
    return data


def _map(data: bytes, shot: Shot, field: SquareField) -> tuple[Table, Table]:
    """Return the light of a point in µJy at each place of the raster, and 1 / variance."""
    try:
        with warnings.catch_warnings(), fits.open(io.BytesIO(data)) as file:
            warnings.simplefilter("ignore", FITSFixedWarning)
            part = next(one for one in file if one.data is not None and one.data.ndim == 2)
            image, coordinates = part.data.astype(float), WCS(part.header)
            zero = float(part.header["MAGZP"])
    except (OSError, KeyError, StopIteration) as problem:
        raise ArchiveError(f"{shot.name} of ZTF cannot be read: {problem}") from problem
    light = point_light(real(image), shot.seeing / PIXEL) * 10 ** (-0.4 * (zero - AB_ZERO))
    known = np.isfinite(light)
    # Close to a bright star, the two images can differ everywhere. That is no light of a body.
    light = light - np.median(light[known]) if known.any() else light
    side = 2 * round(field.size / 2 / STEP) + 1
    column, row = coordinates.all_world2pix(*field.raster(STEP, side), 0)
    here = map_coordinates(np.where(known, light, 0), [row, column], order=1)
    good = map_coordinates(known.astype(float), [row, column], order=1) > 1 - 1e-6
    if not good.any():
        return np.zeros((2, side, side))[0], np.zeros((side, side))
    noise = 1.4826 * np.median(np.abs(light[known]))
    return np.where(good, here, 0), good / noise**2


def real(image: Table) -> Table:
    """Return an image in which bad pixels, and places without an older image, are NaN."""
    values, which, count = np.unique(np.round(image, 2), return_inverse=True, return_counts=True)
    flat = (count > FLAT * image.size) | ~np.isfinite(values)
    image = np.where(flat[which].reshape(image.shape), np.nan, image)
    lowest = image < np.nanmin(image, initial=np.inf) + SPREAD
    if np.count_nonzero(lowest) > FLAT * image.size:
        image = np.where(lowest, np.nan, image)
    if np.isnan(image).all():
        return image
    middle = np.nanmedian(image)
    width = 1.4826 * np.nanmedian(np.abs(image - middle))
    return np.where(image < middle + LOWEST * width, np.nan, image)


def point_light(image: Table, width: float) -> Table:
    """Return the light of a point in the middle of each pixel, as the best fit of a round star.

    Parameters
    ----------
    image
        Bad pixels are NaN.
    width
        Of a star in pixels, at half of its height.
    """
    steps = np.arange(-STAMP, STAMP + 1)
    shape = np.exp(-4 * np.log(2) * (steps[:, None] ** 2 + steps**2) / width**2)
    shape /= shape.sum()
    good = np.isfinite(image)
    above = correlate(np.where(good, image, 0), shape, mode="constant")
    below = correlate(good.astype(float), shape**2, mode="constant")
    enough = below > WHOLE * (shape**2).sum()
    return np.divide(above, below, out=np.full_like(above, np.nan), where=enough)
