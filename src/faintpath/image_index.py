"""The list of all SPHEREx images: which ones show a place, and when they were taken.

NASA's image search needs seconds for one point of the sky. This list holds the direction, the turn
and the time of every exposure, and a fixed map of the detectors tells the rest. So it is small, it
answers at once, and it works without the internet.

It also remembers a code for the content of every image. NASA sometimes replaces images by better
ones. Then the code changes, and results that were made with the old image can be found.
"""

import os
import re
import zlib
from collections.abc import Callable, Collection, Iterable
from dataclasses import dataclass
from functools import cached_property
from hashlib import blake2b
from pathlib import Path
from typing import NamedTuple, Self

import numpy as np
from astropy.io import fits
from numpy.typing import NDArray

from faintpath.archive import DETECTORS, ArchiveError, ImageEntry, data_folder
from faintpath.focal_plane import DETECTOR_COUNT, EDGES, directions, frames, pixels
from faintpath.square import SquareField

NAME = re.compile(
    r"(?P<folder>\w+/level2/(?P<period>\w+)/(?P<version>l2b\w*-v\d+-\d{4}-\d{3}))/(?P<detector>[1-6])/"
    r"level2_(?P=period)_(?P<number>\d{4})_(?P<pointing>\d)D(?P=detector)_spx_(?P=version)\.fits"
)
"""How NASA names the images."""
EXPOSURE_TIME = 115.12 / 86400
"""Length of an exposure in days."""
REACH = np.radians(6.0)
"""No detector sees anything that is farther away from the direction of the telescope."""
OUTLINE = 3
"""Places along each side of a field that tell which detectors see it."""
MAS = 3_600_000
"""Milliarcseconds in a degree. Directions are stored in whole ones."""
ANGLES = "RA", "DEC", "ROLL"
FILE = "images.fits.gz"
"""Name of the list in the data folder."""


EXPOSURE = np.dtype(
    [
        ("period", "U12"),
        ("number", np.int16),
        ("pointing", np.int16),
        ("mjd", np.float64),
        ("ra", np.float64),
        ("dec", np.float64),
        ("roll", np.float64),
        ("folder", np.int16, DETECTOR_COUNT),
        ("code", np.int32, DETECTOR_COUNT),
    ]
)
"""One exposure. Its name has a period like 2025W18_1B, the number of the target in this period and
the number of the exposure of this target. It has the start time (MJD, UTC), direction and turn of
the telescope in degrees (see `faintpath.focal_plane.frames`), and for each detector the number of
the folder with its image (-1 if there is no image) and a code for the content of the image."""
STRANGE = np.dtype(
    [
        ("exposure", np.int32),
        ("detector", np.int16),
        ("shift", np.float32, (4, 2)),
    ]
)
"""An image whose sky map from NASA differs from the map of the detectors, and how far its corners
are off. Stars show that the map of the detectors is right there, so places are never moved."""


class Seen(NamedTuple):
    """The images that show a field, in the order in which they were taken."""

    exposure: NDArray[np.intp]
    detector: NDArray[np.intp]
    place: NDArray[np.float64]
    """Row and column of the middle of the field, counted from 0 at the first pixel."""


class Differences(NamedTuple):
    """Images that are not in the list any more as they were."""

    exchanged: list[str]
    """NASA has put another image under the same name."""
    replaced: list[str]
    """There is a newer version under another name."""
    withdrawn: list[str]
    """NASA does not offer any image of this detector and exposure any more."""

    def __bool__(self) -> bool:
        """Whether there is any difference."""
        return any(self)


@dataclass(frozen=True)
class ImageList:
    """The list of all images."""

    date: str
    """When the list was compared with NASA's archive, UTC, like 2026-12-27T06:00:00."""
    folders: tuple[str, ...]
    exposures: NDArray[np.void]
    """A table of `EXPOSURE`, in the order of their names."""
    strange: NDArray[np.void]
    """A table of `STRANGE`, in the order of the exposures."""

    def __len__(self) -> int:
        """Return the number of exposures."""
        return len(self.exposures)

    @property
    def images(self) -> int:
        """Number of images."""
        return int((self.exposures["folder"] >= 0).sum())

    @cached_property
    def _middles(self) -> NDArray[np.float64]:
        return directions(self.exposures["ra"], self.exposures["dec"])

    @cached_property
    def _lines(self) -> dict[tuple[str, int, int], int]:
        return {name: line for line, name in enumerate(self.names())}

    def names(self) -> list[tuple[str, int, int]]:
        """Return period, number and pointing of every exposure."""
        return self.exposures[["period", "number", "pointing"]].tolist()

    def detectors(self, exposure: int) -> list[int]:
        """Return the detectors of which there is an image of this exposure."""
        return [d for d in DETECTORS if self.exposures["folder"][exposure, d - 1] >= 0]

    def name(self, exposure: int, detector: int) -> str:
        """Return the path of an image in the cloud copy."""
        e = self.exposures
        folder = self.folders[e["folder"][exposure, detector - 1]]
        period, version = folder.split("/")[-2:]
        target = f"{period}_{e['number'][exposure]:04d}_{e['pointing'][exposure]}D{detector}"
        return f"{folder}/{detector}/level2_{target}_spx_{version}.fits"

    def find(
        self,
        field: SquareField,
        *,
        detectors: Collection[int] = DETECTORS,
        first: float | None = None,
        last: float | None = None,
    ) -> Seen:
        """Return the images that show a field or a part of it.

        Parameters
        ----------
        field
            The area of the sky.
        detectors
            Numbers of the detectors.
        first, last
            Start and end of a time range, MJD.
        """
        middle = directions(np.array(field.ra), np.array(field.dec))
        near = self._near(middle, field.size, first, last)
        steps = OUTLINE if field.size else 1
        places = np.vstack([directions(*field.grid(steps)), middle])
        return self._shown(near, places, steps, detectors)

    def follow(
        self,
        places: Callable[[NDArray[np.float64]], tuple[NDArray[np.float64], NDArray[np.float64]]],
        *,
        detectors: Collection[int] = DETECTORS,
        first: float | None = None,
        last: float | None = None,
    ) -> Seen:
        """Return the images that show a moving target.

        Parameters
        ----------
        places
            Returns right ascensions and declinations in degrees for moments (MJD, UTC).
        detectors, first, last
            As in `find`.
        """
        if not len(self):
            return self._shown(np.zeros(0, np.intp), np.zeros((0, 1, 3)), 1, detectors)
        times = self.exposures["mjd"]
        # One place a day is enough to leave out nearly all exposures.
        days = np.arange(np.floor(times.min()), np.ceil(times.max()) + 1)
        path = directions(*places(days))
        step = np.linalg.norm(np.diff(path, axis=0), axis=1).max(initial=0)
        about = np.stack([np.interp(times, days, axis) for axis in path.T], axis=1)
        near = self._near(about, float(np.degrees(step)) * 3600, first, last)
        exact = directions(*places(times[near] + EXPOSURE_TIME / 2))
        return self._shown(near, exact[:, None], 1, detectors)

    def _near(
        self, place: NDArray[np.float64], size: float, first: float | None, last: float | None
    ) -> NDArray[np.intp]:
        """Return the exposures that can show an area around one place, or one for each exposure."""
        times = self.exposures["mjd"]
        far = REACH + np.radians(size / 3600)
        wanted = np.sum(self._middles * place, axis=1) > np.cos(far)
        wanted &= times + EXPOSURE_TIME >= (-np.inf if first is None else first)
        wanted &= times <= (np.inf if last is None else last)
        return np.flatnonzero(wanted)

    def _shown(
        self,
        near: NDArray[np.intp],
        places: NDArray[np.float64],
        steps: int,
        detectors: Collection[int],
    ) -> Seen:
        """Return the images of these exposures that show an area.

        Parameters
        ----------
        near
            Numbers of the exposures.
        places
            Directions of steps × steps places that fill the area, and of its middle, if this is
            another one. The same for all exposures, or a table for each.
        """
        e = self.exposures
        axes = frames(e["ra"][near], e["dec"][near], e["roll"][near])
        found = pixels(places @ axes.swapaxes(-1, -2)).swapaxes(1, 2)
        area = found[:, :, : steps**2].reshape(len(near), DETECTOR_COUNT, steps, steps, 2)
        shown = _touches(area)
        shown &= (e["folder"][near] >= 0) & np.isin(DETECTORS, list(detectors))
        line, detector = np.nonzero(shown)
        order = np.lexsort([detector, e["mjd"][near[line]]])
        line, detector = line[order], detector[order]
        return Seen(near[line], detector + 1, found[line, detector, -1])

    def entries(self, seen: Seen) -> list[ImageEntry]:
        """Return the time, the detector and the name of images."""
        pairs = zip(seen.exposure.tolist(), seen.detector.tolist(), strict=True)
        mjd, codes = self.exposures["mjd"], self.exposures["code"]
        return [
            ImageEntry(float(mjd[e]), d, self.name(e, d), int(codes[e, d - 1])) for e, d in pairs
        ]

    def differences(self, images: Iterable[tuple[str, str | int | None]]) -> Differences:
        """Tell which images are not the same any more.

        Parameters
        ----------
        images
            Name of each image, and its version as in `Exposure` or the code of its content. Without
            them, only the name is compared.
        """
        result = Differences([], [], [])
        for name, version in images:
            parts = NAME.fullmatch(name)
            if not parts:
                raise ValueError(f"unknown kind of image: {name}")
            key = parts["period"], int(parts["number"]), int(parts["pointing"])
            line, detector = self._lines.get(key), int(parts["detector"]) - 1
            folder = -1 if line is None else self.exposures["folder"][line, detector]
            if folder < 0:
                result.withdrawn.append(name)
            elif self.folders[folder] != parts["folder"]:
                result.replaced.append(name)
            elif version not in {"", None}:
                number = code(version) if isinstance(version, str) else version
                if number != self.exposures["code"][line, detector]:
                    result.exchanged.append(name)
        return result

    def save(self, path: Path) -> None:
        """Store the list as a FITS file with three tables."""
        first = fits.PrimaryHDU()
        first.header["ORIGIN"] = "faintpath"
        first.header["DATE"] = self.date, "compared with NASA's archive (UTC)"
        first.header["IMAGES"] = self.images
        first.header["EXPOSURE"] = len(self), "number of exposures"
        folders = [fits.Column("FOLDER", "A64", array=np.array(self.folders, dtype="S64"))]
        e, s = self.exposures, self.strange
        exposures = [
            fits.Column("PERIOD", "A12", array=e["period"].astype("S12")),
            fits.Column("NUMBER", "I", array=e["number"]),
            fits.Column("POINTING", "I", array=e["pointing"]),
            fits.Column("MJD", "D", unit="d", array=e["mjd"]),
            *(
                fits.Column(name, "J", unit="mas", array=np.rint(e[name.lower()] * MAS))
                for name in ANGLES
            ),
            fits.Column("FOLDER", "6I", array=e["folder"]),
            fits.Column("CODE", "6J", array=e["code"]),
        ]
        strange = [
            fits.Column("EXPOSURE", "J", array=s["exposure"]),
            fits.Column("DETECTOR", "I", array=s["detector"]),
            fits.Column("SHIFT", "8E", dim="(2,4)", unit="pixel", array=s["shift"]),
        ]
        tables = (("FOLDERS", folders), ("EXPOSURES", exposures), ("STRANGE", strange))
        file = fits.HDUList([first])
        file.extend(fits.BinTableHDU.from_columns(c, name=name) for name, c in tables)
        path.parent.mkdir(parents=True, exist_ok=True)
        unfinished = path.with_name(f"unfinished-{os.getpid()}-{path.name}")
        file.writeto(unfinished, overwrite=True)
        unfinished.replace(path)

    @classmethod
    def read(cls, path: Path) -> Self:
        """Read a stored list."""
        try:
            with fits.open(path) as file:
                date = file[0].header["DATE"]
                folders = tuple(file["FOLDERS"].data["FOLDER"].tolist())
                exposures = _table(file["EXPOSURES"].data, EXPOSURE)
                strange = _table(file["STRANGE"].data, STRANGE)
        except (OSError, EOFError, KeyError, IndexError, ValueError, zlib.error) as problem:
            raise ArchiveError(f"the list of images in {path} cannot be read: {problem}") from None
        for name in ANGLES:
            exposures[name.lower()] /= MAS
        return cls(date, folders, exposures, strange)


def _table(stored: fits.FITS_rec, kind: np.dtype) -> NDArray[np.void]:
    """Return a table of a FITS file as a table of our kind."""
    table = np.empty(len(stored), kind)
    for name in kind.names or ():
        table[name] = stored[name.upper()]
    return table


def code(version: str) -> int:
    """Return the code for a version of a file, as the server names it."""
    return int.from_bytes(blake2b(version.strip('"').encode(), digest_size=4).digest(), signed=True)


def _touches(places: NDArray[np.float64]) -> NDArray[np.bool_]:
    """Tell which detectors see a field or a part of it.

    Two shapes without dents overlap when their shadows overlap in the direction of every side.

    Parameters
    ----------
    places
        Rows and columns of places in the field, with the shape (images, 6, places from south to
        north, places from west to east, 2).
    """
    corners = np.stack(np.meshgrid(EDGES, EDGES, indexing="ij"), axis=-1).reshape(-1, 2)
    points = places.reshape(*places.shape[:2], places.shape[2] ** 2, 2)
    result = np.isfinite(points).all(axis=(-1, -2))
    middle = places.shape[2] // 2
    up = places[:, :, -1, middle] - places[:, :, 0, middle]
    side = places[:, :, middle, -1] - places[:, :, middle, 0]
    for direction in (
        np.broadcast_to([1.0, 0.0], up.shape),
        np.broadcast_to([0.0, 1.0], up.shape),
        up[..., ::-1] * [1, -1],
        side[..., ::-1] * [1, -1],
    ):
        field = np.einsum("...pk,...k->...p", points, direction)
        detector = np.einsum("pk,...k->...p", corners, direction)
        result &= field.max(-1) >= detector.min(-1)
        result &= field.min(-1) <= detector.max(-1)
    return result


def list_path() -> Path:
    """Return where the list is on this computer."""
    return data_folder() / FILE


def load() -> ImageList:
    """Read the list on this computer."""
    return ImageList.read(list_path())
