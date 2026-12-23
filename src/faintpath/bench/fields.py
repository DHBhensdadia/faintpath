"""The test fields: fixed places in the sky with fixed lists of images."""

import hashlib
import json
import os
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from functools import partial
from importlib.resources import files
from importlib.resources.abc import Traversable
from pathlib import Path
from typing import Self

import numpy as np

from faintpath.archive import ArchiveError, read_piece
from faintpath.exposure import Exposure

FIELD_SIZE = 621.0
"""Side length of every test field in arcseconds, 101 detector pixels."""
MARGIN = {"extra_rows": 20, "extra_columns": 150}
"""Pixels kept around a field, to measure the background and to know the stars at its edge."""
READERS = 24


@dataclass(frozen=True)
class KnownObject:
    """A real Solar System object that crosses a field during the searched visit."""

    name: str
    source: str
    path: tuple[tuple[float, float, float], ...]
    """Times (MJD, UTC), right ascensions and declinations in degrees."""


@dataclass(frozen=True)
class FieldPlan:
    """The definition of a test field. It never changes, so that scores stay comparable."""

    name: str
    sky: str
    locked: bool
    ra: float
    dec: float
    visit: tuple[float, float]
    """First and last moment of the visit that is searched, MJD."""
    images: dict[str, str]
    """Names of the images, each with the fingerprint of the piece we use."""
    known: tuple[KnownObject, ...] = field(default=())

    @classmethod
    def read(cls, name: str) -> Self:
        """Read the definition of a field that comes with faintpath."""
        stored = json.loads(_folder().joinpath(f"{name}.json").read_text())
        stored["visit"] = tuple(stored["visit"])
        stored["known"] = tuple(
            KnownObject(k["name"], k["source"], tuple(tuple(p) for p in k["path"]))
            for k in stored["known"]
        )
        return cls(**stored)

    def to_json(self) -> str:
        """Return the definition as text."""
        return json.dumps(asdict(self), indent=1) + "\n"

    def searched(self, exposure: Exposure) -> bool:
        """Tell whether an image belongs to the visit that is searched."""
        return self.visit[0] <= exposure.mjd <= self.visit[1]


def _folder() -> Traversable:
    return files("faintpath.bench").joinpath("fields")


def field_names(*, locked: bool = False) -> list[str]:
    """Return the names of all open fields, or of all locked ones."""
    names = sorted(f.name[:-5] for f in _folder().iterdir() if f.name.endswith(".json"))
    return [name for name in names if FieldPlan.read(name).locked == locked]


def data_folder() -> Path:
    """Return the folder for downloaded images. The variable FAINTPATH_DATA can change it."""
    return Path(os.environ.get("FAINTPATH_DATA") or Path.home() / ".cache" / "faintpath")


def fingerprint(exposure: Exposure) -> str:
    """Return a short code that changes when any pixel of an image changes."""
    code = hashlib.sha256()
    for part in (exposure.image, exposure.flags, exposure.variance, exposure.star_shape):
        code.update(np.ascontiguousarray(part).tobytes())
    return code.hexdigest()[:16]


def download(
    names: Iterable[str],
    ra: float,
    dec: float,
    folder: Path,
    report: Callable[[int], None] = lambda _: None,
) -> dict[str, str]:
    """Read the pieces of many images and store each in a file of its own.

    Images that are already in the folder are not read again. Returns the fingerprints of all
    images that show the complete field.
    """
    folder.mkdir(parents=True, exist_ok=True)
    fetch = partial(_fetch, ra=ra, dec=dec, folder=folder)
    codes = {}
    with ThreadPoolExecutor(READERS) as pool:
        for name, code in pool.map(fetch, names):
            if code:
                codes[name] = code
            report(len(codes))
    return codes


def _fetch(name: str, ra: float, dec: float, folder: Path) -> tuple[str, str | None]:
    path = folder / _file_name(name)
    if path.exists():
        return name, fingerprint(Exposure.load(path))
    exposure = read_piece(name, ra, dec, FIELD_SIZE, **MARGIN)
    if exposure is None:
        return name, None
    unfinished = path.with_suffix(".part.npz")
    exposure.save(unfinished)
    unfinished.replace(path)
    return name, fingerprint(exposure)


def _file_name(image: str) -> str:
    return image.rpartition("/")[2].removesuffix(".fits") + ".npz"


def fetch_field(plan: FieldPlan, report: Callable[[int], None] = lambda _: None) -> None:
    """Download the images of a field, and make sure that they are the ones we scored before."""
    _compare(plan, download(plan.images, plan.ra, plan.dec, data_folder() / plan.name, report))


def _compare(plan: FieldPlan, codes: dict[str, str]) -> None:
    changed = [name for name, code in plan.images.items() if codes.get(name) != code]
    if changed:
        raise ArchiveError(
            f"{len(changed)} images of {plan.name} are not the ones the field was defined with, "
            f"for example {changed[0]}"
        )


def load_field(plan: FieldPlan) -> list[Exposure]:
    """Read the downloaded images of a field, in the order in which they were taken."""
    folder = data_folder() / plan.name
    try:
        with ThreadPoolExecutor(4) as pool:
            exposures = list(pool.map(lambda n: Exposure.load(folder / _file_name(n)), plan.images))
            codes = dict(zip(plan.images, pool.map(fingerprint, exposures), strict=True))
    except FileNotFoundError as missing:
        raise FileNotFoundError(
            f"the images of {plan.name} are not complete. Run: faintpath bench fetch"
        ) from missing
    _compare(plan, codes)
    return sorted(exposures, key=lambda e: (e.mjd, e.detector))
