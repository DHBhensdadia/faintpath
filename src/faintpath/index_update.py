"""Keep the list of all images up to date.

A program on GitHub compares the list with NASA's archive every week and publishes it. Usually we
only fetch this list. The comparison itself can be done on every computer too: the cloud copy tells
the name and a version of each file, and the first part of a new image tells where it is in the sky.
"""

import html
import os
import re
import time
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray

from faintpath import archive
from faintpath.archive import (
    CLOUD_COPY,
    COLLECTIONS,
    DETECTORS,
    ArchiveError,
    ImageEntry,
    RemoteFile,
    ask,
    download,
)
from faintpath.focal_plane import CORNERS, DETECTOR_COUNT, directions, frames, pointings, shifts
from faintpath.image_index import EXPOSURE, NAME, STRANGE, ImageList, code, list_path
from faintpath.reader import BLOCK
from faintpath.square import SquareField

PUBLISHED = "https://github.com/DHBhensdadia/faintpath/releases/download/images/images.fits.gz"
"""The list that is compared with NASA's archive every week."""
RELEASES = tuple(sorted({name.split("_")[1] for name in COLLECTIONS}))
"""The data releases that NASA offers in its search."""
RETIRED = ("qr2",)
"""Older versions of the same images. NASA has withdrawn them, but they are still in the copy."""
FRESH = timedelta(days=8)
"""A list that is older than this is renewed before it is used."""
AGAIN = 86400
"""Seconds until we ask for a newer list again."""
TOGETHER = 64
"""Requests to the cloud copy at the same time."""
DIFFERENT = 0.5
"""An image that is farther off the map of the detectors than this many pixels gets its own shift."""
MOST_DIFFERENT = 0.1
"""If a larger share of the new images is so far off, the map itself is outdated."""
LARGEST_LOSS = 0.01
"""If a larger share of all images disappears, somebody must look at it first."""

type Key = tuple[str, int, int]
"""Period, number of the target and number of the exposure."""
type Contents = Mapping[Key, Mapping[int, tuple[str, int]]]
"""For each exposure and detector the folder of the image and the code for its content."""
type Say = Callable[[str], object]


@dataclass
class Report:
    """What an update has found."""

    new: int = 0
    exchanged: int = 0
    """Images with another content or another version than before."""
    withdrawn: int = 0
    different: int = 0
    """New images that differ from the map of the detectors."""
    unreadable: dict[str, str] = field(default_factory=dict)
    """Images that are left out, and why. The next update tries them again."""
    unknown: list[str] = field(default_factory=list)
    """Files with a name that we do not understand."""
    releases: list[str] = field(default_factory=list)
    """New data releases that this version of faintpath does not use."""

    def problems(self) -> list[str]:
        """Return everything that somebody should look at."""
        found = [f"{name} was left out: {reason}" for name, reason in self.unreadable.items()]
        found += [f"file with an unknown name: {name}" for name in self.unknown]
        found += [f"there is a new data release: {name}" for name in self.releases]
        if self.different > max(MOST_DIFFERENT * (self.new + self.exchanged), 100):
            found.append(f"{self.different} new images do not fit to the map of the detectors")
        return found


class Outline(NamedTuple):
    """Where and when an image was taken."""

    mjd: float
    """Start of the exposure, UTC."""
    corners: NDArray[np.float64]
    """Unit vectors to the four corners."""


def find_images(
    field: SquareField,
    *,
    detectors: Collection[int] = DETECTORS,
    first: float | None = None,
    last: float | None = None,
    say: Say = lambda _: None,
) -> list[ImageEntry]:
    """List the images that show a field, from our list or, if there is none, from NASA's search.

    The parameters are those of `ImageList.find`.
    """
    limits = {"detectors": detectors, "first": first, "last": last}
    listed = current(say)
    if listed is None:
        say("Asking NASA's image search instead.")
        return archive.find_images(field, **limits)
    return listed.entries(listed.find(field, **limits))


def current(say: Say = lambda _: None) -> ImageList | None:
    """Return the list on this computer. It is fetched if it is missing or old."""
    path = list_path()
    stored = None
    if path.exists():
        try:
            stored = ImageList.read(path)
        except ArchiveError as problem:
            say(str(problem))
    if stored:
        asked_long_ago = time.time() - path.stat().st_mtime > AGAIN
        if datetime.now(UTC) - _moment(stored.date) < FRESH or not asked_long_ago:
            return stored
    try:
        if stored:
            path.touch()
        return fetch(stored)
    except (ArchiveError, OSError) as problem:
        if stored:
            say(f"The list of images is from {stored.date[:10]}. No newer one: {problem}")
        else:
            say(f"The list of all images cannot be fetched: {problem}")
        return stored


def fetch(stored: ImageList | None = None) -> ImageList:
    """Download the published list, and keep it if it is not older than the stored one."""
    path = list_path()
    arrived = path.with_name(f"arrived-{os.getpid()}-{path.name}")
    try:
        download([PUBLISHED], arrived)
        found = ImageList.read(arrived)
        if stored and found.date < stored.date:
            return stored
        arrived.replace(path)
        return found
    finally:
        arrived.unlink(missing_ok=True)


def update(
    old: ImageList | None, *, allow_loss: bool = False, say: Say = lambda _: None
) -> tuple[ImageList, Report]:
    """Compare a list with NASA's cloud copy and return a complete one.

    Parameters
    ----------
    old
        The list so far. Without it, the beginning of every image is read, which takes hours.
    allow_loss
        Accept that many images have disappeared.
    say
        Gets short messages about the progress.
    """
    date = datetime.now(UTC).isoformat(timespec="seconds").removesuffix("+00:00")
    report = Report()
    say("Listing the images in the cloud copy")
    there = contents(report)
    before = {} if old is None else _contents_of(old)
    kept = [line for line, (key, images) in enumerate(before.items()) if there.get(key) == images]
    same = {key for key, images in before.items() if there.get(key) == images}
    touched = {key: images for key, images in there.items() if key not in same}
    for key in touched.keys() | (before.keys() - there.keys()):
        now, then = touched.get(key, {}), before.get(key, {})
        report.new += len(now.keys() - then.keys())
        report.withdrawn += len(then.keys() - now.keys())
        report.exchanged += sum(now[d] != then[d] for d in now.keys() & then.keys())
    say(f"Reading {sum(map(len, touched.values()))} images")
    fresh = listed(date, *_read(touched, report))
    report.different = len(fresh.strange)
    result = fresh if old is None else joined(old, kept, fresh)
    if old and not allow_loss and result.images < (1 - LARGEST_LOSS) * old.images:
        raise ArchiveError(f"only {result.images} of {old.images} images are left")
    return result, report


def contents(report: Report) -> Contents:
    """List all images in the cloud copy. If there are two versions of an image, take the newer."""
    top = _folders("")
    report.releases += [
        name
        for release in top
        if (name := release.strip("/")) not in RELEASES + RETIRED and _folders(f"{release}level2/")
    ]
    found: dict[Key, dict[int, tuple[str, int]]] = {}
    with ThreadPoolExecutor(TOGETHER) as pool:
        parts = [f"{release}/level2/" for release in RELEASES]
        for _ in ("periods", "versions", "detectors"):
            parts = [inner for folders in pool.map(_folders, parts) for inner in folders]
        for name, version in (file for files in pool.map(_files, parts) for file in files):
            p = NAME.fullmatch(name)
            if not p:
                report.unknown.append(name)
                continue
            images = found.setdefault((p["period"], int(p["number"]), int(p["pointing"])), {})
            detector, image = int(p["detector"]), (p["folder"], code(version))
            if detector not in images or _age(images[detector][0]) < _age(image[0]):
                images[detector] = image
    if not found:
        raise ArchiveError("the cloud copy lists no images")
    return found


def _age(folder: str) -> tuple[str, ...]:
    """Return something that is larger for a newer version, like l2b-v27-2026-261."""
    kind, *numbers = folder.rsplit("/", 1)[1].split("-")
    return *numbers, kind


def _pages(prefix: str, delimiter: str = "") -> Iterator[str]:
    """Yield the answers of the server for a folder. Each one lists up to 1000 names."""
    query = {"list-type": "2", "prefix": prefix, "delimiter": delimiter}
    while True:
        status, _, data = ask(CLOUD_COPY, fields=query)
        page = data.decode(errors="replace")
        if status != 200 or "</ListBucketResult>" not in page:
            raise ArchiveError(f"the cloud copy does not list {prefix}, status {status}")
        yield page
        if "<IsTruncated>true<" not in page:
            return
        query["continuation-token"] = _entry(page, "NextContinuationToken")


def _entry(text: str, name: str) -> str:
    found = re.search(f"<{name}>([^<]*)</{name}>", text)
    if not found:
        raise ArchiveError(f"the list of the cloud copy has no entry {name}")
    return html.unescape(found[1])


def _folders(prefix: str) -> list[str]:
    pages = _pages(prefix, "/")
    return [
        _entry(part, "Prefix")
        for page in pages
        for part in re.findall("<CommonPrefixes>.*?</CommonPrefixes>", page, re.DOTALL)
    ]


def _files(prefix: str) -> list[tuple[str, str]]:
    """Return the name and the version of every file in a folder."""
    found = []
    for page in _pages(prefix):
        parts = re.findall("<Contents>.*?</Contents>", page, re.DOTALL)
        if len(parts) != int(_entry(page, "KeyCount")):
            raise ArchiveError(f"the list of {prefix} in the cloud copy is not complete")
        found += [(_entry(part, "Key"), _entry(part, "ETag")) for part in parts]
    return found


def _contents_of(stored: ImageList) -> Contents:
    images = stored.exposures[["folder", "code"]].tolist()
    return {
        key: {
            detector: (stored.folders[folder], number)
            for detector, folder, number in zip(DETECTORS, folders, codes, strict=True)
            if folder >= 0
        }
        for key, (folders, codes) in zip(stored.names(), images, strict=True)
    }


def _read(there: Contents, report: Report) -> tuple[Contents, Mapping[Key, Mapping[int, Outline]]]:
    """Read the outlines of images. Those that cannot be read are left out."""
    wanted = [
        (key, d, folder) for key, images in there.items() for d, (folder, _) in images.items()
    ]
    outlines: dict[Key, dict[int, Outline]] = {}

    def read(image: tuple[Key, int, str]) -> Outline | str:
        try:
            return outline(_name(*image))
        except (ArchiveError, ValueError, KeyError) as problem:
            return str(problem) or repr(problem)

    with ThreadPoolExecutor(TOGETHER) as pool:
        for image, answer in zip(wanted, pool.map(read, wanted), strict=True):
            if isinstance(answer, str):
                report.unreadable[_name(*image)] = answer
            else:
                outlines.setdefault(image[0], {})[image[1]] = answer
    return {
        key: {d: image for d, image in there[key].items() if d in found}
        for key, found in outlines.items()
    }, outlines


def _name(key: Key, detector: int, folder: str) -> str:
    period, number, pointing = key
    version = folder.rsplit("/", 1)[1]
    target = f"{period}_{number:04d}_{pointing}D{detector}"
    return f"{folder}/{detector}/level2_{target}_spx_{version}.fits"


def outline(name: str) -> Outline:
    """Read from the beginning of an image where and when it was taken."""
    data = RemoteFile(CLOUD_COPY + name).read(0, 10 * BLOCK)
    begin = data.find(b"XTENSION= 'IMAGE")
    if not data.startswith(b"SIMPLE  =") or begin < 0:
        raise ArchiveError("it does not begin like an image")
    text = data[begin:].decode("ascii", "replace")
    cards = {}
    for place in range(0, len(text), 80):
        word = text[place : place + 8].rstrip()
        if word == "END":
            break
        cards[word] = text[place + 10 : place + 80].partition("/")[0].strip(" '")
    if (cards["EXTNAME"], cards["CTYPE1"], cards["CTYPE2"]) != (
        "IMAGE",
        "RA---TAN-SIP",
        "DEC--TAN-SIP",
    ) or float(cards.get("LONPOLE", 180)) != 180:
        raise ArchiveError("its sky map has an unknown form")
    # Mapping of Shupe et al. 2005 (SIP): powers of the distance from the reference pixel.
    column = CORNERS[:, 1] + 1 - float(cards["CRPIX1"])
    row = CORNERS[:, 0] + 1 - float(cards["CRPIX2"])
    bent = []
    for axis, straight in (("A", column), ("B", row)):
        total = straight.copy()
        for i in range(int(cards[f"{axis}_ORDER"]) + 1):
            for j in range(int(cards[f"{axis}_ORDER"]) + 1 - i):
                total += float(cards.get(f"{axis}_{i}_{j}", 0)) * column**i * row**j
        bent.append(total)
    turn = [[float(cards[f"PC{i}_{j}"]) for j in (1, 2)] for i in (1, 2)]
    steps = [[float(cards["CDELT1"])], [float(cards["CDELT2"])]]
    east, north = np.radians(steps * (np.array(turn) @ np.array(bent)))
    ra, dec = float(cards["CRVAL1"]), float(cards["CRVAL2"])
    middle = directions(np.array(ra), np.array(dec))
    side = directions(np.array(ra + 90), np.array(0.0))
    corners = middle + east[:, None] * side + north[:, None] * np.cross(middle, side)
    if not np.isfinite(corners).all():
        raise ArchiveError("its sky map is broken")
    corners /= np.linalg.norm(corners, axis=1, keepdims=True)
    return Outline(round(float(cards["MJD-BEG"]), 6), corners)


def listed(date: str, there: Contents, outlines: Mapping[Key, Mapping[int, Outline]]) -> ImageList:
    """Return a list of images with these contents and outlines."""
    keys = sorted(there)
    names = sorted({folder for images in there.values() for folder, _ in images.values()})
    numbers = {name: number for number, name in enumerate(names)}
    exposures = np.zeros(len(keys), EXPOSURE)
    exposures["folder"] = -1
    corners = np.full((len(keys), DETECTOR_COUNT, 4, 3), np.nan)
    for line, key in enumerate(keys):
        exposure, found = exposures[line], outlines[key]
        exposure["period"], exposure["number"], exposure["pointing"] = key
        exposure["mjd"] = min(image.mjd for image in found.values())
        for detector, (folder, number) in there[key].items():
            exposure["folder"][detector - 1] = numbers[folder]
            exposure["code"][detector - 1] = number
            corners[line, detector - 1] = found[detector].corners
    pointing = pointings(corners)
    exposures["ra"], exposures["dec"], exposures["roll"] = pointing
    off = shifts(corners, frames(*pointing))
    where = np.nonzero(np.nan_to_num(abs(off)).max(axis=(2, 3)) > DIFFERENT)
    strange = np.empty(len(where[0]), STRANGE)
    strange["exposure"], strange["detector"], strange["shift"] = where[0], where[1] + 1, off[where]
    return ImageList(date, tuple(names), exposures, strange)


def joined(old: ImageList, kept: Sequence[int], fresh: ImageList) -> ImageList:
    """Return some exposures of an old list together with all of a new one."""
    lines = np.array(kept, dtype=np.intp)
    parts = old.exposures[lines], fresh.exposures.copy()
    used = [
        {listed.folders[number] for number in np.unique(part["folder"]) if number >= 0}
        for listed, part in zip((old, fresh), parts, strict=True)
    ]
    names = sorted(used[0] | used[1])
    numbers = {name: number for number, name in enumerate(names)}
    for listed_folders, part in zip((old.folders, fresh.folders), parts, strict=True):
        table = [*(numbers.get(name, -1) for name in listed_folders), -1]
        part["folder"] = np.array(table)[part["folder"]]
    exposures = np.concatenate(parts)
    order = np.lexsort([exposures[name] for name in ("pointing", "number", "period")])
    # Tell the strange images where their exposures are now.
    place = np.empty(len(order), dtype=np.intp)
    place[order] = np.arange(len(order))
    where = np.full(len(old), -1)
    where[lines] = place[: len(lines)]
    strange = np.concatenate([old.strange, fresh.strange])
    strange["exposure"] = np.concatenate([where, place[len(lines) :]])[
        strange["exposure"] + np.repeat([0, len(old)], [len(old.strange), len(fresh.strange)])
    ]
    strange = strange[strange["exposure"] >= 0]
    strange = strange[np.lexsort([strange["detector"], strange["exposure"]])]
    return ImageList(fresh.date, tuple(names), exposures[order], strange)


def _moment(date: str) -> datetime:
    return datetime.fromisoformat(date).replace(tzinfo=UTC)
