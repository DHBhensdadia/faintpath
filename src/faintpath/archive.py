"""Find SPHEREx images in NASA's archive, and read parts of its files.

Every file exists twice: in a public cloud copy, which is fast, and on NASA's own server.
"""

import csv
import io
import math
import os
import re
import ssl
from collections.abc import Collection, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import NamedTemporaryFile

import certifi
import urllib3

from faintpath.square import SquareField

CLOUD_COPY = "https://nasa-irsa-spherex.s3.us-east-1.amazonaws.com/"
NASA_SERVER = "https://irsa.ipac.caltech.edu/ibe/data/spherex/"
IMAGE_SEARCH = "https://irsa.ipac.caltech.edu/SIA"
COLLECTIONS = ("spherex_dr1", "spherex_dr1_deep", "spherex_qr3", "spherex_qr3_deep")
"""The first data release and the weekly images after it. Most images near the poles of the
ecliptic, which SPHEREx sees on every orbit, are listed only in the deep collections."""
DETECTORS = (1, 2, 3, 4, 5, 6)

POINT_DISTANCE = 900.0
"""Largest distance in arcseconds between two points for which we ask the image search."""
QUESTIONS = 16
"""Questions to the image search at the same time."""

RETRIES = urllib3.Retry(
    backoff_factor=0.5,
    backoff_jitter=0.5,
    backoff_max=5,
    status_forcelist=(429, 500, 502, 503, 504),
    raise_on_status=False,
    respect_retry_after_header=False,  # it could ask us to wait for hours
)


def _trusted_servers() -> ssl.SSLContext:
    """Trust the certificates that this computer trusts, and those in the list of Mozilla.

    The list of macOS does not know the company that signs the certificates of NASA's archive.
    """
    context = ssl.create_default_context()
    context.load_verify_locations(certifi.where())
    return context


_http = urllib3.PoolManager(maxsize=64, ssl_context=_trusted_servers())


class ArchiveError(RuntimeError):
    """An archive did not answer as expected."""


def data_folder() -> Path:
    """Return the folder for downloaded files. The variable FAINTPATH_DATA can change it."""
    return Path(os.environ.get("FAINTPATH_DATA") or Path.home() / ".cache" / "faintpath")


@dataclass(frozen=True, order=True)
class ImageEntry:
    """One image in the archive."""

    mjd: float
    """Start of the exposure, UTC."""
    detector: int
    name: str
    """Path in the cloud copy."""
    code: int | None = field(default=None, compare=False)
    """A code for the content of the file, if it is known (see `faintpath.image_index.code`)."""


def find_images(
    field: SquareField,
    *,
    detectors: Collection[int] = DETECTORS,
    first: float | None = None,
    last: float | None = None,
) -> list[ImageEntry]:
    """List the images that show a field or a part of it, in the order in which they were taken.

    We ask for a grid of points, because NASA's service needs up to a minute for an area. An
    image can be missing if it shows only a small corner between these points.

    Parameters
    ----------
    field
        The area of the sky.
    detectors
        Numbers of the detectors. Each one covers its own range of wavelengths.
    first, last
        Start and end of a time range, MJD.
    """
    query = {"RESPONSEFORMAT": "CSV"}
    if first is not None or last is not None:
        query["TIME"] = f"{'-Inf' if first is None else first} {'+Inf' if last is None else last}"
    steps = max(3, math.ceil(field.size / POINT_DISTANCE) + 1) if field.size else 1
    points = [
        f"circle {ra % 360:.6f} {dec:.6f} 0.001" for ra, dec in zip(*field.grid(steps), strict=True)
    ]
    queries = [{**query, "POS": p, "COLLECTION": c} for c in COLLECTIONS for p in points]
    with ThreadPoolExecutor(QUESTIONS) as pool:
        lists = pool.map(_entries, queries)
        found = {entry.name: entry for entries in lists for entry in entries}
    return sorted(entry for entry in found.values() if entry.detector in detectors)


def _entries(query: dict[str, str]) -> list[ImageEntry]:
    status, _, data = ask(IMAGE_SEARCH, fields=query)
    text = data.decode(errors="replace")
    lines = csv.DictReader(io.StringIO(text))
    if status != 200 or not {"access_url", "t_min"} <= set(lines.fieldnames or ()):
        raise ArchiveError(f"the image search failed with status {status}: {text[:200]}")
    entries = []
    for line in lines:
        name = (line["access_url"] or "").partition("/ibe/data/spherex/")[2]
        detector = re.search(r"_\dD([1-6])_", name)
        if not detector or not name.endswith(".fits"):
            raise ArchiveError(f"unknown kind of image: {line['access_url']}")
        entries.append(ImageEntry(float(line["t_min"]), int(detector[1]), name))
    return entries


def ask(
    url: str,
    *,
    fields: Mapping[str, str] | None = None,
    headers: Mapping[str, str] | None = None,
    patience: float = 30,
    repeat: int = 4,
    refused: int = 0,
) -> tuple[int, urllib3.HTTPHeaderDict, bytes]:
    """Send a request. It is repeated when the connection breaks or the server is busy.

    Parameters
    ----------
    url, fields, headers
        The request.
    patience
        Longest silence of the server in seconds.
    repeat
        How often it is repeated.
    refused
        How often it is repeated if the server itself answers that it is busy. This can be more
        than `repeat`, because such an answer comes at once.
    """
    limit = urllib3.Timeout(connect=10, read=patience)
    most = max(repeat, refused)
    retries = RETRIES.new(total=most, connect=repeat, read=repeat, other=repeat, status=most)
    try:
        answer = _http.request(
            "GET", url, fields=fields, headers=headers, timeout=limit, retries=retries
        )
    except urllib3.exceptions.HTTPError as problem:
        raise ArchiveError(f"no connection to {url}: {problem}") from problem
    return answer.status, answer.headers, answer.data


SILENCE = 10.0
"""Seconds without any data after which a part of an image is asked for again. One connection in a
thousand falls silent, and the whole field has to wait for it."""


class RemoteFile:
    """A file in one of the two copies, read piece by piece.

    Every answer is checked: it must be the part we asked for, complete, and from the same
    version of the file as all parts before.
    """

    def __init__(self, url: str) -> None:
        self.url = url
        self.version = ""
        """Code of the server for this version of the file."""
        self.size = 0
        """Length of the complete file, known after the first request."""

    def read(self, start: int, size: int) -> bytes:
        """Return a part of the file."""
        wanted = {"Range": f"bytes={start}-{start + size - 1}"}
        if self.version:
            wanted["If-Match"] = self.version
        status, headers, data = ask(self.url, headers=wanted, patience=SILENCE)
        if status == 412:
            raise ArchiveError(f"{self.url} was exchanged while we read it")
        if status != 206:
            raise ArchiveError(f"status {status} for {self.url}")
        place = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", headers.get("Content-Range", ""))
        if not place or (int(place[1]), int(place[2])) != (start, start + size - 1):
            raise ArchiveError(f"{self.url} ends too early, or the server sent another part of it")
        if len(data) != size:
            raise ArchiveError(f"incomplete answer for {self.url}")
        version, total = headers.get("ETag", ""), int(place[3])
        if self.size and (version, total) != (self.version, self.size):
            raise ArchiveError(f"{self.url} was exchanged while we read it")
        self.version, self.size = version, total
        return data


def download(urls: Sequence[str], path: Path) -> None:
    """Store a complete file, from the first of several addresses that works."""
    problems = []
    for url in urls:
        try:
            status, headers, data = ask(url)
        except ArchiveError as problem:
            problems.append(str(problem))
            continue
        if status == 200 and data and len(data) == int(headers.get("Content-Length", -1)):
            path.parent.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(dir=path.parent, delete=False) as unfinished:
                unfinished.write(data)
            Path(unfinished.name).replace(path)
            return
        problems.append(f"status {status} for {url}")
    raise ArchiveError("; ".join(problems))
