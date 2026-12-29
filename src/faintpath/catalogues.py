"""Compare measured stars with what other telescopes say about them.

2MASS and WISE measured the whole sky in infrared bands that lie inside the range of SPHEREx, and
the spectra of Gaia give two bands of red light. A band is much wider than a pixel of SPHEREx is
sensitive to. So the measurements of a star at many wavelengths are first joined to a spectrum, and
then added up with the real sensitivity of the band.
"""

import csv
import io
from collections.abc import Collection, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from importlib.resources import files
from queue import Empty, SimpleQueue
from threading import Thread

import numpy as np
from numpy.typing import NDArray

from faintpath.archive import ArchiveError, ask

IRSA = "https://irsa.ipac.caltech.edu/TAP/sync"
ESA = "https://gea.esac.esa.int/tap-server/tap/sync"

SMOOTH = 0.012
"""Width of the running line through a spectrum, as a share of the wavelength (1 sigma)."""
GAP = 0.02
"""Largest distance to a measurement, as a share of the wavelength."""
LEAST_COVERED = 0.97
"""Share of a band that the measurements must cover."""
SOON, PATIENCE = 8.0, 45.0
"""Seconds of silence after which another archive is asked too, and after which nobody waits any
more."""
SAME = 2.5
"""Largest distance in arcseconds between a star and its entry in a catalogue."""


@dataclass(frozen=True)
class Catalogue:
    """A list of stars in an archive."""

    name: str
    address: str
    query: str
    """Asks for right ascension, declination and the magnitudes, inside a circle."""
    year: float
    """When the stars were at these places."""
    copy: tuple[str, str] | None = None
    """Address and query of another archive that has the same list."""


MASS = Catalogue(
    "2MASS",
    IRSA,
    "SELECT ra, dec, j_m, h_m, k_m FROM fp_psc WHERE "
    "CONTAINS(POINT('ICRS', ra, dec), {circle}) = 1 AND j_m < 16",
    1999.5,
    (
        ESA,
        (
            "SELECT ra, dec, j_m, h_m, ks_m FROM gaiadr1.tmass_original_valid WHERE "
            "CONTAINS(POINT('ICRS', ra, dec), {circle}) = 1 AND j_m < 16"
        ),
    ),
)
WISE = Catalogue(
    "WISE",
    IRSA,
    "SELECT ra, dec, w1mpro FROM allwise_p3as_psd WHERE "
    "CONTAINS(POINT('ICRS', ra, dec), {circle}) = 1 AND w1mpro < 15",
    2010.5,
    (
        ESA,
        (
            "SELECT ra, dec, w1mpro FROM gaiadr1.allwise_original_valid WHERE "
            "CONTAINS(POINT('ICRS', ra, dec), {circle}) = 1 AND w1mpro < 15"
        ),
    ),
)
GAIA = Catalogue(
    "Gaia",
    ESA,
    "SELECT g.ra, g.dec, s.z_sdss_mag, s.y_ps1_mag FROM gaiadr3.gaia_source AS g "
    "JOIN gaiadr3.synthetic_photometry_gspc AS s ON g.source_id = s.source_id WHERE "
    "CONTAINS(POINT('ICRS', g.ra, g.dec), {circle}) = 1",
    2016.0,
)


@dataclass(frozen=True)
class Band:
    """A range of wavelengths in which a catalogue gives brightness."""

    name: str
    catalogue: Catalogue
    column: int
    """Place of the magnitude in the answer of the catalogue."""
    zero: float
    """Light of a star of magnitude 0 in µJy, as published."""
    scale: float
    """What the standard stars of the Hubble telescope make of it: their light in this band,
    calculated from their spectra, divided by the light in the catalogue. Our own measurements are
    on this scale too. Known within 0.1 % for Gaia and within 1 % for the others."""
    detectors: tuple[int, ...]
    """Detectors of SPHEREx that see this band."""


BANDS = (
    Band("z", GAIA, 2, 3631e6, 0.971, (1,)),
    Band("y", GAIA, 3, 3631e6, 0.989, (1,)),
    Band("J", MASS, 2, 1594e6, 0.978, (1, 2)),
    Band("H", MASS, 3, 1024e6, 0.999, (2, 3)),
    Band("Ks", MASS, 4, 666.8e6, 0.996, (3,)),
    Band("W1", WISE, 2, 309.54e6, 0.973, (4,)),
)


def sensitivity(band: Band) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return wavelengths in µm and how sensitive the band is there."""
    lines = csv.DictReader((files("faintpath") / "bands.csv").read_text().splitlines())
    curve = [
        (float(k["wavelength"]), float(k["response"])) for k in lines if k["band"] == band.name
    ]
    wavelength, response = np.array(curve).T
    return wavelength, response


def in_band(
    band: Band,
    wavelength: NDArray[np.float64],
    brightness: NDArray[np.float64],
    error: NDArray[np.float64],
) -> tuple[float, float]:
    """Return the brightness of a star in a band, and its error, from measurements in µJy.

    Both are NaN when the measurements leave a part of the band open.
    """
    places, response = sensitivity(band)
    known = np.isfinite(brightness)
    wavelength, brightness, error = wavelength[known], brightness[known], error[known]
    weight = np.zeros((len(places), len(wavelength)))
    for k, place in enumerate(places):
        away = wavelength - place
        near = np.exp(-0.5 * (away / (SMOOTH * place)) ** 2) / error**2
        if not len(away) or np.abs(away).min() > GAP * place:
            continue
        # A straight line through the points nearby. Its value here is a weighted sum of them.
        one, first, second = near.sum(), near @ away, near @ away**2
        size = one * second - first**2
        weight[k] = (
            near * (second - first * away) / size if size > 1e-6 * one * second else near / one
        )
    covered = weight.any(axis=1)
    share = response / places  # a detector counts photons, and one of short waves has more energy
    if share[covered].sum() < LEAST_COVERED * share.sum():
        return np.nan, np.nan
    each = (share * covered) @ weight / share[covered].sum()
    return float(each @ brightness), float(np.sqrt(each**2 @ error**2))


def known_brightness(
    ra: NDArray[np.float64], dec: NDArray[np.float64], bands: Collection[Band] = BANDS
) -> tuple[Mapping[str, NDArray[np.float64]], dict[str, str]]:
    """Return the brightness of stars in µJy by band, and why some catalogues are missing.

    A star without a clear entry in a catalogue has NaN there.

    Parameters
    ----------
    ra, dec
        Places of the stars in degrees. They must be close together in the sky.
    bands
        The bands that are needed.
    """
    middle = float(np.degrees(np.angle(np.mean(np.exp(1j * np.radians(ra)))))), float(np.mean(dec))
    east = ((ra - middle[0] + 180) % 360 - 180) * np.cos(np.radians(middle[1]))
    north = dec - middle[1]
    radius = float(np.hypot(east, north).max()) + 0.01
    circle = f"CIRCLE('ICRS', {middle[0] % 360:.6f}, {middle[1]:.6f}, {radius:.6f})"
    catalogues = list(dict.fromkeys(band.catalogue for band in bands))
    with ThreadPoolExecutor() as pool:
        lists = pool.map(lambda catalogue: _entries(catalogue, circle), catalogues)
        answers = dict(zip(catalogues, lists, strict=True))
    found, missing = {}, {}
    for band in bands:
        entries = answers[band.catalogue]
        if isinstance(entries, ArchiveError):
            missing[band.catalogue.name] = str(entries)
            continue
        if not len(entries):
            found[band.name] = np.full(len(ra), np.nan)
            continue
        away = np.hypot(
            ((entries[:, 0] - middle[0] + 180) % 360 - 180) * np.cos(np.radians(middle[1]))
            - east[:, None],
            entries[:, 1] - middle[1] - north[:, None],
        )
        near = away * 3600 < SAME
        single = near.sum(axis=1) == 1
        magnitude = np.where(single, entries[near.argmax(axis=1), band.column], np.nan)
        found[band.name] = band.scale * band.zero * 10 ** (-0.4 * magnitude)
    return found, missing


def _entries(catalogue: Catalogue, circle: str) -> NDArray[np.float64] | ArchiveError:
    """Return the stars of a catalogue inside a circle, or the reason why there are none.

    An archive can be slow for hours. So after a short silence, another one that has the same list
    is asked too, and the first good answer counts.
    """
    main = catalogue.address, catalogue.query
    ways = (main, catalogue.copy) * 2 if catalogue.copy else (main, main)
    answers: SimpleQueue[NDArray[np.float64] | ArchiveError] = SimpleQueue()
    found: NDArray[np.float64] | ArchiveError = ArchiveError(f"{catalogue.name} did not answer")
    waiting = 0

    def question(address: str, query: str) -> None:
        answers.put(_answer(catalogue.name, address, query))

    for number, (address, query) in enumerate(ways, 1):
        # Nobody waits for these threads when the program ends.
        Thread(target=question, args=(address, query.format(circle=circle)), daemon=True).start()
        waiting += 1
        last = number == len(ways)
        while waiting:
            try:
                found = answers.get(timeout=SOON if catalogue.copy and not last else PATIENCE)
            except Empty:
                break
            waiting -= 1
            if not isinstance(found, ArchiveError):
                return found
            if not last:
                break
    return found


def _answer(name: str, address: str, query: str) -> NDArray[np.float64] | ArchiveError:
    """Return the stars that one archive lists, or the reason why there are none."""
    question = {"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": query}
    try:
        status, _, data = ask(address, fields=question, patience=PATIENCE, repeat=1)
        text = data.decode(errors="replace")
        head, *lines = [*csv.reader(io.StringIO(text))] or [[]]
        if status != 200 or head[:1] != ["ra"] or not text.endswith("\n"):
            why = "the archive is busy" if text.lstrip().startswith("<") else repr(text[:200])
            raise ArchiveError(f"{name} failed with status {status}: {why}")
        values = [[float(v) if v not in ("", "null") else np.nan for v in line] for line in lines]
        return np.array(values, float).reshape(len(lines), len(head))
    except ValueError as problem:
        return ArchiveError(f"{name} sent a damaged list: {problem}")
    except ArchiveError as problem:
        return problem
