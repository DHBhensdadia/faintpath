import re
import time
from dataclasses import replace
from threading import Event
from typing import Any

import numpy as np
import pytest

from faintpath import catalogues as module
from faintpath.archive import ArchiveError
from faintpath.catalogues import BANDS, in_band, known_brightness, sensitivity

BY_NAME = {band.name: band for band in BANDS}
MIDDLES = {"z": 0.89, "y": 0.96, "J": 1.235, "H": 1.65, "Ks": 2.16, "W1": 3.37}
"""Usual wavelengths of the bands in µm."""


@pytest.mark.parametrize("name", MIDDLES)
def test_bands_are_where_astronomers_expect_them(name: str):
    wavelength, response = sensitivity(BY_NAME[name])

    middle = np.trapezoid(response, wavelength) / np.trapezoid(response / wavelength, wavelength)
    assert middle == pytest.approx(MIDDLES[name], rel=0.02)
    assert response.max() == 1


@pytest.mark.parametrize("name", MIDDLES)
def test_a_star_like_the_sun_has_the_brightness_of_its_spectrum(name: str):
    band = BY_NAME[name]
    rng = np.random.default_rng(5)
    places, response = sensitivity(band)
    waves = rng.uniform(places[0] * 0.98, places[-1] * 1.02, 70)

    def spectrum(wave: np.ndarray) -> np.ndarray:
        heat = 14387.8 / 5772 / wave
        return 1e4 / wave**3 / np.expm1(heat)

    measured, error = in_band(band, waves, spectrum(waves), 0.02 * spectrum(waves))

    share = response / places
    assert measured == pytest.approx(np.sum(share * spectrum(places)) / share.sum(), rel=0.004)
    assert 0.001 < error / measured < 0.01


def test_error_of_a_band_is_the_scatter_of_repeated_measurements():
    rng = np.random.default_rng(6)
    waves = np.linspace(1.05, 1.45, 40)
    error = np.where(waves < 1.25, 2.0, 6.0)

    results = np.array(
        [in_band(BY_NAME["J"], waves, rng.normal(100, error), error) for _ in range(500)]
    )

    assert results[:, 0].mean() == pytest.approx(100, abs=0.15)
    assert results[:, 0].std() == pytest.approx(results[0, 1], rel=0.1)


def test_a_band_with_a_gap_has_no_brightness():
    waves = np.linspace(1.05, 1.45, 60)
    brightness = np.where((waves > 1.2) & (waves < 1.3), np.nan, 100.0)

    assert np.isnan(in_band(BY_NAME["J"], waves, brightness, np.ones(60))).all()
    assert np.isnan(in_band(BY_NAME["J"], waves[:0], waves[:0], waves[:0])).all()


class Archives:
    """Stands in for the archives. It has the same stars in all catalogues."""

    def __init__(self) -> None:
        self.stars = "359.9999,10.0,10,11,12\n0.0050,10.0,,,\n0.0100,10.0,9,9,9\n0.0104,10.0,9,9,9"
        self.broken: dict[str, tuple[int, str]] = {}
        self.queries: list[str] = []
        self.closed: set[str] = set()
        """Addresses that do not answer."""
        self.asked: list[str] = []

    def ask(self, address: str, *, fields: dict[str, str], **__: object) -> tuple[int, dict, bytes]:
        query = fields["QUERY"]
        self.queries.append(query)
        self.asked.append(address)
        if address in self.closed:
            raise ArchiveError("no connection")
        columns = len(query.partition(" FROM ")[0].split(","))
        for part, answer in self.broken.items():
            if part in query:
                if not answer[0]:
                    raise ArchiveError(answer[1])
                return answer[0], {}, answer[1].encode()
        lines = ["ra,dec,a,b,c", *self.stars.splitlines()]
        text = "\n".join(",".join(line.split(",")[:columns]) for line in lines) + "\n"
        return 200, {}, text.encode()


@pytest.fixture
def archives(monkeypatch: pytest.MonkeyPatch) -> Archives:
    archives = Archives()
    monkeypatch.setattr(module, "ask", archives.ask)
    return archives


PLACES = np.array([0.0, 0.0050, 0.0102, 0.02]), np.full(4, 10.0)


def test_stars_are_found_in_all_catalogues(archives: Archives):
    found, missing = known_brightness(*PLACES)

    assert not missing
    assert list(found) == ["z", "y", "J", "H", "Ks", "W1"]
    np.testing.assert_allclose(found["J"], [0.978 * 1594e6 * 1e-4, *3 * [np.nan]])
    np.testing.assert_allclose(found["Ks"][0], 0.996 * 666.8e6 * 10**-4.8)
    np.testing.assert_allclose(found["y"][0], 0.989 * 3631e6 * 10**-4.4)
    ((ra, dec, radius),) = {
        tuple(map(float, re.findall(r"CIRCLE\('ICRS', ([\d.]+), ([\d.]+), ([\d.]+)\)", q)[0]))
        for q in archives.queries
    }
    assert (ra, dec) == pytest.approx((0.0088, 10), abs=1e-3)
    assert 0.02 < radius < 0.03


@pytest.mark.parametrize(
    ("answer", "reason"),
    [
        ((0, "no connection"), "no connection"),
        ((503, "busy"), "503"),
        ((200, "ra\nx\n"), "damaged"),
    ],
)
def test_a_missing_catalogue_does_not_stop_the_others(
    archives: Archives, answer: tuple[int, str], reason: str
):
    archives.broken["gaiadr3"] = answer

    found, missing = known_brightness(*PLACES)

    assert list(found) == ["J", "H", "Ks", "W1"]
    assert reason in missing["Gaia"]


def test_another_archive_is_asked_if_the_first_one_is_silent(archives: Archives):
    bands = [BY_NAME["J"], BY_NAME["W1"]]
    main = {band.catalogue.address for band in bands}
    archives.closed = set(main)

    found, missing = known_brightness(*PLACES, bands)

    assert not missing
    assert np.isfinite(found["J"][0])
    assert np.isfinite(found["W1"][0])
    others = [address for address in archives.asked if address not in main]
    assert len(others) == 2
    assert all("gaiadr1" in query for query in archives.queries if "original_valid" in query)

    archives.closed = set(archives.asked)
    archives.asked.clear()
    assert set(known_brightness(*PLACES, bands)[1]) == {"2MASS", "WISE"}
    assert len(archives.asked) == 2 * 4  # each of the two archives is asked twice


def test_an_archive_that_is_slow_does_not_stop_the_answer(
    archives: Archives, monkeypatch: pytest.MonkeyPatch
):
    band, started = BY_NAME["J"], time.monotonic()
    monkeypatch.setattr(module, "SOON", 0.05)
    never = Event()

    def slow(address: str, **more: Any) -> tuple[int, dict, bytes]:
        if address == band.catalogue.address:
            never.wait(20)
        return archives.ask(address, **more)

    monkeypatch.setattr(module, "ask", slow)

    found, missing = known_brightness(*PLACES, [band])

    never.set()
    assert not missing
    assert np.isfinite(found["J"][0])
    assert time.monotonic() - started < 10


def test_nobody_waits_forever(archives: Archives, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(module, "SOON", 0.02)
    monkeypatch.setattr(module, "PATIENCE", 0.05)
    never = Event()
    monkeypatch.setattr(module, "ask", lambda *_, **__: (never.wait(20), {}, b""))

    found, missing = known_brightness(*PLACES)

    never.set()
    assert not found
    assert missing == {name: f"{name} did not answer" for name in ("Gaia", "2MASS", "WISE")}
    assert not archives.asked


def test_a_place_without_any_star(archives: Archives):
    archives.stars = ""

    found, missing = known_brightness(*PLACES)

    assert not missing
    assert all(np.isnan(light).all() for light in found.values())


def test_the_page_of_a_busy_archive_is_not_shown(archives: Archives):
    archives.broken["gaiadr3"] = 503, "<html><h2>Service Unavailable</h2>"

    _, missing = known_brightness(*PLACES)

    assert missing["Gaia"] == "Gaia failed with status 503: the archive is busy"


@pytest.mark.network
@pytest.mark.parametrize("name", ["J", "W1"])
def test_both_archives_have_the_same_stars(name: str):
    band = BY_NAME[name]
    assert band.catalogue.copy
    address, query = band.catalogue.copy
    copied = replace(band, catalogue=replace(band.catalogue, address=address, query=query))
    place = np.array([247.8909]), np.array([30.1462])

    first, second = (known_brightness(*place, [one])[0][name] for one in (band, copied))

    assert first[0] == pytest.approx(second[0], rel=1e-3)


@pytest.mark.network
def test_real_catalogues_know_a_standard_star():
    """P330E has J = 11.77, H = 11.45 and Ks = 11.43 in 2MASS."""
    found, missing = known_brightness(np.array([247.8909]), np.array([30.1462]), BANDS[2:])

    assert not missing
    known = [found[name][0] for name in ("J", "H", "Ks")]
    assert known == pytest.approx([30480, 26870, 17830], rel=0.03)
