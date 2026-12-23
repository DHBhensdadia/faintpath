import re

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

    def ask(self, _: str, *, fields: dict[str, str], **__: object) -> tuple[int, dict, bytes]:
        query = fields["QUERY"]
        self.queries.append(query)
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


@pytest.mark.network
def test_real_catalogues_know_a_standard_star():
    """P330E has J = 11.77, H = 11.45 and Ks = 11.43 in 2MASS."""
    found, missing = known_brightness(np.array([247.8909]), np.array([30.1462]), BANDS[2:])

    assert not missing
    known = [found[name][0] for name in ("J", "H", "Ks")]
    assert known == pytest.approx([30480, 26870, 17830], rel=0.03)
