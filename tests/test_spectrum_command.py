import re
from dataclasses import replace
from pathlib import Path
from typing import Any
from xml.etree import ElementTree

import numpy as np
import pytest
from artificial_sky import FIELD, PIXEL, TIMES, Sky, offer, place
from astropy.io import fits
from astropy.table import Table
from test_spectrum import Curve, dwarf, flat, measured, star
from test_target import world

from faintpath import spectrum_command as module
from faintpath.apart import Measurements
from faintpath.archive import ArchiveError
from faintpath.catalogues import Band
from faintpath.cli import main
from faintpath.gather import Gathered
from faintpath.options import Found
from faintpath.spectrum import CHANNELS, RANGES, centres
from faintpath.spectrum_command import Result
from faintpath.stars import Stars
from faintpath.strip import NearLight
from faintpath.target import Target

pytestmark = pytest.mark.usefixtures("artificial")

UNIT = PIXEL**2 * 23.504
SKY = Sky.empty().add(0, 0, 20).add(5, 6, 8).add(-7, 3, 4)
"""The object, and two neighbours."""
WHERE = [str(value) for value in place(0, 0)]
NEAR = NearLight(*(np.zeros(0, int if k == 1 else float) for k in range(6)))
YEARS: list[tuple[str, float]] = []


def catalogues(
    ra: np.ndarray, dec: np.ndarray, bands: list[Band]
) -> tuple[dict[str, np.ndarray], dict[str, str]]:
    """Stand in for the catalogues: every star has 900 µJy, and WISE is closed."""
    YEARS.append((bands[0].catalogue.name, float(dec[0])))
    if bands[0].catalogue.name == "WISE":
        return {}, {"WISE": "it is closed"}
    return {band.name: np.full(len(ra), 900.0) for band in bands}, {}


@pytest.fixture(autouse=True)
def known(monkeypatch: pytest.MonkeyPatch) -> None:
    YEARS.clear()
    monkeypatch.setattr(module, "known_brightness", catalogues)


def target(kind: str = "star", name: str = "Test star", motion: float = 0) -> Target:
    zero = np.zeros(1)
    body = replace(SKY.stars()[:1], motion_east=zero, motion_north=zero + motion, epoch=zero + 2016)
    return Target(name, kind, "a test", body)


def result(
    curve: Curve = flat, about: Target | None = None, more: dict[str, Any] | None = None, **how: Any
) -> Result:
    """Return the result for an object with a known spectrum."""
    seen = measured(curve, **how)
    gathered = Gathered(seen, len(seen), None, 0.0, None, None, 0, NEAR, {}, None)
    limits = {"detectors": (1, 2, 3, 4, 5, 6), "first": None, "last": None}
    aim = about or target()
    found = Found(aim, FIELD, [], [], np.arange(1), 1, 2, stays=True, limits=limits)
    return Result.of(found, replace(gathered, **(more or {})))


def test_a_star_from_its_images_to_the_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    offer(monkeypatch, SKY, SKY.images(noise=0.2))
    file, picture = tmp_path / "star.fits", tmp_path / "star.svg"

    code = main(["spectrum", *WHERE, "--save", str(file), "--picture", str(picture)])

    text = capsys.readouterr().out
    assert code == 0
    assert "22 measurements from 2 visits, 2023-02-21 to 2023-09-06." in text
    (light, error) = re.findall(r"D1 +0\.75 to 1\.10 µm +22  ([\d,]+) ± (\d+)", text)[0]
    assert float(light.replace(",", "")) == pytest.approx(20 * UNIT, rel=0.01)
    assert 0 < float(error) < 0.02 * 20 * UNIT
    assert "The visits do not differ clearly." in text
    assert "Nothing can be said about molecules: not measured at all these wavelengths." in text
    assert "the star that is meant is Gaia 0, 0.0 arcseconds beside this position." in text
    with fits.open(file) as layers:
        assert layers[0].header["GAIA"] == "0"
        assert layers[0].header["SCALERR"] == 0.03
        spectrum, every = Table(layers["SPECTRUM"].data), Table(layers["MEASUREMENTS"].data)
        assert len(spectrum) == 6 * CHANNELS
        np.testing.assert_allclose(spectrum["WAVELENGTH"], centres())
        seen = np.isfinite(spectrum["LIGHT"])
        assert 5 < seen.sum() < CHANNELS
        np.testing.assert_allclose(spectrum["LIGHT"][seen], 20 * UNIT, rtol=0.02)
        matrix = layers["COVARIANCE"].data
        np.testing.assert_allclose(
            np.sqrt(np.diag(matrix))[seen], spectrum["ERROR"][seen], rtol=1e-3
        )
        assert np.isnan(matrix[~seen]).all()
        np.testing.assert_allclose(every["MJD"], TIMES)
        assert every["USED"].all()
        assert len(Table(layers["MOLECULES"].data)) == 9
    drawing = ElementTree.fromstring(picture.read_text(encoding="utf-8"))  # noqa: S314
    assert len(list(drawing.iter("{http://www.w3.org/2000/svg}image"))) == 6


@pytest.mark.parametrize(("stars", "told"), [(100, False), (1113, True)])
def test_in_a_crowd_the_errors_can_be_too_small(stars: int, *, told: bool):
    found = result(more={"crowd": stars})

    notes = "\n".join(found.notes())
    assert ("1,113 known stars are closer than 50 arcseconds" in notes) == told
    assert ("Very crowded place" in found.drawing()) == told
    assert found.to_fits()[0].header["CROWD"] == stars


def test_one_visit_only(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]):
    offer(monkeypatch, SKY, SKY.images(noise=0.2))

    assert main(["spectrum", *WHERE, "--visit", "2"]) == 0

    text = capsys.readouterr().out
    assert "14 measurements from 1 visit, 2023-08-24 to 2023-09-06." in text
    assert "Only one visit, so it is not known whether the object changes over months." in text

    # The spectrum is complete without the comparison.
    monkeypatch.setattr(module, "_compared", lambda *_: ([], {"Gaia": "it is closed"}))
    assert main(["spectrum", *WHERE, "--visit", "2"]) == 0
    assert "Note: no comparison with Gaia: it is closed" in capsys.readouterr().out

    assert main(["spectrum", *WHERE, "--visit", "3"]) == 2
    assert "There are 2 visits." in capsys.readouterr().err


def test_nothing_is_there(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]):
    offer(monkeypatch, SKY, SKY.images(TIMES[:8]))

    assert main(["spectrum", *map(str, place(-6, -7))]) == 0
    text = capsys.readouterr().out
    assert re.search(r"D1 .* not seen, below \d+\n", text)
    assert "Nothing is seen in these images. The limits above are the result." in text
    assert "molecule" not in text

    assert main(["spectrum", *WHERE, "--visit", "2"]) == 2
    assert "There is only 1 visit." in capsys.readouterr().err

    offer(monkeypatch, SKY, [])
    assert main(["spectrum", *WHERE]) == 0
    assert "No image shows this object." in capsys.readouterr().out


def test_a_star_that_is_too_bright(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    blind = []
    for k, piece in enumerate(SKY.images()):
        image = piece.exposure.image.copy()
        if k:
            image[30:51, 30:51] = np.nan
        blind.append(replace(piece, exposure=replace(piece.exposure, image=image)))
    offer(monkeypatch, SKY, blind)

    assert main(["spectrum", *WHERE]) == 1

    assert "of 22 images show" in (told := capsys.readouterr().err)
    assert "It is too bright for SPHEREx, or it lies at an edge." in told


def test_images_that_are_missing(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    pieces = SKY.images(noise=0.2)
    offer(monkeypatch, SKY, pieces, {pieces[2].exposure.name: "damaged"})

    assert main(["spectrum", *WHERE]) == 1
    assert "Note: images that could not be loaded: 1. Try again later." in capsys.readouterr().out

    offer(monkeypatch, SKY, pieces, {piece.exposure.name: "damaged" for piece in pieces})
    assert main(["spectrum", *WHERE]) == 1
    assert "None of the images could be used." in capsys.readouterr().err


def test_a_brown_dwarf():
    found = result(dwarf, target("cold dwarf"))

    text = found.report()
    assert len(found.averages) == len(RANGES)
    for average in found.averages:
        middle = centres()[(average.detector - 1) * CHANNELS :][:CHANNELS]
        assert average.light == pytest.approx(dwarf(middle).mean(), rel=0.02)
        assert average.images == 50
    assert re.search(r"  water +1\.40 µm   (7|8)\d% ± \d%\n", text)
    assert re.search(r"  water +1\.14 µm   nothing clear, below \d%\n", text)
    assert re.search(r"No sure change from image to image\. A typical one is below \d\.\d%\.", text)
    assert "J, Ks and W1 of the catalogues can differ" in text
    assert "no comparison with WISE: it is closed" in text
    assert found.not_answered == {"WISE": "it is closed"}


def test_a_comparison_with_other_telescopes():
    text = result(lambda wavelength: np.full(wavelength.shape, 1800.0)).report()

    rows = re.findall(r"  (\w+) +([\d,]+) ± \d+ +900 in (\w+), ([+-]\d+\.\d)% here", text)
    assert {name: catalogue for name, _, catalogue, _ in rows} == {
        "z": "Gaia",
        "y": "Gaia",
        "J": "2MASS",
        "H": "2MASS",
        "Ks": "2MASS",
    }
    for _, light, _, more in rows:
        assert float(light.replace(",", "")) == pytest.approx(1800, rel=0.02)
        assert float(more) == pytest.approx(100, abs=3)
    assert "catalogues can differ" not in text


def test_a_star_is_looked_up_where_it_was():
    # 3,600 mas in a year are a thousandth of a degree in 1,000 seconds of arc.
    fast = target(motion=3600.0)

    result(star, fast)

    places = dict(YEARS)
    there = float(SKY.dec[0])
    assert places["Gaia"] == pytest.approx(there, abs=1e-5)
    assert places["2MASS"] == pytest.approx(there - 16.5 * 0.001, abs=1e-5)
    assert places["WISE"] == pytest.approx(there - 5.5 * 0.001, abs=1e-5)


def test_a_galaxy_is_not_compared():
    text = result(star, target("galaxy", "Test galaxy")).report()

    assert "other telescopes" not in text
    assert not YEARS
    assert "Of a galaxy that is larger than 6 arcseconds, a part is missing." in text


def ices(wavelength: np.ndarray) -> np.ndarray:
    """Return sunlight without the light that frozen methane takes."""
    share = 1 - 0.7 * np.exp(-0.5 * ((wavelength - 2.33) / 0.07) ** 2)
    share -= 0.8 * np.exp(-0.5 * ((wavelength - 3.31) / 0.10) ** 2)
    return 1e-2 * module.sunlight(wavelength, wavelength / 40) * share


def rock(wavelength: np.ndarray) -> np.ndarray:
    """Return sunlight from a world with a dip at only one of the wavelengths of methane."""
    share = 1 - 0.3 * np.exp(-0.5 * ((wavelength - 2.33) / 0.07) ** 2)
    return 1e-2 * module.sunlight(wavelength, wavelength / 40) * share


def test_a_world_far_from_the_sun():
    body = Target("Test world", "minor planet", "JPL", world("Test world"))

    found = result(ices, body, {"from_sun": 50.2})

    text = found.report()
    assert "the light is the one at the usual distance, 50.2 AU from the Sun." in text
    assert re.search(r"  methane ice +2\.33 µm   \d\d% ± \d%\n", text)
    assert "carbon monoxide" not in text
    assert "telescopes" not in text
    assert found.to_fits()[0].header["SUNDIST"] == 50.2


def test_no_ice_is_named_on_a_world_close_to_the_sun():
    body = Target("Test world", "minor planet", "JPL", world("Test world"))

    found = result(ices, body, {"from_sun": 2.8})

    assert (
        "Nothing can be said about molecules: so close to the Sun, rock absorbs" in found.report()
    )
    assert not any(ice.there or ice.perhaps for ice in found.missing)


def test_a_dip_without_the_stronger_band_is_no_ice():
    body = Target("Test world", "minor planet", "JPL", world("Test world"))

    text = result(rock, body, {"from_sun": 50.2}).report()

    assert re.search(
        r"  methane ice +2\.33 µm   \d\d% ± \d%, but no methane ice: nothing is missing at 3\.31 µm\n",
        text,
    )


def test_an_object_that_changes():
    assert re.search(
        r"It changes from image to image, typically by \d\.\d% \(\d\.\d% to \d\.\d%\)\. Two",
        result(star, change=0.05, images=80).report(),
    )
    single = result(star, detectors=(1, 2)).report()
    assert "Whether it changes within hours cannot be said" in single

    seen = measured(star)
    later = seen.mjd > seen.mjd.mean()
    light = replace(seen, light=seen.light * np.where(later, 1.2, 1))
    text = result(star, more={"measured": light}).report()
    assert "The visits differ clearly." in text


def test_what_the_user_has_to_know():
    seen = measured(flat)
    light, share = seen.light.copy(), seen.seen.copy()
    light[7] *= 3
    share[:4] = 0.1
    stars: Stars = SKY.stars()

    more = {"measured": replace(seen, light=light, seen=share), "star": stars[1:2]}
    text = result(flat, more={**more, "together": stars[2:]}).report()

    assert "known stars closer than 2 arcseconds, which cannot be told from it: 1." in text
    assert (
        "Note: in 4 images, the object is not on enough good pixels, so they were left out" in text
    )
    assert "measurements that do not fit to the others and were left out: 1." in text
    assert "is meant" not in text  # the name was clear


def test_a_star_that_has_left_the_place():
    more = {"star": SKY.stars()[:1], "away": 5.32, "year": 2000}

    text = result(flat, target("position"), more).report()

    assert "Note: Gaia 0 was at this place in 2000. Now it is 5.3 arcseconds away" in text
    assert "is meant" not in text


def test_an_object_in_no_image():
    with pytest.raises(ArchiveError, match="in none of the images"):
        result(flat, more={"measured": None})
    few: Measurements = measured(flat)[np.arange(3)]
    with pytest.raises(ArchiveError, match="Only 3 of 3 images show Test star"):
        result(flat, more={"measured": few})


@pytest.mark.parametrize(("error", "digits"), [(250, 0), (12, 0), (4.2, 1), (0.31, 2)])
def test_numbers_have_as_many_digits_as_they_deserve(error: float, digits: int):
    assert module._digits(error) == digits
