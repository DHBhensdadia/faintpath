import re
from base64 import b64decode
from dataclasses import replace
from xml.etree import ElementTree

import numpy as np
import pytest
from test_pictures import read_png
from test_spectrum import Curve, dwarf, flat, measured, star

from faintpath.molecules import GASES, Missing, missing_light
from faintpath.spectrum import CHANNELS, RANGES, Spectrum
from faintpath.spectrum_drawing import WHY, WIDTH, Reference, draw
from faintpath.strip import NearLight

SVG = "{http://www.w3.org/2000/svg}"


def near(curve: Curve) -> NearLight:
    """Return pixels around an object in the middle, with a second one in the north."""
    rng = np.random.default_rng(1)
    count = 40000
    detector = rng.integers(1, 7, count)
    low, high = np.array(RANGES)[detector - 1].T
    wave = low * (high / low) ** rng.uniform(size=count)
    north, east = rng.uniform(-50, 50, count), rng.uniform(-12, 12, count)
    light = curve(wave) * np.exp(-0.5 * (north**2 + east**2) / 9)
    light += 300 * np.exp(-0.5 * ((north - 30) ** 2 + east**2) / 9)
    return NearLight(wave, detector, north, east, light, np.full(count, 4.0))


def drawing(
    curve: Curve, references: tuple[Reference, ...] = (), missing: list[Missing] | None = None
) -> str:
    spectrum = Spectrum(measured(curve))
    found = missing_light(spectrum, GASES) if missing is None else missing
    return draw("Test & star", "Star. A line.", spectrum, near(curve), found, references, 0.03)


def words(text: str) -> list[tuple[float, float, str]]:
    """Return all written words with their places."""
    return [
        (float(part.get("x", 0)), float(part.get("y", 0)), "".join(part.itertext()))
        for part in ElementTree.fromstring(text).iter(f"{SVG}text")  # noqa: S314
    ]


def numbers(text: str) -> dict[float, float]:
    """Return the height of each number of the scale of light."""
    edge = min(x for x, _, word in words(text) if re.fullmatch(r"[\d.]+", word))
    return {
        float(word): y for x, y, word in words(text) if x == edge and re.fullmatch(r"[\d.]+", word)
    }


def test_a_brown_dwarf_and_its_molecules():
    text = drawing(dwarf)

    seen = [word for _, _, word in words(text)]
    assert "Test & star" in seen
    assert seen.count("H₂O") >= 2
    assert "CO" not in seen
    assert any(re.fullmatch(r"(7|8)\d ± \d %", word) for word in seen)
    assert any("H₂O = water" in word for word in seen)
    assert "mJy" in seen
    assert text.count("<polyline") == len(RANGES)
    assert not any("Diamonds" in word for word in seen)


def test_the_slit_shows_the_object_in_the_marked_row():
    text = drawing(dwarf)

    images = [
        read_png(b64decode(image.get("href", "").split(",")[1])).astype(float)
        for image in ElementTree.fromstring(text).iter(f"{SVG}image")  # noqa: S314
    ]
    assert len(images) == len(RANGES)
    whole = np.concatenate(images, axis=1)
    rows, columns = whole.shape
    assert columns == len(RANGES) * CHANNELS
    line = np.median(whole, axis=1)
    assert np.argmax(line) == rows // 2
    # The other one is 30 arcseconds in the north, so above it.
    assert np.argmax(np.where(np.arange(rows) < rows // 2 - 4, line, 0)) == rows // 2 - 10
    # Water makes a gap around 1.4 µm, in detector 2. The neighbour has none.
    gap, beside = whole[:, CHANNELS + 10], whole[:, CHANNELS + 3]
    assert gap[rows // 2] < beside[rows // 2] - 25
    assert gap[rows // 2 - 10] == pytest.approx(beside[rows // 2 - 10], abs=12)
    marks = re.search(r"M\d+ (\d+\.\d)h8M\d+ \d+\.\dh8", text)
    top = re.search(r"<image x='[\d.]+' y='(\d+)' width='[\d.]+' height='(\d+)'", text)
    assert marks
    assert top
    assert float(marks[1]) == float(top[1]) + float(top[2]) / 2


def test_the_scale_and_the_curve_fit_together():
    text = drawing(flat, (Reference("J", (1.1, 1.4), 800.0),))

    at = numbers(text)
    most = max(at)
    assert "mJy" in [word for *_, word in words(text)]

    def height(light: float) -> float:
        """Return where this many mJy are. A number stands 4 lower than its line."""
        return at[0] - 4 - (at[0] - at[most]) * light / most

    lines = re.findall(r"<polyline points='([^']+)'", text)
    assert len(lines) == len(RANGES)
    for line in lines:
        middle = np.median([float(pair.split(",")[1]) for pair in line.split()])
        assert middle == pytest.approx(height(1.0), abs=3)
    diamond = re.search(r"M[\d.]+ ([\d.]+)l5 5l-5 5l-5 -5z", text)
    assert diamond
    assert float(diamond[1]) + 5 == pytest.approx(height(0.8), abs=0.5)
    assert any(word.startswith("Diamonds") for *_, word in words(text))
    assert any(word.startswith("No molecule") for *_, word in words(text))


@pytest.mark.parametrize(
    ("size", "unit"), [(5e-6, "µJy"), (5e-4, "µJy"), (0.05, "mJy"), (30.0, "Jy")]
)
def test_every_brightness_has_a_good_scale(size: float, unit: str):
    text = drawing(lambda wavelength: size * star(wavelength))

    assert unit in [word for *_, word in words(text)]
    assert 4 <= len(numbers(text)) <= 11
    assert "nan" not in text


def test_everything_stays_inside_the_drawing():
    everywhere = [Missing(band, 0.5, 0.01) for band in GASES]
    text = drawing(star, (Reference("W1", (3.1, 3.8), 90000.0),), everywhere)

    height = float(re.findall(r"viewBox='0 0 \d+ (\d+)'", text)[0])
    parts = list(ElementTree.fromstring(text).iter(f"{SVG}text"))  # noqa: S314
    for part in parts:
        word, size = "".join(part.itertext()), float(part.get("font-size", 12))
        x, y = float(part.get("x", 0)), float(part.get("y", 0))
        long = 0.51 * size * len(word)
        left = x - {"middle": long / 2, "end": long}.get(part.get("text-anchor", ""), 0)
        assert left > 0, word
        assert left + long < WIDTH, word
        assert size < y < height, word
    labels = [(x, y) for x, y, word in words(text) if word in ("H₂O", "CH₄", "CO₂", "CO")]
    assert len(labels) == len(GASES)
    for k, (x, y) in enumerate(labels):
        for other_x, other_y in labels[:k]:
            assert abs(x - other_x) > 60 or abs(y - other_y) > 20


def test_an_object_without_any_pixel():
    empty = NearLight(*(np.zeros(0, int if k == 1 else float) for k in range(6)))
    text = draw("Test", "", Spectrum(measured(flat)), empty, [], (), 0.03)

    ElementTree.fromstring(text)  # noqa: S314
    assert "<image" not in text


def test_a_star_that_changes_its_colour():
    steady = measured(star, images=60)
    changed = (steady.mjd > 60100) & (steady.detector == 2)
    spectrum = Spectrum(replace(steady, light=steady.light * np.where(changed, 2, 1)))
    references = (Reference("J", (1.1, 1.4), 900.0),)
    missing = missing_light(spectrum, GASES)

    text = draw("Test star", "", spectrum, near(star), missing, references, 0.03, {6: 1000.0})

    lines = [(y, word) for _, y, word in words(text) if y > 640]
    assert any("Its colour changed between the visits." in word for _, word in lines)
    height = float(re.findall(r"viewBox='0 0 \d+ ([\d.]+)'", text)[0])
    assert 10 < height - max(y for y, _ in lines) < 25
    assert "Its colour changed" not in drawing(star)


def test_where_an_object_is_too_bright():
    """In detectors 1, 2, 3 and 5 it is only known how bright it is at least."""
    spectrum = Spectrum(measured(flat, detectors=(4, 6)))
    least = {1: 4000.0, 2: 4000.0, 3: 2000.0, 5: 3000.0}

    text = draw("Test star", "", spectrum, near(flat), [], (), 0.03, least, {4: 0.06, 6: 0.06})

    assert "all points together can be wrong by ± 3 %, and in detectors 4 and 6 by ± 6 %." in text
    assert "can be wrong by ± 3 %." in drawing(flat)
    said = [(x, word) for x, _, word in words(text) if word.startswith("too bright")]
    # One sentence for the first three together, and a short one for the narrow one.
    assert [word for _, word in said] == [WHY[0], WHY[-1]]
    assert said[0][0] < said[1][0]
    assert any(word.startswith("Arrows: it is too bright here.") for _, _, word in words(text))
    scale = numbers(text)
    unit = 1000 if max(scale) < 100 else 1
    heights = [
        float(line)
        for line in re.findall(
            r"<path d='M[\d.]+ ([\d.]+)H[\d.]+' stroke='#\w+' stroke-width='1.6'", text
        )
    ]
    values = np.interp(heights, sorted(scale.values()), sorted(scale, reverse=True)) * unit
    np.testing.assert_allclose(values, list(least.values()), atol=70)
    assert "too bright" not in drawing(flat)
