import csv
import re
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import pytest

from faintpath.cli import main
from faintpath.planet import Planet, magnitude
from faintpath.reflection import KINDS, Kind, wavelengths

SVG = "{http://www.w3.org/2000/svg}"


def lines_of(text: str, kind: str) -> list[list[str]]:
    return [line.split()[1:] for line in text.splitlines() if line.startswith(f"{kind} ")]


def test_every_kind_gets_a_range(capsys: pytest.CaptureFixture[str]):
    assert main(["planet", "--mass", "10", "--distance", "500"]) == 0

    text = capsys.readouterr().out
    assert text.startswith("A planet of 10 Earth masses, 500 AU from the Sun\n")
    for name, kind in KINDS.items():
        values, search = lines_of(text, name)
        assert len(values) == 8
        assert len(search) == 1
        assert f"{name}: {kind.meaning}\n" in text
        brightest, faintest = map(float, values[1].split("-"))
        assert 0.4 < faintest - brightest < 3
    assert lines_of(text, "rock")[0][5:] == ["-", "-", "-"]
    assert "48 K and no cloud" in text
    assert "can be outside of these ranges" in text


def test_visual_magnitude_agrees_with_a_published_model(capsys: pytest.CaptureFixture[str]):
    # Linder & Mordasini (2016): 3.66 Earth radii, as bright as Neptune, 700 AU away.
    assert main(["planet", "--mass", "10", "--distance", "700"]) == 0

    radius, visual, *_ = lines_of(capsys.readouterr().out, "neptune")[0]
    for shown, published in ((radius, 3.66), (visual, 21.7)):
        least, most = map(float, shown.split("-"))
        assert least < published < most


def test_a_planet_with_a_known_radius(capsys: pytest.CaptureFixture[str]):
    asked = ["planet", "--radius", "3.865", "--distance", "622", "--surface", "clear"]

    assert main(asked) == 0
    cold = capsys.readouterr().out
    assert main([*asked, "--temperature", "50"]) == 0
    warm = capsys.readouterr().out

    assert "with 3.865 times the radius of the Earth, 622 AU" in cold
    assert "neptune:" not in cold
    assert " K and no cloud" not in cold
    assert "50 K and no cloud" in warm
    assert lines_of(cold, "clear")[0][:4] == lines_of(warm, "clear")[0][:4]
    assert float(lines_of(warm, "clear")[0][5].split("-")[0]) < 20
    assert float(lines_of(cold, "clear")[0][5].split("-")[0]) > 27


def test_a_small_planet_cannot_hold_gas(capsys: pytest.CaptureFixture[str]):
    assert main(["planet", "--mass", "1", "--distance", "200"]) == 0

    shown = capsys.readouterr()
    assert not lines_of(shown.out, "neptune")
    assert lines_of(shown.out, "rock")
    assert "neptune: sizes are known for 3 to 50 Earth masses with gas" in shown.err


def test_nothing_is_shown_without_any_model(capsys: pytest.CaptureFixture[str]):
    assert main(["planet", "--mass", "1", "--distance", "200", "--surface", "clear"]) == 1

    assert not capsys.readouterr().out


@pytest.mark.parametrize(
    "wrong",
    [
        ["--distance", "500"],
        ["--mass", "10"],
        ["--mass", "10", "--radius", "3", "--distance", "500"],
        ["--mass", "51", "--distance", "500"],
        ["--mass", "10", "--distance", "5"],
        ["--mass", "10", "--distance", "500", "--surface", "cheese"],
    ],
)
def test_impossible_questions_are_refused(wrong: list[str]):
    with pytest.raises(SystemExit):
        main(["planet", *wrong])


class Grey(Kind):
    """A planet that reflects half of the light of every colour."""

    def reflectivity(self) -> tuple[np.ndarray, np.ndarray]:
        half = np.full(len(wavelengths()), 0.5)
        return half, half


def test_a_grey_planet_is_as_hard_to_find_as_itself():
    planet = Planet(Grey("grey", "", (), gas=False), (2, 3), 500)

    own = magnitude(np.array(planet.light(0.551, 0.088)))

    assert planet.like_grey() == pytest.approx(own, abs=0.001)


def test_methane_hides_the_own_heat():
    warm, cold = (Planet(KINDS["neptune"], (3, 5), 500, warmth) for warmth in (60, None))

    assert np.array_equal(warm.light(4.0, 0.1), cold.light(4.0, 0.1))
    assert not warm.has_heat


def test_planets_like_neptune_are_harder_to_find_than_they_look():
    grey, dark = (Planet(KINDS[name], (3, 3), 500) for name in ("water-ice", "neptune"))

    for planet, least, most in ((grey, -0.4, 0.6), (dark, 2.5, 4)):
        visual = magnitude(np.array(planet.light(0.551, 0.088)))
        for own, like in zip(visual, planet.like_grey(), strict=True):
            assert least < like - own < most


def test_light_is_stored_for_every_wavelength(tmp_path: Path):
    file = tmp_path / "planet.csv"

    assert main(["planet", "--mass", "10", "--distance", "500", "--save", str(file)]) == 0

    with file.open() as text:
        lines = list(csv.DictReader(text))
    assert {line["kind"] for line in lines} == set(KINDS)
    neptune = [line for line in lines if line["kind"] == "neptune"]
    assert len(neptune) > 300
    assert all(0 <= float(line["least_ujy"]) < float(line["most_ujy"]) for line in lines)
    near = min(neptune, key=lambda line: abs(float(line["wavelength_um"]) - 0.551))
    low, high = Planet(KINDS["neptune"], (3.2587, 5.22), 500).light(
        float(near["wavelength_um"]), float(near["band_um"])
    )
    assert float(near["least_ujy"]) == pytest.approx(float(low), rel=0.01)
    assert float(near["most_ujy"]) == pytest.approx(float(high), rel=0.01)


def test_the_drawing_has_a_panel_for_every_kind(tmp_path: Path):
    file = tmp_path / "planet.svg"

    assert main(["planet", "--mass", "10", "--distance", "500", "--picture", str(file)]) == 0

    drawing = ElementTree.parse(file).getroot()  # noqa: S314 our own file
    _, _, width, height = map(float, drawing.get("viewBox", "").split())
    shapes = drawing.findall(f"{SVG}polygon")
    assert len(shapes) == len(KINDS)
    texts = ["".join(text.itertext()) for text in drawing.iter(f"{SVG}text")]
    for kind in KINDS.values():
        assert f"{kind.name}  {kind.meaning}" in texts
    assert "A planet of 10 Earth masses, 500 AU from the Sun" in texts
    below = 0.0
    for shape in shapes:
        corners = np.array(
            [[float(n) for n in p.split(",")] for p in shape.get("points", "").split()]
        )
        assert corners[:, 0].min() >= 0
        assert corners[:, 0].max() <= width
        assert below < corners[:, 1].min() < corners[:, 1].max() < height
        below = corners[:, 1].max()
        half = len(corners) // 2  # the bright edge, and back along the faint one
        assert (corners[:half, 1] <= corners[half:][::-1, 1]).all()
    assert not re.search("nan|inf", file.read_text())
