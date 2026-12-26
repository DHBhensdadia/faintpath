from xml.etree import ElementTree

import numpy as np
from test_limits import PLACES, limits

from faintpath.limit_drawing import HEIGHT, KNOWN, SMALLEST, _colour, draw_limits
from faintpath.limits import Limits
from faintpath.reflection import KINDS

SVG = "{http://www.w3.org/2000/svg}"


def drawn(measured: Limits) -> ElementTree.Element:
    return ElementTree.fromstring(draw_limits("Limits of <this> search", measured, 480))  # noqa: S314 (our own drawing)


def corners(area: ElementTree.Element) -> np.ndarray:
    """Return the places of the corners of an area."""
    return np.array([point.split(",") for point in area.get("points", "").split()], float)


def test_every_kind_has_a_panel_and_the_field_a_map():
    drawing = drawn(limits(0.3, never=40))

    texts = [text.text for text in drawing.iter(f"{SVG}text")]
    assert texts[0] == "Limits of <this> search"
    assert {*KINDS, "Where in the field", "8 arcminutes, north is up, east is left"} <= {*texts}
    assert texts.count("Neptune") == len(KINDS)
    assert texts.count("too small to keep its gas") == 2
    assert len(list(drawing.iter(f"{SVG}polygon"))) == 2 * len(KINDS)
    assert len(list(drawing.iter(f"{SVG}circle"))) == 360
    crosses = [one for one in drawing.iter(f"{SVG}path") if one.find(f"{SVG}title") is not None]
    assert len(crosses) == 40


def test_the_areas_show_the_smallest_planets():
    areas = [corners(area) for area in drawn(limits()).iter(f"{SVG}polygon")]
    top = areas[0][:, 1].min()

    # A planet needs the radius (distance / 100 AU)**2, so 0.09 at 30 AU and 25 at 500 AU.
    first = areas[0][len(areas[0]) // 2 :][::-1]
    assert first[0, 1] == top + HEIGHT
    assert first[-1, 1] == top
    middle = first[
        np.argmin(np.abs(first[:, 0] - first[0, 0] - 256 * np.log(100 / 30) / np.log(500 / 30)))
    ]
    share = np.log(1 / SMALLEST) / np.log(12 / SMALLEST)
    assert abs(top + HEIGHT * (1 - share) - middle[1]) < 5
    assert KNOWN["Earth"] == 1


def test_north_is_up_and_east_is_left():
    circles = list(drawn(limits(0.3)).iter(f"{SVG}circle"))
    x, y = np.array([(one.get("cx"), one.get("cy")) for one in circles], float).T

    assert np.corrcoef(x, PLACES[:, 1])[0, 1] > 0.999
    assert np.corrcoef(y, PLACES[:, 0])[0, 1] < -0.999


def test_deeper_places_are_darker():
    assert _colour(0) == "#c6dbf5"
    assert _colour(1) == "#0d3f7c"


def test_a_field_where_nothing_is_ever_found():
    drawing = drawn(limits(never=400))

    assert not list(drawing.iter(f"{SVG}circle"))
