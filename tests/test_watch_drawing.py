import re
from base64 import b64decode
from xml.etree import ElementTree

import numpy as np
import pytest
from test_pictures import read_png

from faintpath import watch_drawing
from faintpath.stack import STEP
from faintpath.watch_drawing import Compared, Shown, film, sheet

SIDE = 80
SVG = "{http://www.w3.org/2000/svg}"


def picture(north: float = 0, west: float = 0, light: float = 100) -> np.ndarray:
    """Return a picture with a steady star in the north-east and one more point."""
    rows, columns = (STEP * (np.indices((SIDE, SIDE)) - SIDE // 2)).astype(float)
    result = np.zeros((SIDE, SIDE))
    for place, amount in (((60, -60), 50), ((north, west), light)):
        away = np.hypot(rows - place[0], columns - place[1])
        result += amount * np.exp(-0.5 * (away / 3.5) ** 2)
    return result


def visit(day: float, place: tuple[float, float] | None, count: int = 2) -> Shown:
    spot = place or (0, 0)
    return Shown(day, day + 5, place, (picture(*spot),) * count)


def part(pattern: str, text: str) -> str:
    """Return the first group of a pattern that must be there."""
    found = re.search(pattern, text)
    assert found
    return found.group(1)


def images(drawing: str) -> dict[str, np.ndarray]:
    """Return all pictures of a drawing by their name, with north up."""
    found = {}
    for image in ElementTree.fromstring(drawing).iter(f"{SVG}image"):  # noqa: S314
        _, data = image.get("href", "").split(",")
        found[image.get("id", "")] = read_png(b64decode(data))
    return found


THREE = [visit(60000, (0, 0)), visit(60180, (6, 0)), visit(60360, (12, 0))]


def test_a_film_shows_the_same_light_in_the_same_shade():
    drawing = film("Test & star", [1, 2], THREE)

    shown = images(drawing)
    assert set(shown) == {f"d{d}r{r}v{v}" for d in (0, 1) for r in (0, 1) for v in (0, 1, 2)}
    row, column = SIDE - 1 - (SIDE // 2 + round(60 / STEP)), SIDE // 2 - round(60 / STEP)
    star = [int(shown[f"d0r0v{v}"][row, column]) for v in range(3)]
    assert star[0] == star[1] == star[2] > 150
    # The target is one step higher in every visit. North is up, so this is a smaller row.
    tops = [np.unravel_index(np.argmax(shown[f"d1r0v{v}"]), (SIDE, SIDE)) for v in range(3)]
    assert [int(tops[0][0] - top[0]) for top in tops] == [0, 2, 4]
    assert "Test &amp; star" in drawing
    assert re.search(r"Detector 1, 0\.7\d to 1\.1\d µm", drawing)


@pytest.mark.parametrize("side", [80, 81])
def test_the_mark_is_around_the_light(side: int, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr("test_watch_drawing.SIDE", side)
    place = (31.0, 22.0)  # arcseconds to the north and to the west
    seen = visit(60000, place, 1)
    rows = [Compared(1, *(picture(*place),) * 2, picture() * 0, picture(*place), 9, 20.0)]

    for drawing, mark in (
        (film("Test star", [1], [seen]), "class='t[fc]'"),
        (sheet("Test star", ("then", "now"), rows, [], (place, None)), " *fill"),
    ):
        shown = images(drawing)
        windows = re.findall(
            r"<use href='#(\w+)' transform='translate\((\S+) (\S+)\) scale\((\S+)\)'[^<]*/>"
            rf"(?:(?!</svg>|<use).)*?<path d='M-[^']*' transform='translate\((\S+) (\S+)\)' {mark}",
            drawing,
            re.DOTALL,
        )
        assert windows
        for name, *numbers in windows:
            left, top, scale, across, down = map(float, numbers)
            if name in {"d0r0v0", "r0c0"}:  # the whole field fills its window
                assert (left, top) == (0, 0)
            points = (np.indices((side, side)) + 0.5) * scale / side
            peak = np.unravel_index(np.argmax(shown[name]), (side, side))
            away = np.hypot(*(np.indices((side, side)) - np.reshape(peak, (2, 1, 1))))
            light = np.where(away < 4, shown[name].astype(float) ** 4, 0)
            y, x = (float(np.sum(part * light) / np.sum(light)) for part in points)
            assert left + x == pytest.approx(across, abs=0.15 * scale / side)
            assert top + y == pytest.approx(down, abs=0.15 * scale / side)


def test_a_film_has_a_version_without_movement():
    drawing = film("Test star", [1, 2], THREE)

    still = drawing[drawing.index("<g class='still'") :]
    assert set(re.findall(r"#(d\dr\dv\d)", still)) == {
        f"d{d}r1v{v}" for d in (0, 1) for v in (0, 2)
    }
    assert "prefers-reduced-motion:reduce" in drawing
    assert "25 Feb to 2 Mar 2023" in still
    assert "animation-play-state:paused" in drawing  # while the mouse is on it


def test_every_visit_is_seen_and_covered():
    rules = watch_drawing._movement(THREE, [watch_drawing.View((0, 0), 246, 352)] * 2)

    every = 3 * (watch_drawing.HOLD + watch_drawing.FADE)
    assert f"{every:g}s" in rules
    for v in (1, 2):  # the first one is always there, below the others
        steps = part(rf"@keyframes k{v}{{(.*?)}}use", rules)
        times = [float(share) for share in re.findall(r"([\d.]+)%", steps)]
        assert times == sorted(times)
    assert "@keyframes k0" not in rules


def test_a_target_that_moves_far_has_a_wide_view():
    far = [visit(60000, (-90, 0)), visit(60180, (90, 0))]

    scales = [
        [float(s) for s in re.findall(r"#d0r[01]v0' transform='.*?scale\((.*?)\)", drawing)]
        for drawing in (film("Test", [1, 2], visits) for visits in (THREE, far))
    ]

    whole, close = watch_drawing.SIDE, SIDE * STEP / watch_drawing.CLOSE * watch_drawing.SIDE
    assert scales[0][:2] == pytest.approx([whole, close], abs=0.01)
    assert scales[1][:2] == pytest.approx([whole, close * 90 / (180 + 54)], abs=0.01)


def test_only_a_target_that_moves_has_a_path():
    calm = [visit(60000, (0, 0)), visit(60180, (0.5, 0))]
    unknown = [visit(60000, None), visit(60180, None)]

    assert "<polyline" in film("Test", [1, 2], THREE)
    assert "<polyline" not in film("Test", [1, 2], calm)
    nothing = film("Test", [1, 2], unknown)
    assert "<polyline" not in nothing
    assert "class='tc'" not in nothing


def test_a_target_that_is_not_always_in_the_field():
    drawing = film("Test", [1, 2], [visit(60000, None), *THREE[1:]])

    steps = part(r"@keyframes tc{(.*?)}\.tc", drawing)
    assert steps.count("opacity:0") == 2  # in the first visit, at the beginning and at the end
    assert steps.count("opacity:1") == 2


def test_detectors_in_turn_share_a_column():
    parts = [
        Shown(60000 + 2 * k, 60000.5 + 2 * k, (0, 3 * k), (picture(0, 3 * k),), detector)
        for k, detector in enumerate((1, 1, 2, 3))
    ]

    drawing = film("Test", [1, 2, 3], parts)

    assert "Detectors 1, 2, 3 in turn" in drawing
    assert "detector 3, 3 Mar 2023" in drawing
    width, height = map(float, part(r"viewBox='0 0 (\S+ \S+)'", drawing).split())
    assert width > height  # both views are beside each other


def test_a_single_visit_does_not_move():
    assert "@keyframes" not in film("Test", [1, 2], THREE[:1])


@pytest.mark.parametrize(
    ("first", "last", "text"),
    [
        (60000, 60000.6, "25 Feb 2023"),
        (60000, 60002, "25 to 27 Feb 2023"),
        (60000, 60010, "25 Feb to 7 Mar 2023"),
        (60300, 60315, "22 Dec 2023 to 6 Jan 2024"),
    ],
)
def test_dates_are_short(first: float, last: float, text: str):
    assert Shown(first, last, None, ()).dates == text


@pytest.mark.parametrize("length", [2, 9, 14, 40, 140, 160, 400, 1500])
def test_the_line_of_time_has_a_few_round_dates(length: float):
    ticks = watch_drawing._ticks(60000.3, 60000.3 + length)

    assert 1 <= len(ticks) <= watch_drawing.MOST_TICKS
    assert all(60000.3 <= time <= 60000.3 + length and time == int(time) for time, _ in ticks)
    assert len({name for _, name in ticks}) == len(ticks)


def row(detector: int = 1, depth: float = 19.5) -> Compared:
    change = np.zeros((SIDE, SIDE))
    change[50, 40], change[30, 40], change[0, 0] = 30, -5, np.nan
    before, after = picture(0, 0), picture(12, 0)
    return Compared(detector, before, after, change, before + after, 60, depth)


def test_a_sheet_shows_what_changed():
    drawing = sheet(
        "Test", ("1 Jan", "2 Jul"), [row(1), row(2)], [(30, 0), (-30, 0)], ((0, 0), None)
    )

    shown = images(drawing)
    assert set(shown) == {f"r{r}c{c}" for r in (0, 1) for c in range(4)}
    change = shown["r0c2"][::-1].astype(int)
    assert tuple(change[50, 40]) == watch_drawing.BRIGHTER
    red, green, blue = change[30, 40]
    assert red < green < blue < 255
    assert tuple(change[10, 10]) == watch_drawing.SAME
    assert tuple(change[0, 0]) == (255, 255, 255)  # not measured
    assert drawing.count("60 images, points to 19.5 mag") == 2
    assert drawing.count("<circle") == 2 * 2
    # The target is only marked in the visit in which it is in the field.
    marks = re.findall(rf"stroke='{watch_drawing.MARK}'", drawing)
    assert len(marks) == 2


def test_a_sheet_without_a_known_depth():
    drawing = sheet("Test", ("1 Jan", "2 Jul"), [row(1, np.inf)], [], (None, None))

    assert "points to" not in drawing


def test_numbers_do_not_cover_each_other():
    view = watch_drawing.View((0, 0), 246, 258)

    parts = watch_drawing._numbers(view, [(0, 0), (0, 5), (2, 2), (0, -110)])

    places = [
        (float(x), float(y))
        for x, y in re.findall(r"<text x='([-\d.]+)' y='([-\d.]+)'", "".join(parts))
    ]
    assert len(places) == 4
    for k, (x, y) in enumerate(places):
        assert 0 < x < 258
        assert all(abs(x - a) > 10 or abs(y - b) > 10 for a, b in places[:k])


def test_a_picture_that_shows_nothing():
    empty = np.full((SIDE, SIDE), np.nan)
    shown = Shown(60000, 60001, None, (empty, empty))

    greys = images(film("Test", [1, 2], [shown, shown]))["d0r0v0"]

    assert np.unique(greys).tolist() == [round(255 * watch_drawing.UNSEEN)]
