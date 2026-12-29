"""Draw a place at several visits: as a film, and as a sheet for a paper.

Both are SVG files that need nothing else. The film fades from visit to visit. Steady stars stay as
they are, so the eye goes to what moves. The places of the target at all visits are joined by its
path. Who has turned off moving pictures on the computer sees the first and the last visit instead.
"""

from base64 import b64encode
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from html import escape

import numpy as np
from astropy.time import Time
from numpy.typing import NDArray

from faintpath.drawing import FONT, INK, LINES, PAPER, QUIET, write
from faintpath.pictures import SOFT, encode
from faintpath.planet import RANGES
from faintpath.stack import STEP

SIDE, SMALL_SIDE, GAP, EDGE = 352, 258, 12, 30
"""Side of a picture in the film and in the sheet, space between pictures, and around them."""
CLOSE = 90.0
"""Side length of the close view of the target, in arcseconds."""
HOLD, FADE = 1.5, 0.6
"""Seconds that a visit stays, and that it takes to fade into the next one."""
DARKEST = 0.02
"""The light of the darkest places of a view, this share of it, is black."""
WHITE = 300.0
"""Light in σ that is white, or that of the middle of the target if it is brighter."""
UNSEEN = 0.16
"""Brightness of places that no image shows."""
MOST_SIGMA = 10.0
"""Change in σ with the full colour."""
FAINTER, SAME, BRIGHTER = (30, 93, 176), (240, 239, 236), (196, 78, 18)
"""Colours of a change. The two ends can be told apart with every kind of colour blindness."""
MARK = "#ffb000"
"""Colour of everything that points at the target."""
MARKED = 9.0
"""Arcseconds from the middle of the target to its mark."""
STILL = 1.0
"""A target that moves by less than this many arcseconds has no path."""
SCALES = 10, 30, 60, 120, 300
"""Possible lengths of the scale bar in arcseconds."""
SHORT = 150.0
"""Days up to which a line of time shows days instead of quarters of a year."""
MOST_TICKS = 9
MEANING = (
    "What changed: a ring is a change that a second detector confirms. White was not measured."
)
Place = tuple[float, float]


@dataclass(frozen=True)
class Shown:
    """A visit in a drawing."""

    first: float
    last: float
    """When it began and ended (MJD)."""
    place: Place | None
    """Known place of the target in arcseconds to the north and west, if it is in the field."""
    pictures: tuple[NDArray[np.float64], ...]
    """For each column, in units of the noise. The first row is in the south."""
    detector: int = 0
    """If all detectors share one column, the one that took this picture."""

    @property
    def dates(self) -> str:
        """The first and the last day."""
        first, last = (Time(t, format="mjd").to_datetime() for t in (self.first, self.last))
        if first.date() == last.date():
            return f"{last.day} {last:%b %Y}"
        start = f"{first.day} {first:%b %Y}".removesuffix(f"{last: %b %Y}")
        return f"{start.removesuffix(f'{last: %Y}')} to {last.day} {last:%b %Y}"


@dataclass(frozen=True)
class View:
    """The part of the field that a picture shows."""

    middle: Place
    wide: float
    """Arcseconds from side to side."""
    side: int
    """Size on the paper."""

    @classmethod
    def whole(cls, points: int, side: int) -> "View":
        """Return the view of a whole picture with so many points in a row.

        The point with the number points // 2 is in the middle of the field. If their number is
        even, the middle of the picture is half a point beside it.
        """
        beside = STEP * ((points - 1) / 2 - points // 2)
        return cls((beside, beside), points * STEP, side)

    def at(self, place: Place) -> tuple[float, float]:
        """Return where a place is in the picture, from the upper left corner."""
        scale = self.side / self.wide
        down, right = (scale * (a - b) for a, b in zip(place, self.middle, strict=True))
        return self.side / 2 + right, self.side / 2 - down

    def cut(self, picture: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return the part of a picture that can be seen."""
        away = STEP * (np.arange(len(picture)) - len(picture) // 2)
        rows, columns = (np.abs(away - middle) <= self.wide / 2 for middle in self.middle)
        return picture[np.ix_(rows, columns)]

    def show(self, name: str, points: int, more: str = "") -> str:
        """Return the element that shows an image of the whole field."""
        x, y = self.at((STEP * (points - points // 2 - 0.5), -STEP * (points // 2 + 0.5)))
        scale = self.side / self.wide * STEP * points
        place = f"translate({x:.2f} {y:.2f}) scale({scale:.3f})"
        return f"<use href='#{name}' transform='{place}' {more}/>"


def film(name: str, detectors: Sequence[int], visits: Sequence[Shown]) -> str:
    """Return an SVG drawing that fades from visit to visit.

    Parameters
    ----------
    name
        Of the target.
    detectors
        Their numbers. Each has its own column, if there is a picture from each at every visit.
    visits
        In the order of time.
    """
    count, points = len(visits[0].pictures), len(visits[0].pictures[0])
    heads = [_colours(detector) for detector in detectors]
    if count < len(detectors):
        heads = [f"Detectors {', '.join(map(str, detectors))} in turn"]
    places = [visit.place for visit in visits if visit.place]
    ends = [np.min(places, axis=0), np.max(places, axis=0)] if places else np.zeros((2, 2))
    north, west = np.mean(ends, axis=0).tolist()
    # Something that moves far needs a wider view.
    wide = min(max(CLOSE, float(np.max(np.ptp(ends, axis=0))) + 6 * MARKED), STEP * points)
    views = [View.whole(points, SIDE), View((north, west), wide, SIDE)]
    # The close view is below the whole field, or beside it if there is only one column.
    columns, rows = (count, 2) if count > 1 else (2, 1)
    width = 2 * EDGE + columns * (SIDE + GAP) - GAP
    top, below = 96, 96 + rows * (SIDE + GAP) - GAP

    def corner(column: int, view: int) -> tuple[float, float]:
        across, down = (column, view) if rows > 1 else (view, 0)
        return EDGE + across * (SIDE + GAP), top + down * (SIDE + GAP)

    height = below + 96
    images, moving, still = [], [], []
    for d, head in enumerate(heads):
        text = write(EDGE + d * (SIDE + GAP), top - 12, head, QUIET, 13)
        moving.append(text)
        still.append(text)
        for r, view in enumerate(views):
            greys = _greys([visit.pictures[d] for visit in visits], view, places)
            names = [f"d{d}r{r}v{v}" for v in range(len(visits))]
            images += [_image(key, grey) for key, grey in zip(names, greys, strict=True)]
            pictures = [
                view.show(key, points, f"class='v{v}' opacity='{int(v == 0)}'")
                for v, key in enumerate(names)
            ]
            marks = [
                *(_path(view, places) if r else [_outline(view, views[1])]),
                *_frame(view, visits, "tc" if r else "tf"),
                *(_scale_bar(view) if d == 0 else []),
            ]
            moving += _window(corner(d, r), SIDE, [*pictures, *marks])
        # Without movement: the first visit and the last one, both close to the target.
        view = views[1]
        for r, v in enumerate((0, len(visits) - 1)):
            shown = [view.show(f"d{d}r1v{v}", points), *_frame(view, [visits[v]])]
            if r:
                shown += _path(view, places)
            if d == 0:
                shown += [*_scale_bar(view), _on_picture(14, 26, visits[v].dates)]
            still += _window(corner(d, r), SIDE, shown)
    right = width - EDGE
    end = "text-anchor='end'"
    for v, visit in enumerate(visits):
        label = f"detector {visit.detector}, {visit.dates}" if visit.detector else visit.dates
        text = write(right, 40, label, INK, 16, f"{end} class='v{v}' opacity='{int(v == 0)}'")
        moving.append(text)
    moving += _time_line(visits, EDGE, right, below + 34)
    parts = [
        f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 {width} {height}' {FONT}>",
        f"<title>{escape(name)} at {len(visits)} visits</title>",
        f"<style>{_movement(visits, views)}</style>",
        f"<defs>{''.join(images)}</defs>",
        f"<rect width='{width}' height='{height}' fill='{PAPER}'/>",
        write(EDGE, 42, name, INK, 22, "font-weight='600'"),
        *("<g class='moving'>", *moving, "</g>", "<g class='still' display='none'>", *still),
        "</g>",
        write(EDGE, height - 14, "North is up, east is left.", QUIET, 12),
    ]
    return "\n".join([*parts, "</svg>\n"])


@dataclass(frozen=True)
class Compared:
    """Two visits and all images of one detector."""

    detector: int
    earlier: NDArray[np.float64]
    later: NDArray[np.float64]
    """In units of their noise."""
    change: NDArray[np.float64]
    """In σ."""
    deep: NDArray[np.float64]
    """All images together, in units of its noise."""
    count: int
    """How many images these are."""
    depth: float
    """Magnitude of the faintest point that can be seen in them."""


def sheet(
    name: str,
    dates: tuple[str, str],
    rows: Sequence[Compared],
    marks: Sequence[Place],
    targets: tuple[Place | None, Place | None],
) -> str:
    """Return an SVG drawing with both visits, what changed, and all images together.

    Parameters
    ----------
    name
        Of the target.
    dates
        Of both visits.
    rows
        For each detector.
    marks
        Places of the changes. They get the numbers from 1.
    targets
        Known place of the target in both visits, if it is in the field.
    """
    points = len(rows[0].earlier)
    view, step = View.whole(points, SMALL_SIDE), SMALL_SIDE + GAP
    width, top = 2 * EDGE + 4 * step - GAP, 116
    height = top + len(rows) * (step + 24) - GAP - 24 + 72
    images, parts = [], []
    known = [place for place in targets if place]
    for column, text in enumerate((*dates, "What changed", "All images together")):
        parts.append(write(EDGE + column * step, 78, text, INK, 14, "font-weight='600'"))
    for r, row in enumerate(rows):
        y = top + r * (step + 24)
        parts.append(write(EDGE, y - 10, _colours(row.detector), QUIET, 12))
        greys = _greys([row.earlier, row.later], view, known)
        contents = [*greys, _signs(row.change), *_greys([row.deep], view, known)]
        depth = f"{row.count} images, points to {row.depth:.1f} mag" if row.depth < 99 else ""
        for column, content in enumerate(contents):
            images.append(_image(f"r{r}c{column}", content))
            shown = [view.show(f"r{r}c{column}", points)]
            if column < 2 and (place := targets[column]):
                shown += _corners(view, place)
            if column == 2:
                shown += _numbers(view, marks)
            if column == 3:
                shown.append(_on_picture(12, SMALL_SIDE - 12, depth))
            if (r, column) == (0, 0):
                shown += _scale_bar(view)
            parts += _window((EDGE + column * step, y), SMALL_SIDE, shown)
    parts += _key(EDGE + 2 * step, height - 44)
    return "\n".join(
        [
            f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 {width} {height}' {FONT}>",
            f"<title>{escape(name)}: what changed between {dates[0]} and {dates[1]}</title>",
            f"<defs>{''.join(images)}</defs>",
            f"<rect width='{width}' height='{height}' fill='{PAPER}'/>",
            write(EDGE, 42, name, INK, 22, "font-weight='600'"),
            *parts,
            write(EDGE, height - 34, "North is up, east is left.", QUIET, 12),
            write(EDGE, height - 18, MEANING, QUIET, 12),
            "</svg>\n",
        ]
    )


def _signs(change: NDArray[np.float64]) -> bytes:
    """Return a change in σ as a PNG file: one colour for brighter, one for fainter."""
    share = np.linspace(-1, 1, 255)[:, None]
    ends = np.where(share < 0, np.array(FAINTER), np.array(BRIGHTER))
    palette = np.array(SAME) + np.abs(share) * (ends - np.array(SAME))
    # The last number is for places that were not measured in both visits.
    colours = np.rint(np.vstack([palette, [255, 255, 255]])).astype(np.uint8)
    numbers = np.rint(127 * (1 + np.clip(change / MOST_SIGMA, -1, 1)))
    return encode(np.where(np.isfinite(change), numbers, 255)[::-1].astype(np.uint8), colours)


def _key(x: float, y: float) -> list[str]:
    """Return the meaning of the colours of a change."""
    colours = [f"rgb{colour}" for colour in (FAINTER, SAME, BRIGHTER)]
    stops = "".join(
        f"<stop offset='{k / 2}' stop-color='{colour}'/>" for k, colour in enumerate(colours)
    )
    middle = "text-anchor='middle'"
    return [
        f"<defs><linearGradient id='key'>{stops}</linearGradient></defs>",
        f"<rect x='{x}' y='{y}' width='{SMALL_SIDE}' height='8' fill='url(#key)'/>",
        write(x, y + 24, f"fainter, {MOST_SIGMA:.0f} σ", QUIET, 12),
        write(x + SMALL_SIDE / 2, y + 24, "same", QUIET, 12, middle),
        write(
            x + SMALL_SIDE, y + 24, f"brighter, {MOST_SIGMA:.0f} σ", QUIET, 12, "text-anchor='end'"
        ),
    ]


def _numbers(view: View, places: Sequence[Place]) -> list[str]:
    """Return a ring around each change, with its number on a side where there is room."""
    parts, taken = [], []
    for number, place in enumerate(places, 1):
        x, y = view.at(place)
        sides = [(x + 10, y - 6, "start"), (x - 10, y - 6, "end"), (x + 10, y + 15, "start")]
        free = [
            side
            for side in sides
            if 12 < side[0] < view.side - 12
            and all(abs(side[0] - a) > 14 or abs(side[1] - b) > 12 for a, b in taken)
        ]
        across, down, anchor = (free or sides)[0]
        taken.append((across, down))
        ring = f"cx='{x:.1f}' cy='{y:.1f}' r='8' fill='none' stroke='{INK}' stroke-width='1.2'"
        more = f"font-weight='600' text-anchor='{anchor}'"
        parts += [f"<circle {ring}/>", write(across, down, str(number), INK, 12, more)]
    return parts


def _colours(detector: int) -> str:
    low, high = RANGES[detector - 1]
    return f"Detector {detector}, {low:.2f} to {high:.2f} µm"


def _greys(
    pictures: Sequence[NDArray[np.float64]], view: View, places: Sequence[Place]
) -> list[bytes]:
    """Return all visits as PNG files with the same shades, so that the same light looks the same."""
    parts = np.concatenate([view.cut(picture).ravel() for picture in pictures])
    parts = parts[np.isfinite(parts)]
    black = float(np.quantile(parts, DARKEST)) if len(parts) else 0.0
    white = max(WHITE, 2 * abs(black))
    for picture in pictures:
        for place in places:
            row, column = np.rint(np.array(place) / STEP).astype(int) + len(picture) // 2
            near = picture[max(row - 2, 0) : row + 3, max(column - 2, 0) : column + 3]
            if np.isfinite(near).any():
                white = max(white, float(np.nanmax(near)))
    found = []
    for picture in pictures:
        shade = np.arcsinh((picture - black) / SOFT) / np.arcsinh((white - black) / SOFT)
        shade = np.where(np.isfinite(picture), np.clip(shade, 0, 1), UNSEEN)
        found.append(encode(np.rint(255 * shade[::-1]).astype(np.uint8)))
    return found


def _image(name: str, content: bytes) -> str:
    data = b64encode(content).decode()
    return (
        f"<image id='{name}' width='1' height='1' preserveAspectRatio='none' "
        f"href='data:image/png;base64,{data}'/>"
    )


def _window(corner: tuple[float, float], side: int, content: Sequence[str]) -> list[str]:
    x, y = corner
    return [f"<svg x='{x}' y='{y}' width='{side}' height='{side}'>", *content, "</svg>"]


def _path(view: View, places: Sequence[Place]) -> list[str]:
    """Return the places of the target at all visits, joined by a line, if it moves."""
    points = [view.at(place) for place in places]
    if not points or np.max(np.ptp(places, axis=0)) < STILL:
        return []
    line = " ".join(f"{x:.1f},{y:.1f}" for x, y in points)
    return [
        f"<polyline points='{line}' fill='none' stroke='{MARK}' stroke-width='1.2'/>",
        *(f"<circle cx='{x:.1f}' cy='{y:.1f}' r='2.2' fill='{MARK}'/>" for x, y in points),
    ]


def _frame(view: View, visits: Sequence[Shown], name: str = "") -> list[str]:
    """Return four corners around the target. In a film they have a name and go with it."""
    first = next((visit.place for visit in visits if visit.place), None)
    return _corners(view, first, f"class='{name}'" if name else "") if first else []


def _corners(view: View, place: Place, more: str = "") -> list[str]:
    reach = max(MARKED * view.side / view.wide, 9)
    bit = 0.55 * reach
    corners = "".join(
        f"M{i * reach:.1f} {j * bit:.1f}V{j * reach:.1f}H{i * bit:.1f}"
        for i in (-1, 1)
        for j in (-1, 1)
    )
    x, y = view.at(place)
    style = f"fill='none' stroke='{MARK}' stroke-width='1.5'"
    return [f"<path d='{corners}' transform='translate({x:.1f} {y:.1f})' {more} {style}/>"]


def _outline(view: View, inner: View) -> str:
    """Return a thin square around the part that the picture below shows larger."""
    side = view.side * inner.wide / view.wide
    x, y = view.at(inner.middle)
    return (
        f"<rect x='{x - side / 2:.1f}' y='{y - side / 2:.1f}' width='{side:.1f}' "
        f"height='{side:.1f}' fill='none' stroke='#fff' stroke-opacity='0.55'/>"
    )


def _scale_bar(view: View) -> list[str]:
    """Return a line of a round length, with its length."""
    long = max((s for s in SCALES if s < 0.4 * view.wide), default=SCALES[0])
    x, y, end = 14, view.side - 14, 14 + long * view.side / view.wide
    # A dark line below the light one, so that it can be read on every picture.
    return [
        f"<path d='M{x} {y}H{end:.1f}' stroke='#000' stroke-opacity='0.55' stroke-width='5'/>",
        f"<path d='M{x} {y}H{end:.1f}' stroke='#fff' stroke-width='2'/>",
        _on_picture(x, y - 8, f"{long}″" if long < 60 else f"{long // 60}′"),
    ]


def _on_picture(x: float, y: float, text: str) -> str:
    """Return a light text with a dark edge."""
    edge = "stroke='#000' stroke-opacity='0.55' stroke-width='3' paint-order='stroke'"
    return write(x, y, text, "#fff", 13, edge)


def _movement(visits: Sequence[Shown], views: Sequence[View]) -> str:
    """Return the rules for the fading and for the marks that go with the target.

    Each visit fades in over the one before, which stays until it is covered. So the picture never
    gets darker in between. The first one lies below all others.
    """
    each, count = HOLD + FADE, len(visits)
    every = each * count

    def share(time: float) -> str:
        return f"{100 * time / every:.2f}%"

    calm = ".moving{display:none}.still{display:inline}"
    rules = [
        f".still{{display:none}}@media(prefers-reduced-motion:reduce){{{calm}}}",
        "svg:hover *{animation-play-state:paused!important}",
    ]
    for v in range(count) if count > 1 else ():
        start, end = v * each, (v + 1) * each
        # Texts and marks of time change at once, half-way through the fading.
        now, then = share(max(start - FADE / 2, 0)), share(end - FADE / 2)
        rules.append(
            f"@keyframes n{v}{{0%,{now}{{opacity:{int(v == 0)}}}{now},{then}{{opacity:1}}"
            f"{then},{share(every - FADE / 2)}{{opacity:0}}"
            f"{share(every - FADE / 2)},100%{{opacity:{int(v == 0)}}}}}"
            f"text.v{v},path.v{v}{{animation:n{v} {every:g}s step-end infinite}}"
        )
        if v == 0:
            continue
        last = f"{share(end - FADE)}{{opacity:1}}100%{{opacity:0}}"
        covered = f"{share(end)}{{opacity:1}}{share(end + 0.01)},100%{{opacity:0}}"
        rules.append(
            f"@keyframes k{v}{{0%,{share(start - FADE)}{{opacity:0}}{share(start)}{{opacity:1}}"
            f"{last if v == count - 1 else covered}}}"
            f"use.v{v}{{animation:k{v} {every:g}s linear infinite}}"
        )
    for key, view in zip(("f", "c"), views, strict=True) if count > 1 else ():
        steps = []
        for v, visit in enumerate([*visits, visits[0]]):
            place = (
                visit.place
                or min(
                    (other for other in visits if other.place),
                    key=lambda other: abs(other.first - visit.first),
                    default=visit,
                ).place
            )
            if place is None:
                break
            x, y = view.at(place)
            seen = (
                f"transform:translate({x:.1f}px,{y:.1f}px);opacity:{int(visit.place is not None)}"
            )
            until = "" if v == count else f",{share((v + 1) * each - FADE)}"
            steps.append(f"{share(v * each)}{until}{{{seen}}}")
        if steps:
            rules.append(
                f"@keyframes t{key}{{{''.join(steps)}}}"
                f".t{key}{{animation:t{key} {every:g}s ease-in-out infinite}}"
            )
    return "".join(rules)


def _time_line(visits: Sequence[Shown], left: float, right: float, y: float) -> list[str]:
    """Return a line of time with the visits where they really are."""
    start, end = visits[0].first, max(visits[-1].last, visits[0].first + 1)

    def at(time: float) -> float:
        return left + (right - left) * (time - start) / (end - start)

    parts = [f"<path d='M{left} {y}H{right}' stroke='{LINES}' stroke-width='2'/>"]
    for time, text in _ticks(start, end):
        x = at(time)
        parts.append(f"<path d='M{x:.1f} {y - 4}V{y + 4}' stroke='{QUIET}'/>")
        near = "start" if x < left + 40 else "end" if x > right - 40 else "middle"
        parts.append(write(x, y + 20, text, QUIET, 12, f"text-anchor='{near}'"))
    for v, visit in enumerate(visits):
        a = at(visit.first)
        way = f"M{a:.1f} {y}H{max(at(visit.last), a + 4):.1f}"
        parts.append(f"<path d='{way}' stroke='{QUIET}' stroke-width='4'/>")
        now = f"class='v{v}' opacity='{int(v == 0)}'"
        parts.append(f"<path d='{way}' stroke='{MARK}' stroke-width='8' {now}/>")
    return parts


def _ticks(start: float, end: float) -> list[tuple[float, str]]:
    """Return round moments between two times, each with its name."""
    if end - start < SHORT:
        step = next(s for s in (1, 2, 5, 10, 20) if (end - start) / s <= MOST_TICKS)
        times = np.arange(np.ceil(start), end, step).tolist()
        days = [Time(time, format="mjd").to_datetime() for time in times]
        return [(time, f"{day.day} {day:%b}") for time, day in zip(times, days, strict=True)]
    first, last = (Time(time, format="mjd").to_datetime().year for time in (start, end))
    names = [(month, year) for year in range(first, last + 1) for month in (1, 4, 7, 10)]
    found = [
        (float(Time(f"{year}-{month:02d}-01").mjd), f"{date(year, month, 1):%b %Y}")
        for month, year in names
    ]
    inside = [(time, name) for time, name in found if start <= time <= end]
    return inside[:: -(-len(inside) // MOST_TICKS) or 1]
