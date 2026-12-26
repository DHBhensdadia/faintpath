"""Draw the limits of a search as an SVG file: size against distance, and a map of the field."""

from html import escape

import numpy as np
from numpy.typing import NDArray

from faintpath.drawing import FILL, FONT, INK, LINES, PAPER, QUIET, write
from faintpath.interiors import SMALLEST_GAS, size
from faintpath.light import AB_ZERO
from faintpath.limits import MOST, TRIED, Limits
from faintpath.reflection import KINDS

WIDTH, PANEL, HEIGHT = 960, 256, 220
"""Size of the drawing, and of one panel."""
LEFT, TOP, GAP, BELOW = 52, 104, 48, 74
"""Space around the panels, between their columns, and between their rows."""
SMALLEST, LARGEST = 0.1, 12.0
"""Radii at the lower and upper edge, in radii of the Earth."""
SIZES = 0.1, 0.3, 1, 3, 10
KNOWN = {"Pluto": 0.186, "Earth": 1.0, "Neptune": 3.865}
"""Radii of worlds that everybody knows."""
DISTANCES = 30, 50, 100, 200, 300, 500, 1000, 2000
FAINT, STRONG = (198, 219, 245), (13, 63, 124)
"""Colours of the places with the lowest and the highest limit."""
CENTRED = "text-anchor='middle'"
END = "text-anchor='end'"


def draw_limits(title: str, limits: Limits, side: float) -> str:
    """Return an SVG drawing with a panel for each kind of planet, and a map of the field.

    Parameters
    ----------
    title
        Written above the drawing.
    limits
        As measured.
    side
        Side length of the field in arcseconds.
    """
    height = TOP + 2 * HEIGHT + BELOW + 56
    parts = [
        f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 {WIDTH} {height}' {FONT}>",
        f"<title>{escape(title)}</title>",
        f"<rect width='{WIDTH}' height='{height}' fill='{PAPER}'/>",
        write(LEFT, 28, title, INK, 16, "font-weight='600'"),
        *_legend(),
    ]
    for k, name in enumerate(KINDS):
        parts += _sizes(name, limits, *_corner(k))
    parts += _map(limits, side, *_corner(len(KINDS)))
    return "\n".join([*parts, "</svg>\n"])


def _corner(number: int) -> tuple[int, int]:
    """Return the upper left corner of a panel."""
    row, column = divmod(number, 3)
    return LEFT + column * (PANEL + GAP), TOP + row * (HEIGHT + BELOW)


def _legend() -> list[str]:
    """Return what the areas mean."""
    entries = (
        ("0.75", "9 of 10 found, also the darkest"),
        ("0.28", "9 of 10 found, if bright for its kind"),
        ("0", "less than 9 of 10 found"),
    )
    parts = []
    for k, (strength, words) in enumerate(entries):
        x = LEFT + k * 270
        parts.append(
            f"<rect x='{x}' y='46' width='14' height='14' fill='{FILL}' "
            f"fill-opacity='{strength}' stroke='{QUIET}' stroke-width='0.6'/>"
        )
        parts.append(write(x + 21, 57, words, QUIET, 12))
    return parts


def _sizes(name: str, limits: Limits, left: int, top: int) -> list[str]:
    """Return the panel of one kind: which sizes are found at which distance."""
    ends = np.log(limits.searched)
    edges = np.log([SMALLEST, LARGEST])

    def across(distance: NDArray[np.float64]) -> NDArray[np.float64]:
        return left + PANEL * (np.log(distance) - ends[0]) / (ends[1] - ends[0])

    def down(radius: NDArray[np.float64]) -> NDArray[np.float64]:
        high = np.clip((np.log(radius) - edges[0]) / (edges[1] - edges[0]), 0, 1)
        return top + HEIGHT * (1 - high)

    distance = np.geomspace(*limits.searched, TRIED)
    bright, dark = (
        down(limits.smallest(f"{name}, {end}", distance, MOST)) for end in ("brightest", "darkest")
    )
    x = across(distance)
    parts = [write(left, top - 9, name, INK, 13, "font-weight='600'")]
    parts.append(_area(x, np.full(len(x), top), dark, "0.75"))
    parts.append(_area(x, dark, bright, "0.28"))
    if KINDS[name].gas:
        y = float(down(np.array(size(SMALLEST_GAS, gas=True)[0])))
        parts.append(
            f"<rect x='{left}' y='{y:.1f}' width='{PANEL}' height='{top + HEIGHT - y:.1f}' "
            f"fill='{LINES}'/>"
        )
        parts.append(write(left + 8, top + HEIGHT - 8, "too small to keep its gas", QUIET, 11))
    for radius in SIZES:
        y = float(down(np.array(radius)))
        parts.append(f"<path d='M{left} {y:.1f}h{PANEL}' stroke='{LINES}' stroke-opacity='0.6'/>")
        parts.append(write(left - 7, y + 4, f"{radius:g}", QUIET, 11, END))
    for world, radius in KNOWN.items():
        y = float(down(np.array(radius)))
        parts.append(f"<path d='M{left} {y:.1f}h{PANEL}' stroke='{INK}' stroke-dasharray='2 4'/>")
        parts.append(write(left + PANEL - 4, y - 4, world, INK, 11, END))
    shown = [d for d in DISTANCES if limits.searched[0] <= d <= limits.searched[1]]
    for place, d in zip(across(np.array(shown, float)).tolist(), shown, strict=True):
        parts.append(f"<path d='M{place:.1f} {top + HEIGHT}v4' stroke='{QUIET}'/>")
        parts.append(write(place, top + HEIGHT + 17, f"{d}", QUIET, 11, CENTRED))
    parts.append(
        f"<rect x='{left}' y='{top}' width='{PANEL}' height='{HEIGHT}' fill='none' "
        f"stroke='{QUIET}' stroke-width='0.6'/>"
    )
    words = "distance in AU, radius in Earth radii"
    parts.append(write(left + PANEL / 2, top + HEIGHT + 34, words, QUIET, 11, CENTRED))
    return parts


def _area(
    x: NDArray[np.float64], upper: NDArray[np.float64], lower: NDArray[np.float64], strength: str
) -> str:
    """Return the area between two lines."""
    corners = [*zip(x, upper, strict=True), *zip(x[::-1], lower[::-1], strict=True)]
    points = " ".join(f"{a:.1f},{b:.1f}" for a, b in corners)
    return f"<polygon points='{points}' fill='{FILL}' fill-opacity='{strength}'/>"


def _map(limits: Limits, field: float, left: int, top: int) -> list[str]:
    """Return the field with a dot for each planet. Its colour tells how faint it may be."""
    with np.errstate(divide="ignore"):
        faintest = AB_ZERO - 2.5 * np.log10(limits.needed[0])
    known = np.isfinite(faintest)
    low, high = np.quantile(faintest[known], [0.03, 0.97]) if known.any() else (0.0, 1.0)
    side = HEIGHT
    parts = [write(left, top - 9, "Where in the field", INK, 13, "font-weight='600'")]
    parts.append(
        f"<rect x='{left}' y='{top}' width='{side}' height='{side}' fill='none' "
        f"stroke='{QUIET}' stroke-width='0.6'/>"
    )
    x = left + side * (0.5 + limits.places[:, 1] / field)
    y = top + side * (0.5 - limits.places[:, 0] / field)
    for a, b, limit in zip(x.tolist(), y.tolist(), faintest.tolist(), strict=True):
        if np.isfinite(limit):
            share = float(np.clip((limit - low) / max(high - low, 1e-9), 0, 1))
            parts.append(
                f"<circle cx='{a:.1f}' cy='{b:.1f}' r='5' fill='{_colour(share)}' "
                f"stroke='{PAPER}'><title>V {limit:.2f}</title></circle>"
            )
        elif limit == -np.inf:
            parts.append(
                f"<path d='M{a - 4:.1f} {b - 4:.1f}l8 8m0 -8l-8 8' stroke='{INK}' "
                f"stroke-width='1.6'><title>never found</title></path>"
            )
    beside = left + side + 12
    parts.append(write(beside, top + 10, f"V {high:.1f}", QUIET, 11))
    for k in range(12):
        parts.append(
            f"<rect x='{beside}' y='{top + 18 + 8 * k}' width='12' height='8' "
            f"fill='{_colour(1 - k / 11)}'/>"
        )
    parts.append(write(beside, top + 130, f"V {low:.1f}", QUIET, 11))
    words = f"{field / 60:.0f} arcminutes, north is up, east is left"
    parts.append(write(left + side / 2, top + side + 17, words, QUIET, 11, CENTRED))
    words = "faintest planet found on each path (cross: none)"
    parts.append(write(left + side / 2, top + side + 34, words, QUIET, 11, CENTRED))
    return parts


def _colour(share: float) -> str:
    """Return a colour between the one for the lowest and the one for the highest limit."""
    mixed = (round(a + share * (b - a)) for a, b in zip(FAINT, STRONG, strict=True))
    return "#" + "".join(f"{one:02x}" for one in mixed)
