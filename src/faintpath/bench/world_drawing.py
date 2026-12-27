"""Draw how often known bodies were found, against how bright they are for their visit."""

from collections.abc import Sequence
from html import escape

import numpy as np
from scipy.stats import beta

from faintpath.bench.world_report import Row
from faintpath.drawing import FILL, FONT, INK, LINES, PAPER, QUIET, write
from faintpath.light import AB_ZERO
from faintpath.limits import HALF

WIDTH, HEIGHT = 860, 470
"""Size of the drawing."""
LEFT, RIGHT, TOP, BOTTOM = 64, 830, 96, 400
"""Borders of the panel."""
FAINT, BRIGHT = -1.0, 2.5
"""Ends of the scale in magnitudes, counted from the brightness at which half of the planets are
found. Bodies beyond are drawn at the end."""
TOGETHER = 20
"""Usual number of visits that are one point."""
TITLE = "Known bodies found by the search, against their brightness"
CENTRED, END = "text-anchor='middle'", "text-anchor='end'"


def brighter(row: Row) -> float:
    """Return how many magnitudes a body is brighter than the limit of its visit."""
    limits, light = row.result.outcome.limits, row.expected[0]
    if limits is None or not light > 0:
        return FAINT
    limit = limits.magnitude(HALF)[0]
    return float(np.clip(limit - (AB_ZERO - 2.5 * np.log10(light)), FAINT, BRIGHT))


def draw(rows: Sequence[Row]) -> str:
    """Return an SVG drawing of all visits that have a chance."""
    rows = sorted((row for row in rows if not np.isnan(row.chance)), key=brighter)
    parts = [
        f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 {WIDTH} {HEIGHT}' {FONT}>",
        f"<title>{escape(TITLE)}</title>",
        f"<rect width='{WIDTH}' height='{HEIGHT}' fill='{PAPER}'/>",
        write(LEFT, 28, TITLE, INK, 16, "font-weight='600'"),
        *_legend(),
        *_scales(),
    ]
    for row in rows:
        x, words = _across(brighter(row)), "found" if row.found else "not found"
        one = row.truth.appearance
        y = TOP - 14 if row.found else BOTTOM + 4
        parts.append(
            f"<path d='M{x:.1f} {y}v10' stroke='{INK}' stroke-opacity='0.45'>"
            f"<title>{escape(one.name)}, {one.day}: {words}</title></path>"
        )
    groups = np.array_split(np.arange(len(rows)), max(round(len(rows) / TOGETHER), 1))
    stated, dots = [], []
    for group in groups if rows else []:
        some = [rows[k] for k in group]
        x = _across(float(np.mean([brighter(row) for row in some])))
        count = sum(row.found for row in some)
        stated.append((x, _down(float(np.mean([row.chance for row in some])))))
        low, high = beta.ppf([0.16, 0.84], count + 0.5, len(some) - count + 0.5)
        y = _down(count / len(some))
        dots.append(
            f"<path d='M{x:.1f} {_down(low):.1f}V{_down(high):.1f}' stroke='{INK}' "
            f"stroke-width='1.4'/><circle cx='{x:.1f}' cy='{y:.1f}' r='5' fill='{INK}' "
            f"stroke='{PAPER}' stroke-width='2'><title>{count} of {len(some)}</title></circle>"
        )
    line = " ".join(f"{x:.1f},{y:.1f}" for x, y in stated)
    parts.append(
        f"<polyline points='{line}' fill='none' stroke='{FILL}' stroke-width='2.5' "
        "stroke-linejoin='round'/>"
    )
    return "\n".join([*parts, *dots, "</svg>\n"])


def _across(magnitude: float) -> float:
    return LEFT + (RIGHT - LEFT) * (magnitude - FAINT) / (BRIGHT - FAINT)


def _down(share: float) -> float:
    return BOTTOM - (BOTTOM - TOP) * share


def _legend() -> list[str]:
    """Return what line, points and marks mean."""
    return [
        f"<path d='M{LEFT} 53h24' stroke='{FILL}' stroke-width='2.5'/>",
        write(LEFT + 32, 57, "stated before, from synthetic planets", QUIET, 12),
        f"<path d='M{LEFT + 282} 45v16' stroke='{INK}' stroke-width='1.4'/>",
        f"<circle cx='{LEFT + 282}' cy='53' r='5' fill='{INK}' stroke='{PAPER}' stroke-width='2'/>",
        write(LEFT + 296, 57, f"really found, about {TOGETHER} visits each", QUIET, 12),
        f"<path d='M{LEFT + 530} 48v10' stroke='{INK}' stroke-opacity='0.45'/>",
        write(LEFT + 540, 57, "one visit: above found, below not found", QUIET, 12),
    ]


def _scales() -> list[str]:
    """Return the lines and numbers of both scales."""
    parts = []
    for share in (0, 0.25, 0.5, 0.75, 1):
        y = _down(share)
        parts.append(f"<path d='M{LEFT} {y:.1f}H{RIGHT}' stroke='{LINES}'/>")
        parts.append(write(LEFT - 8, y + 4, f"{100 * share:.0f} %", QUIET, 12, END))
    for magnitude in np.arange(FAINT, BRIGHT + 0.1, 0.5).tolist():
        x = _across(magnitude)
        text = "0" if magnitude == 0 else f"{magnitude:+.1f}".replace("-", "−")
        parts.append(write(x, BOTTOM + 32, text, QUIET, 12, CENTRED))
    parts.append(f"<path d='M{_across(0):.1f} {TOP}V{BOTTOM}' stroke='{LINES}'/>")
    words = "magnitudes brighter than the limit of the visit, where half of the planets are found"
    parts.append(write((LEFT + RIGHT) / 2, BOTTOM + 54, words, QUIET, 12, CENTRED))
    return parts
