"""Draw ranges of light against wavelength as an SVG file, without a graphics library."""

from collections.abc import Sequence
from dataclasses import dataclass
from html import escape

import numpy as np
from numpy.typing import NDArray

WIDTH, HEIGHT = 860, 118
"""Size of the drawing, and height of one panel."""
LEFT, RIGHT, TOP, BOTTOM, GAP = 64, 20, 100, 50, 32
"""Space around the panels and between them."""
FAINTEST = 32.0
"""Magnitude at the lower edge. Nothing below it can be seen by any telescope of today."""
TICKS = 0.55, 0.75, 1, 1.5, 2, 3, 4, 5
"""Marked wavelengths in µm."""
PAPER, INK, QUIET, LINES, FILL = "#ffffff", "#1f2430", "#5b6272", "#e3e6ec", "#2a78d6"
FONT = "font-family='system-ui, -apple-system, Segoe UI, Helvetica, Arial, sans-serif'"


@dataclass(frozen=True)
class Panel:
    """The range of one kind of planet."""

    name: str
    meaning: str
    brightest: NDArray[np.float64]
    """Magnitude at each wavelength. NaN where it is not known."""
    faintest: NDArray[np.float64]


def draw_ranges(
    title: str,
    wavelength: NDArray[np.float64],
    panels: Sequence[Panel],
    detectors: NDArray[np.float64],
) -> str:
    """Return an SVG drawing with one panel for each range, all with the same scales.

    Parameters
    ----------
    title
        Written above the drawing.
    wavelength
        In µm, for all panels.
    panels
        From top to bottom.
    detectors
        First and last wavelength of each detector, marked above the first panel.
    """
    top = 2 * np.floor(min(np.nanmin(panel.brightest) for panel in panels) / 2)
    ends = np.log([wavelength[0], detectors[-1, -1]])
    end, below = WIDTH - RIGHT, TOP + len(panels) * (HEIGHT + GAP) - GAP

    def across(wave: NDArray[np.float64]) -> NDArray[np.float64]:
        return LEFT + (end - LEFT) * (np.log(wave) - ends[0]) / (ends[1] - ends[0])

    centred = "text-anchor='middle'"
    parts = [
        f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 {WIDTH} {below + BOTTOM}' {FONT}>",
        f"<title>{escape(title)}</title>",
        f"<rect width='{WIDTH}' height='{below + BOTTOM}' fill='{PAPER}'/>",
        write(LEFT, 26, title, INK, 16, "font-weight='600'"),
        write(end, 26, "AB magnitude, brighter is up", QUIET, 12, "text-anchor='end'"),
        write((LEFT + end) / 2, below + 38, "wavelength in µm", QUIET, 12, centred),
    ]
    for k, (a, b) in enumerate(across(detectors).tolist(), 1):
        parts.append(f"<path d='M{a + 1:.1f} 62H{b - 1:.1f}' stroke='{QUIET}' stroke-width='2'/>")
        label = "detector 1" if k == 1 else str(k)
        parts.append(write((a + b) / 2, 55, label, QUIET, 12, centred))
    ticks = across(np.array(TICKS)).tolist()
    for x, tick in zip(ticks, TICKS, strict=True):
        parts.append(write(x, below + 18, f"{tick:g}", QUIET, 12, centred))
    for k, panel in enumerate(panels):
        parts += _panel(panel, across(wavelength), ticks, TOP + k * (HEIGHT + GAP), top)
    return "\n".join([*parts, "</svg>\n"])


def _panel(
    panel: Panel, x: NDArray[np.float64], ticks: list[float], above: int, top: float
) -> list[str]:
    """Return the parts of one panel: lines, the range, and what it means."""
    end = WIDTH - RIGHT

    def down(magnitude: NDArray[np.float64]) -> NDArray[np.float64]:
        return above + HEIGHT * np.clip((magnitude - top) / (FAINTEST - top), 0, 1)

    levels = np.arange(top, FAINTEST + 0.1, 4)
    parts = [f"<path d='M{x:.1f} {above}V{above + HEIGHT}' stroke='{LINES}'/>" for x in ticks]
    for y, level in zip(down(levels).tolist(), levels, strict=True):
        parts.append(f"<path d='M{LEFT} {y:.1f}H{end}' stroke='{LINES}'/>")
        parts.append(write(LEFT - 8, y + 4, f"{level:g}", QUIET, 12, "text-anchor='end'"))
    known = np.isfinite(panel.brightest) & ~np.isnan(panel.faintest) & (x < end + 0.1)
    upper, lower = down(panel.brightest[known]), down(panel.faintest[known])
    corners = [*zip(x[known], upper, strict=True), *zip(x[known][::-1], lower[::-1], strict=True)]
    points = " ".join(f"{a:.1f},{b:.1f}" for a, b in corners)
    parts.append(
        f"<polygon points='{points}' fill='{FILL}' fill-opacity='0.35' stroke='{FILL}' "
        "stroke-width='1.2' stroke-linejoin='round'/>"
    )
    name = f"<tspan font-weight='600' fill='{INK}'>{escape(panel.name)}</tspan>"
    place = f"x='{LEFT}' y='{above - 7}' font-size='13' fill='{QUIET}'"
    parts.append(f"<text {place}>{name}  {escape(panel.meaning)}</text>")
    return parts


def write(x: float, y: float, text: str, colour: str, size: int, more: str = "") -> str:
    """Return a text at a place of the drawing."""
    place = f"x='{x:.1f}' y='{y:.1f}' font-size='{size}' fill='{colour}'"
    return f"<text {place} {more}>{escape(text)}</text>"
