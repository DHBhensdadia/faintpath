"""Draw a place in all six detectors, arranged as they sit in the telescope.

Detectors 1 to 3 are in one row and 4 to 6 in the other. Those above each other look at the same sky
at the same moment. Under each picture is a ruler of its wavelengths with a line for every image, so
one can see which colours the picture is made of.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from html import escape

import numpy as np
from numpy.typing import NDArray

from faintpath.drawing import FONT, INK, PAPER, QUIET, write
from faintpath.pictures import SOFT, encode
from faintpath.sky_window import (
    Place,
    View,
    corners,
    image,
    on_picture,
    scale_bar,
    window,
)
from faintpath.spectrum import RANGES

SIDE, GAP, EDGE = 312, 18, 34
"""Side of a picture, space between two columns, and around everything."""
TOP, RULER = 112, 62
"""Space above the first row, and under each picture for its ruler."""
WHITEST = 0.998
"""This share of all places is darker than white, if the target is not brighter."""
LEAST_WHITE = 60.0
"""White has at least this many times the usual noise."""
UNSEEN = 58
"""Shade of places that no image shows, from 0 to 255."""


@dataclass(frozen=True)
class Look:
    """What one detector sees."""

    detector: int
    light: NDArray[np.float64]
    """Light in µJy of a point whose middle is as bright as each place. The first row is in the
    south. NaN where nothing was measured."""
    noise: float
    wavelengths: Sequence[float]
    """Of each image, in the middle of the field, in µm."""
    words: str
    """Written into the picture."""


def draw_detectors(name: str, about: str, looks: Sequence[Look], place: Place | None) -> str:
    """Return an SVG drawing with a picture for each detector.

    Parameters
    ----------
    name, about
        Of the target, and one line about it.
    looks
        What the detectors see. Those that saw nothing are left out.
    place
        Where the target is, in arcseconds to the north and west of the middle.
    """
    points = len(looks[0].light)
    view, step = View.whole(points, SIDE), SIDE + GAP
    rows = sorted({(look.detector - 1) // 3 for look in looks})
    width, height = 2 * EDGE + 3 * step - GAP, TOP + len(rows) * (SIDE + RULER) + 58
    images, parts = [], []
    for look, picture in zip(looks, _greys(looks, view, place), strict=True):
        row, column = divmod(look.detector - 1, 3)
        x, y = EDGE + column * step, TOP + rows.index(row) * (SIDE + RULER)
        images.append(image(f"d{look.detector}", picture))
        shown = [view.show(f"d{look.detector}", points)]
        if place:
            shown += corners(view, place)
        shown.append(on_picture(12, 24, str(look.detector)))
        shown.append(on_picture(12, SIDE - 12, look.words))
        if look is looks[0]:
            # The bar stands at the right, because the words are at the left.
            bar = "".join(scale_bar(view))
            shown.append(f"<g transform='translate({0.52 * SIDE:.0f} 0)'>{bar}</g>")
        parts += [*window((x, y), SIDE, shown), *_ruler(look, x, y + SIDE + 10)]
    return "\n".join(
        [
            f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 {width} {height}' {FONT}>",
            f"<title>{escape(name)} in the detectors of SPHEREx</title>",
            f"<defs>{''.join(images)}</defs>",
            f"<rect width='{width}' height='{height}' fill='{PAPER}'/>",
            write(EDGE, 44, name, INK, 22, "font-weight='600'"),
            write(EDGE, 68, about, QUIET, 12),
            *parts,
            write(
                EDGE,
                height - 36,
                "The same shade is the same light in all pictures. North is up, east is left. "
                "Pictures above each other were taken at the same moments.",
                QUIET,
                12,
            ),
            write(
                EDGE,
                height - 18,
                "Rulers: the wavelengths of the detector in µm, with a line for every image.",
                QUIET,
                12,
            ),
            "</svg>\n",
        ]
    )


def _greys(looks: Sequence[Look], view: View, place: Place | None) -> list[bytes]:
    """Return a PNG file for each detector. All have the same shades for the same light."""
    unit = float(np.median([look.noise for look in looks]))
    parts = [view.cut(look.light).ravel() for look in looks]
    whole = np.concatenate([part[np.isfinite(part)] for part in parts])
    white = max(LEAST_WHITE * unit, float(np.quantile(whole, WHITEST)) if len(whole) else 0.0)
    if place:
        for look in looks:
            north, west = view.point(place, len(look.light))
            near = look.light[max(north - 2, 0) : north + 3, max(west - 2, 0) : west + 3]
            white = max(white, float(np.nanmax(near)) if np.isfinite(near).any() else 0.0)
    found = []
    for look in looks:
        light = np.maximum(np.nan_to_num(look.light), 0) / unit
        shade = np.clip(np.arcsinh(light / SOFT) / np.arcsinh(white / unit / SOFT), 0, 1)
        grey = np.where(np.isfinite(look.light), np.rint(255 * shade), UNSEEN)
        found.append(encode(grey[::-1].astype(np.uint8)))
    return found


def _ruler(look: Look, x: float, y: float) -> list[str]:
    """Return the wavelengths of a detector as a ruler, with a line for each image."""
    first, last = RANGES[look.detector - 1]
    half = (last / first) ** (0.5 / 16)
    ends = np.log([first / half, last * half])
    across = x + SIDE * (np.log(look.wavelengths) - ends[0]) / (ends[1] - ends[0])
    inside = across[(across >= x) & (across <= x + SIDE)]
    lines = "".join(f"M{place:.1f} {y}v9" for place in inside.tolist())
    return [
        f"<path d='M{x} {y + 9.5}h{SIDE}' stroke='{QUIET}' stroke-width='1'/>",
        f"<path d='{lines}' stroke='{INK}' stroke-width='1' stroke-opacity='0.7'/>",
        write(x, y + 25, f"{np.exp(ends[0]):.2f}", QUIET, 11),
        write(
            x + SIDE / 2,
            y + 25,
            f"{len(look.wavelengths)} images",
            QUIET,
            11,
            "text-anchor='middle'",
        ),
        write(x + SIDE, y + 25, f"{np.exp(ends[1]):.2f}", QUIET, 11, "text-anchor='end'"),
    ]
