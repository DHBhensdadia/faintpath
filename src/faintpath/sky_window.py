"""Parts of drawings that show the sky: a view of a field, marks on it, and a scale bar."""

from base64 import b64encode
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from faintpath.drawing import write
from faintpath.spectrum import RANGES
from faintpath.stack import STEP

MARK = "#ffb000"
"""Colour of everything that points at the target."""
MARKED = 9.0
"""Arcseconds from the middle of the target to its mark."""
SCALES = 10, 30, 60, 120, 300
"""Possible lengths of the scale bar in arcseconds."""
Place = tuple[float, float]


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

    @staticmethod
    def point(place: Place, points: int) -> tuple[int, int]:
        """Return row and column of a place in a picture with so many points in a row."""
        row, column = (round(part / STEP) + points // 2 for part in place)
        return row, column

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


def image(name: str, content: bytes) -> str:
    """Return a PNG file as an element that a view can show."""
    data = b64encode(content).decode()
    return (
        f"<image id='{name}' width='1' height='1' preserveAspectRatio='none' "
        f"href='data:image/png;base64,{data}'/>"
    )


def window(corner: tuple[float, float], side: int, content: Sequence[str]) -> list[str]:
    """Return a square part of the drawing. What is outside of it is not shown."""
    x, y = corner
    return [f"<svg x='{x}' y='{y}' width='{side}' height='{side}'>", *content, "</svg>"]


def corners(view: View, place: Place, more: str = "") -> list[str]:
    """Return four corners around the target."""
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


def scale_bar(view: View) -> list[str]:
    """Return a line of a round length, with its length."""
    long = max((s for s in SCALES if s < 0.4 * view.wide), default=SCALES[0])
    x, y, end = 14, view.side - 14, 14 + long * view.side / view.wide
    # A dark line below the light one, so that it can be read on every picture.
    return [
        f"<path d='M{x} {y}H{end:.1f}' stroke='#000' stroke-opacity='0.55' stroke-width='5'/>",
        f"<path d='M{x} {y}H{end:.1f}' stroke='#fff' stroke-width='2'/>",
        on_picture(x, y - 8, f"{long}″" if long < 60 else f"{long // 60}′"),
    ]


def on_picture(x: float, y: float, text: str) -> str:
    """Return a light text with a dark edge."""
    edge = "stroke='#000' stroke-opacity='0.55' stroke-width='3' paint-order='stroke'"
    return write(x, y, text, "#fff", 13, edge)


def colours(detector: int) -> str:
    """Return the name of a detector and its wavelengths."""
    low, high = RANGES[detector - 1]
    return f"Detector {detector}, {low:.2f} to {high:.2f} µm"
