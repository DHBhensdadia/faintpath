"""Write pictures without a graphics library."""

import struct
import zlib
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

SOFT = 2.0
"""Light up to this many σ is shown evenly, and more light more and more compressed."""
DARKEST, BRIGHTEST = -4.0, 300.0
"""Light in σ that is shown black and white."""
BORDER = 0.35
"""Brightness of the lines between pictures and of places without any image."""


def shades(light: NDArray[np.float64], noise: float) -> NDArray[np.float64]:
    """Return a brightness from 0 to 1, so that faint noise and bright stars are both visible.

    Parameters
    ----------
    light
        Any values. NaN becomes the brightness of the border.
    noise
        Their usual uncertainty.
    """
    low, high = np.arcsinh(np.array([DARKEST, BRIGHTEST]) / SOFT)
    shade = np.clip((np.arcsinh(light / noise / SOFT) - low) / (high - low), 0, 1)
    return np.where(np.isfinite(light), shade, BORDER)


def write_png(path: Path, rows: list[list[NDArray[np.float64]]], width: int = 480) -> None:
    """Write pictures side by side into one PNG file, as `png` describes."""
    path.write_bytes(png(rows, width))


def png(rows: list[list[NDArray[np.float64]]], width: int = 480) -> bytes:
    """Return the content of a PNG file with pictures side by side.

    Parameters
    ----------
    rows
        Square pictures of the same size with values from 0 to 1. Their first row is at the
        bottom.
    width
        Least number of pixels for each picture. Every value becomes a small square.
    """
    each = -(-width // len(rows[0][0]))
    side, gap = each * len(rows[0][0]), 8
    whole = np.full([gap + count * (side + gap) for count in (len(rows), len(rows[0]))], BORDER)
    for r, row in enumerate(rows):
        for c, picture in enumerate(row):
            top, left = gap + r * (side + gap), gap + c * (side + gap)
            large = np.kron(picture[::-1], np.ones((each, each)))
            whole[top : top + side, left : left + side] = large
    return encode(np.rint(255 * whole).astype(np.uint8))


def encode(numbers: NDArray[np.uint8], palette: NDArray[np.uint8] | None = None) -> bytes:
    """Return the content of a PNG file, a pixel for each number.

    Parameters
    ----------
    numbers
        The first row is at the top.
    palette
        Red, green and blue for each number. Without it, 0 is black and 255 is white.
    """
    lines = np.pad(numbers, ((0, 0), (1, 0))).tobytes()  # each line begins with its filter, 0

    def chunk(kind: bytes, content: bytes) -> bytes:
        check = zlib.crc32(kind + content)
        return struct.pack(">I", len(content)) + kind + content + struct.pack(">I", check)

    colours = 0 if palette is None else 3
    header = struct.pack(">IIBBBBB", numbers.shape[1], numbers.shape[0], 8, colours, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + (b"" if palette is None else chunk(b"PLTE", palette.tobytes()))
        + chunk(b"IDAT", zlib.compress(lines, 9))
        + chunk(b"IEND", b"")
    )
