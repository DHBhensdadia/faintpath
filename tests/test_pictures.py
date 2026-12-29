import struct
import zlib
from pathlib import Path

import numpy as np
import pytest

from faintpath.pictures import BORDER, encode, shades, write_png


def read_png(content: bytes) -> np.ndarray:
    """Return the numbers of a PNG file without filters, and check every part of it.

    With a palette, these are red, green and blue for each pixel.
    """
    assert content[:8] == b"\x89PNG\r\n\x1a\n"
    place, parts = 8, {}
    while place < len(content):
        size, kind = struct.unpack(">I4s", content[place : place + 8])
        body = content[place + 8 : place + 8 + size]
        (check,) = struct.unpack(">I", content[place + 8 + size : place + 12 + size])
        assert check == zlib.crc32(kind + body)
        parts[kind] = body
        place += 12 + size
    width, height, bits, colour = struct.unpack(">IIBB", parts[b"IHDR"][:10])
    assert (bits, colour) == (8, 3 if b"PLTE" in parts else 0)
    lines = np.frombuffer(zlib.decompress(parts[b"IDAT"]), np.uint8).reshape(height, width + 1)
    assert not lines[:, 0].any()
    if colour:
        return np.frombuffer(parts[b"PLTE"], np.uint8).reshape(-1, 3)[lines[:, 1:]]
    return lines[:, 1:]


def test_pictures_stand_side_by_side_with_north_up(tmp_path: Path):
    first, second = np.zeros((10, 10)), np.ones((10, 10))
    first[0, 3] = 1  # in the south

    write_png(tmp_path / "sky.png", [[first, second]], width=25)

    grey = read_png((tmp_path / "sky.png").read_bytes())
    assert grey.shape == (30 + 16, 60 + 24)
    assert (grey[:8] == round(255 * BORDER)).all()
    assert (grey[8:38, 46:76] == 255).all()
    left = grey[8:38, 8:38]
    assert (left[27:30, 9:12] == 255).all()
    assert left.sum() == 9 * 255


def test_noise_and_bright_stars_are_both_visible():
    dark, zero, noise, star, bright = shades(np.array([-1e9, 0, 2, 200, 1e9]), noise=2.0)

    assert (dark, bright) == (0, 1)
    assert 0.1 < zero < 0.35
    assert 0.05 < noise - zero < 0.15
    assert 0.7 < star < 0.95


def test_unknown_places_look_like_the_border():
    assert shades(np.array([np.nan]), noise=1.0) == pytest.approx(BORDER)


def test_a_picture_in_colours():
    numbers = np.array([[0, 1, 2], [2, 1, 0]], np.uint8)
    palette = np.array([[255, 0, 0], [0, 255, 0], [0, 0, 255]], np.uint8)

    assert read_png(encode(numbers, palette)).tolist() == palette[numbers].tolist()
    assert read_png(encode(numbers)).tolist() == numbers.tolist()
