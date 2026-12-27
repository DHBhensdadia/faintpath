"""Compare our list of images with NASA's image search at random places of the sky.

    uv run python benchmarks/image_search.py --places 1000 --seed 1

Both must name the same images. They may differ only close to the edge of a detector, because NASA
takes the edges for straight lines, but they are curved by up to eight pixels. For every image that
only one of the two has, this program reads NASA's sky map in the image itself. It decides who is
right. The exit code is 1 if we are wrong, or if there is a difference far from an edge.
"""

import argparse
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from astropy.io.fits import Header
from astropy.wcs import WCS

from faintpath.archive import CLOUD_COPY, RemoteFile, find_images
from faintpath.focal_plane import EDGES
from faintpath.image_index import load
from faintpath.reader import BLOCK
from faintpath.square import SquareField

QUESTIONS = 8
"""Places at the same time. Each one needs a question for every collection of NASA."""
CLOSE = 10.0
"""Pixels from an edge within which a difference can be explained."""
UNCERTAIN = 1.0
"""Our list is not more exact than this, in pixels."""
ALLOWED = 0.01
"""Share of the differences in which our list may be wrong by a little more."""


def random_places(count: int, seed: int) -> list[SquareField]:
    """Return places that are spread evenly over the sky."""
    rng = np.random.default_rng(seed)
    dec = np.degrees(np.arcsin(rng.uniform(-1, 1, count)))
    ra = rng.uniform(0, 360, count)
    return [SquareField(r, d, 0) for r, d in zip(ra.tolist(), dec.tolist(), strict=True)]


def inside(question: tuple[str, SquareField]) -> float:
    """Return how many pixels a place is inside of an image, by the sky map in the image."""
    name, place = question
    data = RemoteFile(CLOUD_COPY + name).read(0, 10 * BLOCK)
    text = data[data.index(b"XTENSION") :].decode("ascii", "replace")
    sky = WCS(Header.fromstring(text[: text.index(f"{'END':80s}")])).celestial
    column, row = sky.all_world2pix(place.ra, place.dec, 0, quiet=True)
    low, high = EDGES
    return float(min(row - low, high - row, column - low, high - column))


def main() -> int:
    """Compare both and return the exit code."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--places", type=int, default=100)
    parser.add_argument("--seed", type=int, default=1)
    options = parser.parse_args()
    listed = load()
    places = random_places(options.places, options.seed)
    with ThreadPoolExecutor(QUESTIONS) as pool:
        theirs = [{entry.name for entry in found} for found in pool.map(find_images, places)]
    ours = [{entry.name for entry in listed.entries(listed.find(place))} for place in places]
    same = sum(len(a & b) for a, b in zip(ours, theirs, strict=True))
    different = [
        (name, place, name in a)
        for place, a, b in zip(places, ours, theirs, strict=True)
        for name in sorted(a ^ b)
    ]
    with ThreadPoolExecutor(32) as pool:
        depths = list(pool.map(inside, ((name, place) for name, place, _ in different)))
    wrong = [d for d, (*_, in_ours) in zip(depths, different, strict=True) if (d > 0) != in_ours]
    far = [
        (round(d, 1), name, place)
        for d, (name, place, _) in zip(depths, different, strict=True)
        if abs(d) > CLOSE
    ]
    print(f"{options.places} places: {same} images the same, {len(different)} different.")
    print(f"Only in our list: {sum(d[2] for d in different)}.")
    print(f"By the sky maps in the images, our list is right in {len(different) - len(wrong)}.")
    if wrong:
        print(f"Where it is wrong, the place is at most {max(map(abs, wrong)):.2f} pixels away.")
    if different:
        print(
            f"Largest distance of a difference from the edge: {max(map(abs, depths)):.1f} pixels."
        )
    for one in far[:20]:
        print("far from an edge:", *one)
    clearly_wrong = [d for d in wrong if abs(d) > UNCERTAIN]
    return 1 if far or not same or len(clearly_wrong) > ALLOWED * len(different) else 0


if __name__ == "__main__":
    sys.exit(main())
