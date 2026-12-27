"""The ``faintpath find`` command: what a name means, where it is in the sky, and what shows it."""

import argparse

import numpy as np
from numpy.typing import NDArray

from faintpath.archive import DETECTORS, ArchiveError
from faintpath.options import Found, add_place, find, say
from faintpath.orbit_search import EDGE
from faintpath.pace import in_words, megabytes, predicted, work
from faintpath.reach import holds_from
from faintpath.search import FARTHEST, SMALLEST
from faintpath.study import AROUND, LARGEST, MOST_IMAGES
from faintpath.target import Target, off_centre
from faintpath.visits import days, visits

SIZES = SMALLEST, 6.0, 8.0, 10.0, 12.0, LARGEST
"""Side lengths of a search in arcminutes that are compared."""
SEARCHED = 1, 2, 3
"""Detectors of a search. Distant bodies shine by sunlight, and most of it is there."""
CENTRE_MATTERS = 0.5
"""Arcseconds between the views from SPHEREx and from the Earth that are worth a line."""


def add_to(commands: "argparse._SubParsersAction[argparse.ArgumentParser]") -> None:
    """Add the command to the command line of faintpath."""
    command = commands.add_parser(
        "find",
        help="find a star, a planet or any other object, and see which images show it",
        description="Find an object by its name or a position in any way of writing. It shows "
        "where the object is in every visit of SPHEREx, how exact this is, how many images there "
        "are, and which size of the field fits a search there.",
    )
    add_place(command)


def execute(options: argparse.Namespace) -> int:
    """Do what the command line asks for and return the exit code."""
    try:
        found = find(options)
    except (ArchiveError, ValueError) as problem:
        say(str(problem))
        return 1
    if not found.shown:
        print("No image shows it yet.")
        return 0
    print()
    print(visits_table(found))
    print(exactness(found))
    if len(found.chosen):
        print()
        print(sizes_table(found))
    return 0


def visits_table(found: Found) -> str:
    """Return a table with the place, the motion and the number of images in each visit."""
    times = np.array([entry.mjd for entry in found.shown])
    detectors = np.array([entry.detector for entry in found.shown])
    distances = found.target.distances(times)
    head = f"{'Visit':29s}{'RA':>10s}{'Dec':>10s}{'moves':>8s}"
    lines = [
        head
        + ("" if distances is None else f"{'AU':>8s}")
        + "".join(f"{f'D{d}':>5s}" for d in DETECTORS)
    ]
    for number, part in enumerate(visits(times), 1):
        ra, dec = found.target.places(times[part[[0, -1]]].mean())
        line = f"{number:3d}  {days(*times[part[[0, -1]]])}{ra[0]:10.4f}{dec[0]:+10.4f}"
        line += f"{_angle(moved(found.target, times[part])):>8s}"
        if distances is not None:
            line += f"{distances[part].mean():8.2f}"
        counts = [int((detectors[part] == detector).sum()) for detector in DETECTORS]
        lines.append(line + "".join(f"{count:5d}" for count in counts))
    return "\n".join([*lines, f"{len(times)} images show it."])


def moved(target: Target, times: NDArray[np.float64]) -> float:
    """Return how far apart the farthest two places of a target are, in arcseconds."""
    if not target.moves:
        return 0.0
    ra, dec = np.radians(target.places(times))
    towards = np.stack([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)], axis=1)
    apart = np.linalg.norm(towards[:, None] - towards, axis=-1).max()
    return float(np.degrees(2 * np.arcsin(min(apart / 2, 1.0))) * 3600)


def _angle(seconds: float) -> str:
    """Return an angle in the unit that fits its size."""
    if seconds < 0.05:
        return "-"
    if seconds < 100:
        return f"{seconds:.1f}″"
    return f"{seconds / 60:.1f}′" if seconds < 6000 else f"{seconds / 3600:.1f}°"


def exactness(found: Found) -> str:
    """Return how exact the places are."""
    times = np.array([entry.mjd for entry in found.shown])
    error = float(found.target.uncertainty(times).max())
    if np.isnan(error):
        text = f"{found.target.source} does not tell how exact its place is."
    elif error == 0:
        text = "It has no known motion."
    elif found.target.kind == "position":
        text = f"The position was written with a precision of {2 * error:.2g}″."
    else:
        text = f"Its place is known to {error:.2g}″ (3 σ)."
    distances = found.target.distances(times)
    if distances is not None and (away := float(off_centre(distances).max())) > CENTRE_MATTERS:
        text += (
            f" These are places seen from the Earth. From SPHEREx they differ by up to {away:.1f}″, "
            f"and the other commands count with this."
        )
    return text


def sizes_table(found: Found) -> str:
    """Return which bodies stay in fields of different sizes during the visit, and the time."""
    field = found.field
    times = np.array([found.entries[k].mjd for k in found.chosen])
    images = used_images(found)
    lines = [
        f"To search visit {found.number} there ({found.when}):",
        f"{'Size':>6s}  {'holds every body beyond':24s}  {'time':>6s}",
    ]
    for size in SIZES:
        nearest = holds_from(field.ra, field.dec, times, size * 30 - EDGE)
        holds = f"{nearest:.0f} AU" if nearest < FARTHEST else "none"
        seconds = predicted("loading", megabytes(images, size * 60 + AROUND))
        seconds += predicted("search", work(images, size))
        lines.append(f"{size:5.0f}′  {holds:24s}  {in_words(seconds):>6s}")
    lines.append(
        "A body that starts in the middle stays in the field for the whole visit beyond this "
        "distance.\nNearer bodies can leave it. They are searched too, with the images that show them."
    )
    return "\n".join(lines)


def used_images(found: Found) -> int:
    """Return how many images a search loads, for the visit and for the fixed sky."""
    own = {int(k) for k in found.chosen}
    count = 0
    for detector in SEARCHED:
        numbers = [k for k, entry in enumerate(found.entries) if entry.detector == detector]
        inside = sum(k in own for k in numbers)
        count += min(inside, MOST_IMAGES[0]) + min(len(numbers) - inside, MOST_IMAGES[1])
    return count
