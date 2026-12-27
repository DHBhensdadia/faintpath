"""How long the next step will take on this computer, learned from what earlier runs needed.

The first prediction uses values that were measured once on a laptop with ten processors and a
usual internet connection. Every finished step replaces them a bit more by the values of this one.
"""

import json
import math
import time
from collections.abc import Callable
from pathlib import Path
from tempfile import NamedTemporaryFile

from faintpath.archive import data_folder
from faintpath.field import READERS

USUAL = {"loading": 0.2, "search": 0.0055}
"""Seconds for one unit of each step. A unit of loading is a megabyte, and a unit of a search is a
square arcminute in an image."""
ALWAYS = 3500.0
"""Units that every search needs, however small its field is."""
KEPT = 5
"""Runs that are remembered for each step. The speed of a connection changes from day to day."""
START = 20.0
"""Megabytes that could be loaded while the first answers are on their way."""
TRUST = 30.0
"""The first prediction counts as much as the measured time of this many megabytes."""


def megabytes(images: int, size: float) -> float:
    """Return how much there is to load for a number of images and a field of `size` arcseconds."""
    return START + images * (0.4 + 0.2 * size / 60)


def work(images: int, size: float) -> float:
    """Return how much there is to calculate for a search, with a field of `size` arcminutes."""
    return ALWAYS + images * size**2


def predicted(step: str, units: float) -> float:
    """Return how many seconds a step will take."""
    paces = [*_runs().get(step, []), USUAL[step]]
    paces.sort()
    return units * paces[len(paces) // 2]


def remember(step: str, units: float, seconds: float) -> None:
    """Remember how long a step took."""
    if units <= 0 or seconds <= 0:
        return
    runs = _runs()
    runs[step] = [*runs.get(step, []), seconds / units][-KEPT:]
    path = _path()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile("w", dir=path.parent, delete=False) as unfinished:
            json.dump(runs, unfinished)
        Path(unfinished.name).replace(path)
    except OSError:
        return  # a prediction is not worth an error


class Progress:
    """Tells how many images are loaded, and how long the rest will take."""

    def __init__(self, total: int, size: float, say: Callable[..., None]) -> None:
        """Start the clock for a number of images and a field of `size` arcseconds."""
        self.total, self.size, self.say = total, size, say
        self.expected = predicted("loading", megabytes(total, size))
        self.started = time.monotonic()
        say(f"Loading {total} images. This takes about {in_words(self.expected)}.")

    def left(self, done: int) -> float:
        """Return how many seconds are left. The images so far correct the first prediction."""
        passed = time.monotonic() - self.started
        everything = megabytes(self.total, self.size)
        # Many images are read at the same time. On average, half of each of them is already there.
        loaded = megabytes(done + min(READERS, self.total - done) // 2, self.size)
        pace = (TRUST * self.expected / everything + passed) / (TRUST + loaded)
        return (everything - loaded) * pace

    def __call__(self, done: int) -> None:
        """Show the progress in one line. At the end, remember how long it took."""
        left = f", {in_words(self.left(done))} left" if done < self.total else ""
        self.say(f"\r{f'{done} of {self.total}{left}':32s}", end="")
        if done == self.total:
            self.say("")
            passed = time.monotonic() - self.started
            remember("loading", megabytes(self.total, self.size), passed)


def in_words(seconds: float) -> str:
    """Return a duration as people say it. A prediction is never exact."""
    if seconds < 50:
        return f"{max(5 * math.ceil(seconds / 5), 5)} s"
    if seconds < 90:
        return "1 min"
    return f"{seconds / 60:.0f} min"


def _path() -> Path:
    return data_folder() / "pace.json"


def _runs() -> dict[str, list[float]]:
    try:
        stored = json.loads(_path().read_text())
        return {
            str(step): [float(pace) for pace in paces if 0 < float(pace) < math.inf]
            for step, paces in stored.items()
        }
    except (OSError, ValueError, TypeError, AttributeError):
        return {}
