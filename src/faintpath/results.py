"""Results that are stored under their recipe, each as one ZIP file that opens without faintpath.

A result is only shown again for a search if the recipe is the same: place, settings, the content of
every image, the stars, and every line of the software. Everything else is another result.
"""

import csv
import io
import json
import os
import platform
import re
import zipfile
import zlib
from collections.abc import Callable, Iterable, Mapping
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime, timedelta
from functools import cached_property
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

import numpy as np

from faintpath.environment import commit
from faintpath.image_index import NAME
from faintpath.measurement import Recipe
from faintpath.outcome import Outcome, plain
from faintpath.square import SquareField

FORMAT = 1
"""Number of the way in which the numbers are stored."""
NUMBERS, REPORT, SIGNALS = "result.json", "report.txt", "signals.csv"
IMAGES, TABLE, DRAWING = "images.csv", "limits.csv", "limits.svg"
PICTURE = "candidates.png"
LARGEST = 50_000_000
"""Bytes of one file inside a result. More cannot be one, whoever made it."""
SAME_PLACE = 5.0
"""Arcseconds between the middles of two fields that are the same place."""
STARS = "stars", "bright stars"
"""Names of the inputs that are not images."""
SEARCHED, FIXED = "searched", "fixed sky"
"""What an image is used for."""
CONTROL = re.compile(r"[\x00-\x09\x0b-\x1f\x7f-\x9f]")
"""Signs that can change a terminal. A result can come from somebody else."""
ESCAPED = re.compile(r"\\[bfrtu]")
"""The same signs, as a file with numbers can write them. We never do."""

type Say = Callable[[str], None]


class ResultError(ValueError):
    """There is no such result, or its file cannot be read."""


@dataclass(frozen=True)
class Result:
    """One search that was done, with everything that is needed to do it again."""

    recipe: Recipe
    outcome: Outcome
    picture: bytes = b""
    """The candidates as a PNG file, if there are any."""
    target: str = ""
    """What the user has asked for."""
    opening: str = ""
    """What was printed about the target and the visit."""
    made: str = ""
    """When, UTC."""
    seconds: float = 0
    """How long it took, with loading."""
    shown: int = 0
    """How many images showed the field, also those that were not used."""
    missing: tuple[str, ...] = ()
    """Images that could not be loaded."""
    limits: Mapping[str, Any] = field(default_factory=dict)
    """Which images were asked for: `detectors`, and the `first` and `last` moment."""
    computer: str = field(default_factory=lambda: computer())
    commit: str = field(default_factory=commit)
    """State of the public source code, if it was installed from there."""

    @property
    def code(self) -> str:
        """The code of the recipe, which is the name of the result."""
        return self.recipe.code

    @cached_property
    def images(self) -> list[tuple[str, int, int | None]]:
        """Name of each image, the part that searched it (0 for none), and the code of its content."""
        found = []
        for name, text in self.recipe.inputs.items():
            if name not in STARS:
                part, number = _use(text)
                found.append((name, part, number))
        return found

    @property
    def releases(self) -> tuple[str, str]:
        """Data releases of Gaia that the stars and the bright stars come from."""
        first, second = (self.recipe.inputs[name].partition(" ")[0] for name in STARS)
        return first, second

    def report(self) -> str:
        """Return the complete text of the result."""
        head = [
            f"faintpath {self.recipe.software.get('faintpath', '')}, result {self.code}",
            f"Made on {self.made} UTC, {self.computer}, {self.seconds:.0f} s, "
            + f"from {len(self.images)} images",
        ]
        if self.missing:
            head.append(f"Not loaded: {', '.join(self.missing)}")
        return "\n".join([*head, "", self.opening, self.outcome.text(), ""])

    def files(self) -> dict[str, bytes]:
        """Return the content of all files of the result."""
        outcome = self.outcome
        numbers = {
            "format": FORMAT,
            "code": self.code,
            **{name: value for name, value in vars(self).items() if name not in _OWN},
            "recipe": asdict(self.recipe),
            "outcome": outcome.numbers(),
        }
        text = json.dumps(plain(numbers), indent=1, ensure_ascii=False, allow_nan=False)
        found = {
            REPORT: self.report().encode(),
            SIGNALS: outcome.table().encode(),
            IMAGES: _table(self.images).encode(),
            NUMBERS: text.encode(),
        }
        if outcome.measured:
            found |= {TABLE: outcome.measured.table().encode(), DRAWING: outcome.drawing().encode()}
        if self.picture:
            found[PICTURE] = self.picture
        return found


_OWN = "recipe", "outcome", "picture", "images"


def _table(images: Iterable[tuple[str, int, int | None]]) -> str:
    text = io.StringIO(newline="")
    lines = csv.writer(text)
    lines.writerow(["image", "used_for", "content"])
    for name, part, number in images:
        use = f"{SEARCHED} {part}" if part else FIXED
        lines.writerow([name, use, "" if number is None else _hex(number)])
    return text.getvalue()


def role(part: int, number: int | None) -> str:
    """Return what an image is used for and the code of its content, as a recipe names it."""
    use = f"{SEARCHED} {part}" if part else FIXED
    return f"{use}, {'unknown' if number is None else _hex(number)}"


def _use(text: str) -> tuple[int, int | None]:
    """Return what `role` was given."""
    use, _, number = text.rpartition(", ")
    part = int(use.removeprefix(SEARCHED)) if use.startswith(SEARCHED) else 0
    known = None if number == "unknown" else int.from_bytes(bytes.fromhex(number), signed=True)
    return part, known


def _hex(number: int) -> str:
    return number.to_bytes(4, signed=True).hex()


def folder() -> Path:
    """Return the folder of the results.

    It is not the one for downloaded files. Programs that clean a computer may empty that, and a
    result cannot always be made again.
    """
    own = os.environ.get("FAINTPATH_DATA")
    if own:
        return Path(own) / "results"
    shared = os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share"
    return Path(shared) / "faintpath" / "results"


def path_of(code: str) -> Path:
    """Return the file of a result."""
    return folder() / f"faintpath-{code}.zip"


def evidence_of(code: str, number: int | str = "*") -> Path:
    """Return the file with the evidence for a candidate, or a pattern for all of a result."""
    return folder() / f"evidence-{code}-{number}.json"


def keep(result: Result, say: Say) -> None:
    """Store a result. If this is impossible, say so: the search itself is not lost."""
    try:
        write(path_of(result.code), result.files())
    except OSError as problem:
        say(f"The result cannot be stored: {problem}")


def write(path: Path, files: Mapping[str, bytes]) -> None:
    """Write some files into one ZIP file. It is there completely, or not at all."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as unfinished:
        try:
            with zipfile.ZipFile(unfinished, "w", zipfile.ZIP_DEFLATED) as file:
                for name, content in files.items():
                    file.writestr(name, content)
        except OSError:
            Path(unfinished.name).unlink()
            raise
    Path(unfinished.name).replace(path)


def read(path: Path) -> Result:
    """Read a result from its file."""
    try:
        text = content(path, NUMBERS).decode()
        if CONTROL.search(text) or ESCAPED.search(text):
            raise ResultError(f"{path} is damaged: it has signs that do not belong into a text")
        numbers = json.loads(text)
        if numbers["format"] != FORMAT:
            raise ResultError(f"{path} was made by another version of faintpath")
        about = {
            name: numbers[name]
            for name in ("target", "opening", "made", "seconds", "shown", "limits", "computer")
        }
        with zipfile.ZipFile(path) as file:
            picture = PICTURE in file.namelist()
        result = Result(
            recipe=Recipe(**numbers["recipe"]),
            outcome=Outcome.of(numbers["outcome"]),
            picture=content(path, PICTURE) if picture else b"",
            missing=tuple(numbers["missing"]),
            commit=numbers["commit"],
            **about,
        )
        fits = result.code == numbers["code"] and all(result.releases)
        if not fits or not all(NAME.fullmatch(image[0]) for image in result.images):
            raise ResultError(f"{path} is damaged: its recipe does not fit to its code")
    except (KeyError, TypeError, AttributeError, OverflowError, ValueError) as problem:
        if isinstance(problem, ResultError):
            raise
        raise ResultError(f"{path} is not a result of faintpath: {problem!r}") from problem
    return result


def content(path: Path, name: str) -> bytes:
    """Return one file of a stored result."""
    try:
        with zipfile.ZipFile(path) as file:
            if file.getinfo(name).file_size > LARGEST:
                raise ResultError(f"{path} is not a result of faintpath: {name} is too large")
            return file.read(name)
    except FileNotFoundError as problem:
        raise ResultError(f"There is no file {path}.") from problem
    except KeyError as problem:
        raise ResultError(f"{path} has no {name}") from problem
    except (OSError, EOFError, zipfile.BadZipFile, zlib.error) as problem:
        raise ResultError(f"{path} cannot be read: {problem}") from problem


def printable(text: bytes) -> str:
    """Return a stored text without signs that could change a terminal."""
    return CONTROL.sub("", text.decode(errors="replace"))


def every() -> tuple[list[Result], list[str]]:
    """Return all stored results, the newest first, and what is wrong with files that are none."""
    found, problems = [], []
    for path in sorted(folder().glob("faintpath-*.zip")):
        try:
            found.append(read(path))
        except ResultError as problem:
            problems.append(str(problem))
    return sorted(found, key=lambda result: result.made, reverse=True), problems


def stored(recipe: Recipe) -> Result | None:
    """Return the result of a recipe, if there is one."""
    if any(_use(text)[1] is None for name, text in recipe.inputs.items() if name not in STARS):
        return None  # nobody knows whether these images are still the same
    path = path_of(recipe.code)
    if not path.exists():
        return None
    try:
        result = read(path)
    except ResultError:
        return None  # it is made again, and that replaces the damaged file
    return result if result.recipe == recipe else None


def latest(recipe: Recipe) -> Result | None:
    """Return the newest result that searched images of the same visit at the same place."""
    here = SquareField(recipe.settings["ra"], recipe.settings["dec"], 0)
    own = {name for name, text in recipe.inputs.items() if text.startswith(SEARCHED)}
    for result in every()[0]:
        field = result.outcome.field
        away = np.hypot(*here.offsets(np.array(field.ra), np.array(field.dec)))
        if away < SAME_PLACE and own & {name for name, part, _ in result.images if part}:
            return result
    return None


def changes(old: Recipe, new: Recipe) -> list[str]:
    """Return in plain words what is different between two recipes."""
    found = []
    names = {"size": "size", "distances": "distances", "planets": "number of synthetic planets"}
    if any(old.settings[name] != new.settings[name] for name in ("ra", "dec")):
        found.append("the middle of the field")
    found += [
        f"the {text}" for name, text in names.items() if old.settings[name] != new.settings[name]
    ]
    before, after = (
        {name: _use(text) for name, text in recipe.inputs.items() if name not in STARS}
        for recipe in (old, new)
    )
    both = before.keys() & after.keys()
    counts = {
        "new": len(after.keys() - before.keys()),
        "not used any more": len(before.keys() - after.keys()),
        "exchanged by NASA": sum(before[name][1] != after[name][1] for name in both),
        "used in another way": sum(before[name][0] != after[name][0] for name in both),
    }
    found += [
        f"{count} image{' is' if count == 1 else 's are'} {what}"
        for what, count in counts.items()
        if count
    ]
    for name in STARS:
        first, now = (recipe.inputs[name].partition(" ")[0] for recipe in (old, new))
        if first != now:
            found.append(f"the {name} are from Gaia {now} instead of {first}")
        elif old.inputs[name] != new.inputs[name]:
            found.append(f"the list of {name}")
    return found + software_changes(old.software, new.software)


def software_changes(old: Mapping[str, str], new: Mapping[str, str]) -> list[str]:
    """Return which software is different."""
    found = [
        f"{name} {old.get(name, 'without number')} is now {new.get(name, 'not used')}"
        for name in dict.fromkeys([*old, *new])
        if name != "source" and old.get(name) != new.get(name)
    ]
    same_number = old.get("faintpath") == new.get("faintpath")
    if same_number and old.get("source") != new.get("source"):
        found.append("the code of faintpath")
    return found


def computer() -> str:
    """Return the kind of this computer. Its name is nobody's business."""
    system = {"Darwin": "macOS"}.get(platform.system(), platform.system())
    return f"{system} {platform.machine()}"


def now() -> str:
    """Return the time as it is stored, UTC."""
    return datetime.now(UTC).strftime("%Y-%m-%d %H:%M")


def age(moment: str) -> timedelta:
    """Return how long ago a stored time is."""
    return datetime.now(UTC) - datetime.strptime(moment, "%Y-%m-%d %H:%M").replace(tzinfo=UTC)
