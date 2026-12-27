"""The ``faintpath results`` command: look at stored results, do them again, and delete them."""

import argparse
import math
import re
import shlex
from collections.abc import Sequence
from pathlib import Path

from faintpath import results
from faintpath.archive import ArchiveError
from faintpath.environment import software_versions
from faintpath.image_index import ImageList
from faintpath.index_update import current
from faintpath.limits import HALF, MOST
from faintpath.options import QuestionError, say
from faintpath.outcome import Compared, place
from faintpath.results import Result, ResultError
from faintpath.search import Wish, add_files, calculate, recipe, write
from faintpath.square import SquareField
from faintpath.study import NoStudyError, Order, StarLists, Used

SOURCE = "git+https://github.com/DHBhensdadia/faintpath"
"""Where every state of the software can be installed from."""
CLOSE = Compared(identical=False, signals=0.2, places=1.0, level=0.1, limits=1.0)
"""Differences that change nothing, because they are smaller than the uncertainty of the numbers.

Another kind of processor rounds the last digit differently. Then single pixels fall to the other side
of a border, for example of the one for outliers, and a synthetic planet beside them needs up to 10 %
more or less light. Measured between macOS and Linux: at most 0.02 σ, 0.03″, 0.013 σ, and 0.85 of the
uncertainty of a limit."""


def add_to(commands: "argparse._SubParsersAction[argparse.ArgumentParser]") -> None:
    """Add the command to the command line of faintpath."""
    command = commands.add_parser(
        "results",
        help="show the stored results of earlier searches, or do a search again and compare",
        description="Every search is stored with its recipe: place, settings, images, stars and "
        "software. Without a task, all results are listed, with what has changed since.",
    )
    command.set_defaults(task=None)
    tasks = command.add_subparsers(dest="task", title="tasks")
    show = tasks.add_parser("show", help="show a result again, exactly as it was")
    show.add_argument("result", help="its code, or a file")
    add_files(show)
    repeat = tasks.add_parser(
        "repeat",
        help="do the same search again and compare every number",
        description="Load the same images again, search them with the same settings, and compare "
        "every number with the stored ones.",
    )
    repeat.add_argument("result", help="its code, or a file, also from somebody else")
    delete = tasks.add_parser("delete", help="delete results")
    delete.add_argument("result", nargs="+", help="their codes")


def execute(options: argparse.Namespace) -> int:
    """Do what the command line asks for and return the exit code."""
    try:
        match options.task:
            case "show":
                return _show(options)
            case "repeat":
                return _repeat(chosen(options.result))
            case "delete":
                return _delete(options.result)
        return _list()
    except ResultError as problem:
        raise QuestionError(str(problem)) from problem


def chosen(text: str) -> Path:
    """Return the file of the result that the user means: a file, a code or the start of one."""
    if re.fullmatch(r"[0-9a-f]{3,12}", text):
        found = sorted(results.folder().glob(f"faintpath-{text}*.zip"))
        if len(found) == 1:
            return found[0]
        if found:
            codes = ", ".join(path.stem.removeprefix("faintpath-") for path in found)
            raise ResultError(f"Several results start with {text}: {codes}")
    if Path(text).is_file():
        return Path(text)
    raise ResultError(f"There is no result {text}. 'faintpath results' lists all of them.")


def _list() -> int:
    found, problems = results.every()
    for problem in problems:
        say(problem)
    if not found:
        print("There are no results yet. 'faintpath search' stores one after every search.")
        return 0
    try:
        listed = current(say)
    except ArchiveError as problem:
        say(str(problem))
        listed = None
    for result in found:
        field = result.outcome.field
        print(
            f"{result.code}  {place(field.ra, field.dec)}  {field.size / 60:g}′  "
            f"{result.outcome.when}  {result.target}"
        )
        print(f"{'':14s}{result.outcome.summary()}")
        print(f"{'':14s}made on {result.made[:10]}, {'; '.join(state(result, listed))}")
    print(f"{len(found)} result{'s' * (len(found) > 1)} in {results.folder()}")
    return 0


def state(result: Result, listed: ImageList | None) -> list[str]:
    """Return what has changed since a result was made."""
    found = []
    if result.missing:
        found.append(f"{len(result.missing)} images could not be loaded")
    if listed is None:
        found.append("nobody knows whether NASA has exchanged images")
    else:
        images = [(name, number) for name, _, number in result.images]
        changed = listed.differences(images)
        gone = len(changed.replaced) + len(changed.withdrawn)
        if changed.exchanged or gone:
            found.append(f"NASA has exchanged {len(changed.exchanged) + gone} of its images")
        more = len(listed.find(result.outcome.field, **result.limits).exposure) - result.shown
        if more > 0:
            found.append(f"{more} more images show this place now")
    if results.software_changes(result.recipe.software, software_versions()):
        found.append("made by other software")
    return found or ["nothing has changed since"]


def _show(options: argparse.Namespace) -> int:
    path = chosen(options.result)
    result = results.read(path)
    print(results.printable(results.content(path, results.REPORT)), end="")
    names = [results.SIGNALS]
    names += [results.PICTURE] if result.picture else []
    names += [results.TABLE, results.DRAWING] if result.outcome.measured else []
    write({name: results.content(path, name) for name in names}, options)
    return 0


def _repeat(path: Path) -> int:
    """Do a search again, and tell how far its numbers differ."""
    old = results.read(path)
    settings = old.recipe.settings
    field = SquareField(settings["ra"], settings["dec"], settings["size"])
    wish = Wish((settings["distances"][0], settings["distances"][1]), settings["planets"])
    print(f"Doing result {old.code} from {old.made} UTC again: {old.target}, {old.outcome.when}")
    try:
        stars = StarLists.around(field, old.releases)
        if stars.releases != old.releases:
            say(
                "The archive with the same release of Gaia does not answer, so the same search is "
                "not possible now. Try it again later."
            )
            return 1
        order = Order(
            field=field,
            when=old.outcome.when,
            images=tuple(Used(*image) for image in old.images),
            stars=stars,
            target=old.target,
            opening=old.opening,
            shown=old.shown,
            limits=old.limits,
        )
        for change in results.changes(old.recipe, recipe(order, wish)):
            say(f"Not the same as before: {change}")
        new = calculate(order, wish)
    except ArchiveError as problem:
        say(str(problem))
        return 1
    except NoStudyError as reason:
        return reason.code
    if new.code != old.code:
        results.keep(new, say)
    return verdict(old, new, path)


def verdict(old: Result, new: Result, path: Path) -> int:
    """Say whether two results of the same search are the same. Return 0 if they are.

    `path` is the file of the old one.
    """
    changes = results.changes(old.recipe, new.recipe)
    if changes:
        print(f"Other than before: {', '.join(changes)}.")
    found = Compared.of(old.outcome, new.outcome)
    if found.identical:
        print("Every number is the same in every digit.")
        return 0
    print(f"{'':32s}{'before':>10s}{'now':>10s}{'largest difference':>24s}")
    for name, before, now, difference in rows(old, new, found):
        print(f"{name:32s}{before:>10s}{now:>10s}{difference:>24s}")
    close = all(getattr(found, name) <= getattr(CLOSE, name) for name in _MEASURES)
    if close:
        print(
            "The result is the same: every difference is smaller than the uncertainty of the number."
        )
    else:
        print("THE RESULT IS NOT THE SAME.")
    if not close and results.software_changes(old.recipe.software, new.recipe.software):
        print(_how_to_use_the_same_software(old, path))
    return 0 if close else 1


_MEASURES = "signals", "places", "level", "limits"


def rows(old: Result, new: Result, found: Compared) -> Sequence[tuple[str, str, str, str]]:
    """Return a table of the numbers that matter in two results."""
    before, now = old.outcome, new.outcome
    apart = f"{found.signals:.2g} σ, {found.places:.2g}″" if math.isfinite(found.signals) else "-"
    table = [
        (
            "candidates",
            f"{len(before.candidates)}",
            f"{len(now.candidates)}",
            apart if before.candidates else "-",
        ),
        (
            "signal that chance reaches",
            f"{before.chance.level():.2f} σ",
            f"{now.chance.level():.2f} σ",
            f"{found.level:.2g} σ",
        ),
    ]
    for name, share in (("half", HALF), ("nine of ten", MOST)):
        first, second = (
            one.measured.magnitude(share) if one.measured else None for one in (before, now)
        )
        change = "-"
        if first and second:
            apart = abs(first[0] - second[0]) if first[0] != second[0] else 0
            change = f"{apart:.3f} mag (± {first[1]:.2f})"
        old_limit, new_limit = (f"V {limit[0]:.2f}" if limit else "-" for limit in (first, second))
        table.append((f"{name} of the planets found", old_limit, new_limit, change))
    return table


def _how_to_use_the_same_software(old: Result, path: Path) -> str:
    python = old.recipe.software.get("python", "")
    if not re.fullmatch(r"[0-9a-f]{40}|v[0-9.]+", old.commit) or not re.fullmatch(
        r"[0-9.]+", python
    ):
        return "The old software was never published, so it cannot be installed again."
    return (
        "To use the same state of faintpath:\n"
        f"uvx --python {python} --from {SOURCE}@{old.commit} "
        f"faintpath results repeat {shlex.quote(str(path))}"
    )


def _delete(codes: Sequence[str]) -> int:
    paths = [chosen(code) for code in codes]
    for path in dict.fromkeys(paths):
        if path.parent != results.folder():
            raise ResultError(
                f"{path} is not in {results.folder()}. Only stored results are deleted."
            )
    for path in dict.fromkeys(paths):
        path.unlink()
        print(f"{path} is deleted.")
    return 0
