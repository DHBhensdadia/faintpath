"""The ``faintpath index`` command: the list of all SPHEREx images on this computer."""

import argparse
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.time import Time

from faintpath.archive import ArchiveError
from faintpath.image_index import ImageList, list_path
from faintpath.index_update import current, fetch, update
from faintpath.options import say

LOOK = 3
"""Exit code if the new list is stored, but somebody should look at the problems."""
SHOWN = 20
"""Most problems or images that are written out."""


def add_to(commands: "argparse._SubParsersAction[argparse.ArgumentParser]") -> None:
    """Add the command to the command line of faintpath."""
    index = commands.add_parser(
        "index",
        help="show or renew the list of all SPHEREx images, or check older results with it",
        description="All commands find their images in a list on this computer. It is fetched when "
        "it is needed and renewed every week. This command shows what is in it.",
    )
    tasks = index.add_subparsers(dest="task", title="tasks")
    renew = tasks.add_parser("update", help="fetch the newest list")
    renew.add_argument(
        "--from-nasa",
        action="store_true",
        help="compare the list with NASA's archive ourselves (some minutes) instead of fetching "
        "the one that is published every week",
    )
    renew.add_argument(
        "--allow-loss",
        action="store_true",
        help="with --from-nasa: accept that many images have disappeared from the archive",
    )
    check = tasks.add_parser(
        "check",
        help="tell whether NASA has replaced images since a file was stored",
        description="Tell whether NASA has replaced or withdrawn images since a file was stored "
        "with 'faintpath images --save'.",
    )
    check.add_argument("file", type=Path)


def execute(options: argparse.Namespace) -> int:
    """Do what the command line asks for and return the exit code."""
    try:
        if options.task == "update" and options.from_nasa:
            return _compare(allow_loss=options.allow_loss)
        if options.task == "update":
            print(state(fetch(current())))
            return 0
        listed = current(say)
        if listed is None:
            return 1
        if options.task == "check":
            return _check(listed, options.file)
        print(state(listed))
        return 0
    except ArchiveError as problem:
        say(str(problem))
        return 1


def state(listed: ImageList) -> str:
    """Return what is in the list."""
    e = listed.exposures
    release = np.array([folder.split("/")[0] for folder in listed.folders])
    lines = [
        f"{listed.images:,} images of {len(listed):,} exposures",
        f"compared with NASA's archive on {listed.date[:10]} at {listed.date[11:16]} UTC",
    ]
    for name in np.unique(release):
        shown = np.isin(e["folder"], np.flatnonzero(release == name))
        times = e["mjd"][shown.any(axis=1)]
        first, last = Time([times.min(), times.max()], format="mjd").strftime("%Y-%m-%d")
        lines.append(f"{name}: {shown.sum():,} images, {first} to {last}")
    return "\n".join([*lines, str(list_path())])


def _compare(*, allow_loss: bool) -> int:
    new, report = update(current(say), allow_loss=allow_loss, say=say)
    new.save(list_path())
    print(
        f"{report.new:,} new images, {report.exchanged:,} exchanged, "
        f"{report.withdrawn:,} withdrawn."
    )
    print(state(new))
    problems = report.problems()
    _show("Somebody should look at this:", problems)
    return LOOK if problems else 0


def _check(listed: ImageList, path: Path) -> int:
    try:
        with fits.open(path) as file:
            table = file["LIST"].data
            names = table["NAME"].tolist()
            versions = table["VERSION"].tolist() if "VERSION" in table.names else [""] * len(names)
            stored = file[0].header.get("DATE", "")
        found = listed.differences(zip(names, versions, strict=True))
    except (OSError, KeyError, ValueError) as problem:
        say(f"{path} was not stored by 'faintpath images --save': {problem}")
        return 2
    if stored > listed.date:
        say(f"The list of images is from {listed.date}, before this file was stored.")
    if not found:
        print(f"All {len(names)} images are still the same.")
        return 0
    _show("NASA has put another image under the same name:", found.exchanged)
    _show("There is a newer version of:", found.replaced)
    _show("NASA does not offer these any more:", found.withdrawn)
    changed = sum(map(len, found))
    print(f"{path} is outdated: {changed} of {len(names)} images have changed. Store it again.")
    return 1


def _show(title: str, lines: Sequence[str]) -> None:
    if lines:
        print(title)
        for line in lines[:SHOWN]:
            print(f"  {line}")
        if len(lines) > SHOWN:
            print(f"  and {len(lines) - SHOWN} more")
