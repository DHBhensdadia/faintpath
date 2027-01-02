"""The ``faintpath evidence`` command: what speaks for a candidate, and what against it."""

import argparse
import json
import math
from collections.abc import Sequence
from pathlib import Path
from tempfile import NamedTemporaryFile
from textwrap import wrap

import numpy as np

from faintpath import results
from faintpath.archive import ArchiveError
from faintpath.environment import software_versions
from faintpath.evidence import UNKNOWN, Answer, Evidence, Look, Reason, Row
from faintpath.evidence_drawing import draw
from faintpath.index_update import current
from faintpath.inquiry import FIELDS, GoneError, inquire
from faintpath.options import QuestionError, say
from faintpath.outcome import place, share
from faintpath.results import Result, ResultError
from faintpath.results_command import chosen
from faintpath.study import NoStudyError

MOST_FIELDS = 40
NAME = 47
"""Letters of the first column."""
LONGEST = 100
"""Letters of a line of text."""
MOSTLY = 0.5
"""A reason with this share of the light needs no other one."""
ROUND = 2
"""Digits of a picture in a file."""
OTHER = 0.5
"""If the signal is so many σ stronger or weaker with this version, the page says so."""


def add_to(commands: "argparse._SubParsersAction[argparse.ArgumentParser]") -> None:
    """Add the command to the command line of faintpath."""
    command = commands.add_parser(
        "evidence",
        help="test a candidate: is it there in images that were not used to find it?",
        description="Look for a candidate of a stored search in images that were not used to find "
        "it: in those of another telescope (ZTF) from the same nights, and in the other visits of "
        "SPHEREx, along every orbit that fits. Say how much of its light ordinary reasons explain, "
        "and what follows from all of it. This takes one to twenty minutes, in a crowd longer.",
    )
    command.add_argument("result", help="code of the search, or a file")
    command.add_argument(
        "number",
        nargs="?",
        type=int,
        help="of the candidate (default: the strongest one that is not a known body)",
    )
    command.add_argument(
        "--fields",
        type=_count,
        default=FIELDS,
        metavar="NUMBER",
        help="how many fields of other visits are loaded at most. Each takes two to three minutes. "
        f"A near body can be in many of them (default: {FIELDS})",
    )
    command.add_argument(
        "--all", action="store_true", help="look everywhere, also if the answer is already clear"
    )
    command.add_argument(
        "--again", action="store_true", help="do not use the stored answer from an earlier time"
    )
    command.add_argument(
        "--picture",
        type=Path,
        metavar="FILE",
        help="where to draw the evidence (default: next to the stored result)",
    )
    command.add_argument(
        "--save", type=Path, metavar="FILE", help="JSON file with every number and picture"
    )


def _count(text: str) -> int:
    number = int(text)
    if not 0 <= number <= MOST_FIELDS:
        raise argparse.ArgumentTypeError(f"must be from 0 to {MOST_FIELDS}")
    return number


def execute(options: argparse.Namespace) -> int:
    """Do what the command line asks for and return the exit code."""
    try:
        result = results.read(chosen(options.result))
    except ResultError as problem:
        raise QuestionError(str(problem)) from problem
    number = _number(result, options.number)
    evidence = None if options.again else stored(result.code, number)
    if evidence and _enough(evidence, options):
        say(f"This is the answer from {evidence.made} UTC. Ask for a new one with --again.")
    else:
        try:
            listed = current(say)
        except ArchiveError as problem:
            say(str(problem))
            listed = None
        try:
            evidence = inquire(
                result, number, listed, say, fields=options.fields, every=options.all
            )
        except NoStudyError as reason:
            return reason.code
        except GoneError:
            say(
                f"This version does not find candidate {number} in its images any more. To compare "
                f"all candidates, search again: faintpath results repeat {result.code}"
            )
            return 1
        except ArchiveError as problem:
            say(str(problem))
            return 1
        keep(evidence)
    print(text(evidence))
    picture = options.picture or results.evidence_of(result.code, number).with_suffix(".svg")
    try:
        picture.write_text(drawing(evidence), encoding="utf-8")
        print(f"\n{picture}: drawing of the evidence")
    except OSError as problem:
        say(f"The drawing cannot be stored: {problem}")
    if options.save:
        options.save.write_text(_file(evidence), encoding="utf-8")
        print(f"{options.save}: every number and picture")
    return 0


def _number(result: Result, wanted: int | None) -> int:
    """Return the number of the candidate that the user means."""
    outcome = result.outcome
    count = len(outcome.signals)
    if not count:
        raise QuestionError(f"Result {result.code} has no signal at all.")
    if wanted is None:
        return outcome.unknown[0] + 1 if outcome.unknown else 1
    if not 1 <= wanted <= count:
        raise QuestionError(f"Result {result.code} has the signals 1 to {count}.")
    return wanted


def _enough(evidence: Evidence, options: argparse.Namespace) -> bool:
    """Return whether a stored answer is the one that is asked for."""
    if evidence.software != software_versions():
        return False
    if options.all and not (evidence.every and evidence.complete):
        return False
    if evidence.answer is Answer.UNDECIDED and not evidence.complete:
        return False
    return evidence.fields >= options.fields or evidence.answer is not Answer.UNDECIDED


def stored(code: str, number: int) -> Evidence | None:
    """Return the stored evidence for a candidate, if there is any."""
    try:
        return Evidence.of(
            json.loads(results.evidence_of(code, number).read_text(encoding="utf-8"))
        )
    except (OSError, ValueError, KeyError, TypeError):
        return None


def keep(evidence: Evidence) -> None:
    """Store the evidence for a candidate. If this is impossible, say so."""
    path = results.evidence_of(evidence.code, evidence.number)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile("w", dir=path.parent, delete=False, encoding="utf-8") as file:
            file.write(_file(evidence))
        Path(file.name).replace(path)
    except OSError as problem:
        say(f"The evidence cannot be stored: {problem}")


def _file(evidence: Evidence) -> str:
    numbers = evidence.numbers()
    for row in [*numbers["parts"], *(row for look in numbers["looks"] for row in look["rows"])]:
        row["picture"] = [
            [None if value is None else round(value, ROUND) for value in line]
            for line in row["picture"]
        ]
    return json.dumps(numbers, indent=1, ensure_ascii=False, allow_nan=False)


def drawing(evidence: Evidence) -> str:
    """Return the evidence as an SVG drawing."""
    first, *others = answer(evidence)
    words = first.removeprefix("ANSWER: ")
    title, about = _introduction(evidence)
    return draw(
        evidence,
        title,
        about.replace("   ", " · "),
        [words[0].upper() + words[1:], *others],
        _notes(evidence),
    )


def _introduction(evidence: Evidence) -> tuple[str, str]:
    """Say which candidate it is, in two lines."""
    candidate = evidence.candidate
    near, far = candidate.distances or (math.nan, math.nan)
    limits = f"{near:.0f} to {far:.0f} AU" if math.isfinite(far) else f"over {near:.0f} AU"
    about = (
        f"{place(candidate.ra, candidate.dec)}   {candidate.signal:.1f} σ   {limits}   "
        f"{candidate.light or math.nan:.0f} µJy   chance: {share(min(evidence.false, 1))} searches"
    )
    return f"Signal {evidence.number} of result {evidence.code}, {evidence.when}", about


def text(evidence: Evidence) -> str:
    """Return the evidence in words and tables."""
    lines = [*_introduction(evidence), ""]
    for look in evidence.looks:
        lines += [
            _head(look.name, "found", "a body shows", "chance shows"),
            *(_row(row, chance=True) for row in look.rows),
            f"  {_covered(look)}{_times(look.times)}",
            "",
        ]
    if evidence.parts:
        lines += [
            _head("The images that have found it", "found", "a steady body"),
            *(_row(row) for row in evidence.parts),
            "  They were chosen because they show a signal, so they cannot prove a body.",
            "",
        ]
    some = [_reason(reason) for reason in evidence.reasons if not reason.nothing]
    if some:
        lines += ["What ordinary reasons explain of its light", *some, ""]
    notes = _notes(evidence)
    lines += [*notes, ""] if notes else []
    return "\n".join([*lines, *answer(evidence)])


def _notes(evidence: Evidence) -> list[str]:
    """Return what was not asked, and the reasons that explain nothing, in short lines."""
    nothing = [reason.name for reason in evidence.reasons if reason.nothing]
    notes = [f"Looked at, but no reason for the light: {', '.join(nothing)}."] if nothing else []
    if evidence.again and abs(evidence.again - evidence.candidate.signal) > OTHER:
        notes.append(
            f"The same images, searched again with this version, show {evidence.again:.1f} σ."
        )
    if evidence.dimmed > 1:
        notes.append(
            "It is so bright that errors of star shapes and places count more than noise. So every σ "
            f"of SPHEREx on this page is {evidence.dimmed:.0f} times smaller than with noise alone."
        )
    notes = [*(f"Not asked: {reason}." for reason in evidence.skipped), *notes]
    return [line for note in notes for line in wrap(note, LONGEST)]


def _head(name: str, *columns: str) -> str:
    return f"{name:{NAME + 2}s}" + "".join(f"{column:>15s}" for column in columns)


def _row(row: Row, *, chance: bool = False) -> str:
    values = [row.found, row.expected, *([row.usual] if chance else [])]
    return f"  {row.name:{NAME}s}" + "".join(f"{f'{value:.1f} σ':>15s}" for value in values)


def _covered(look: Look) -> str:
    """Return how many of the possible places the images show, if it is not all of them."""
    if look.covered > 0.99:
        return ""
    return f"They show {100 * look.covered:.0f} % of the places where a body can be. "


def _times(times: float) -> str:
    """Say what a likelihood means."""
    if 0.5 < times < 2:
        return "This is as usual for a body as for chance."
    if times > 1:
        return f"A body shows this {_about(times)} times more often than chance."
    return f"Chance shows this {_about(1 / times)} times more often than a body."


def _about(value: float) -> str:
    """Return a number without digits that mean nothing."""
    if value < 10:
        return f"{value:.1g}"
    if value > 9_999:
        return "over 10,000"
    return f"{round(value, 1 - math.floor(math.log10(value))):,.0f}"


def _reason(reason: Reason) -> str:
    about = f" ({reason.about})" if reason.about else ""
    value = (
        f"{100 * reason.share:.0f} ± {100 * reason.error:.0f} %"
        if reason.error < 1
        else "not known"
    )
    return f"  {reason.name + about:{NAME + 15}s}{value:>15s}{'   <' if reason.counts else ''}"


def answer(evidence: Evidence) -> Sequence[str]:
    """Return what follows from the evidence, in plain sentences and short lines."""
    first, *others = _sentences(evidence)
    return [first, *(line for sentence in others for line in wrap(sentence, LONGEST))]


def _sentences(evidence: Evidence) -> Sequence[str]:
    match evidence.answer:
        case Answer.KNOWN:
            return [f"ANSWER: known. This is {evidence.known}."]
        case Answer.NOTHING:
            return [
                "ANSWER: no body. It is not there in images that had to show it.",
                _most_likely(evidence.reason),
            ]
        case Answer.THERE:
            return [
                "ANSWER: unexplained. It is there again in images that were not used to find it.",
                _odds(evidence),
                "This is still a candidate. The next step is a larger telescope.",
            ]
    return [
        "ANSWER: undecided. No other images say clearly enough whether it is a body.",
        _odds(evidence),
        _what_decides(evidence),
    ]


def _most_likely(reason: Reason | None) -> str:
    """Say what has made the light, if it was no body."""
    if reason is None:
        return "Most likely: noise that adds up by chance along one of many thousand orbits."
    name = reason.name + (f" ({reason.about})" if reason.about else "")
    share = f"{100 * reason.share:.0f} % of the light"
    if reason.share > MOSTLY:
        return f"Most likely: {name}. It explains {share}."
    helper = name[0].upper() + name[1:]
    return f"Most likely: noise that adds up by chance. {helper} has helped with {share}."


def _odds(evidence: Evidence) -> str:
    """Say how probable a body is, before and after the other images were asked."""
    before, after = evidence.before, evidence.after
    first = f"Before other images were asked, 1 in {_about(1 / before + 1)} such signals was a body"
    now = (
        f"1 in {_about(1 / after + 1)}"
        if after < 1
        else f"{np.floor(1000 * after / (1 + after)) / 10:g} %"
    )
    last = f"now it is {now}" if evidence.looks else "and nothing has changed this"
    return (
        f"{first}, {last}. (We assume {UNKNOWN:.0f} unknown bodies this bright in the whole sky.)"
    )


def _what_decides(evidence: Evidence) -> str:
    if not evidence.complete:
        return "Not every archive has answered. Ask again later, what is missing can decide it."
    if any("fields" in reason for reason in evidence.skipped):
        return (
            f"More fields can decide it: --fields {min(4 * max(evidence.fields, 1), MOST_FIELDS)}"
        )
    if any("public yet" in reason for reason in evidence.skipped):
        return "ZTF's images of these nights can decide it. They become public after some months."
    return "The next visit of SPHEREx can decide it. It comes back after half a year."
