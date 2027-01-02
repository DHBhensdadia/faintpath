"""What speaks for a candidate and what against it, and what follows from that.

Before anybody looks, a chance signal is far more probable than an unknown body. So the images that
have found a candidate cannot prove it. Images that were not used decide. Each set of them tells how
many times more often a body shows this light than chance does, and these numbers are multiplied.

The images that have found the candidate have another use. They tell what else can have made the
light: a single moment, one detector, a star beside the path, damaged pixels, or a known asteroid that
passed. If that is the reason, little light is left in the other images.
"""

import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field, fields, replace
from enum import StrEnum
from typing import Any, Self

import numpy as np
from numpy.typing import NDArray

from faintpath.chance import LEAST
from faintpath.engine import Candidate
from faintpath.motion import moments
from faintpath.outcome import candidate_of, number_of, plain

type Table = NDArray[np.float64]

UNKNOWN = 20.0
"""Bodies as bright as our candidates that nobody has found yet, in the whole sky. This is an estimate:
it could be 3 or 100. Pan-STARRS sees nearly all of them outside of the Milky Way."""
WHOLE_SKY = 4 * np.pi * np.degrees(1) ** 2 * 3600.0**2
"""In arcsec²."""
AGAINST = 1 / 100
"""There is no body if the other images show this light so many times less often for a body."""
ENOUGH = 99.0
"""A body is that many times more probable than chance before we call a candidate unexplained."""
EXPLAINS = 0.1
"""An ordinary reason counts if it holds at least this share of the light,"""
BRIGHTER = 3.0
"""and if its images are brighter than all others by this many σ."""
ALONE = 0.5
"""One moment should not hold more than this share of all light. Usually there are 10 to 30 moments."""
NOTHING = 0.05
"""A reason with a smaller share is only named."""


class Answer(StrEnum):
    """What the evidence says about a candidate."""

    KNOWN = "known"
    NOTHING = "no body"
    UNDECIDED = "undecided"
    THERE = "unexplained"


@dataclass(frozen=True)
class Row:
    """The light of a candidate in some images."""

    name: str
    found: float
    """In σ."""
    expected: float
    """What a body shows there, in σ."""
    picture: Table
    """The place around the body in σ, all images added along its path. Rows go to the north and
    columns to the west."""
    size: float = 0.0
    """Side of the picture in arcseconds."""
    usual: float = 0.0
    """What chance shows, if the best of many orbits is taken, in σ."""

    @property
    def share(self) -> float:
        """The light as a share of what a body shows. 0 is nothing, and 1 is a body."""
        return self.found / self.expected

    @property
    def error(self) -> float:
        """Uncertainty of the share."""
        return 1 / self.expected


@dataclass(frozen=True)
class Look:
    """What images say that have not been used to find the candidate."""

    name: str
    times: float
    """How many times more often a body shows this light than chance does."""
    covered: float
    """How probable it is that they show the place of the body at all."""
    rows: tuple[Row, ...]
    """One for each visit or telescope."""


@dataclass(frozen=True)
class Reason:
    """Something ordinary that can have made the light."""

    name: str
    share: float
    """How much of the light is gone without the images that it touches, from 0 to 1."""
    error: float
    about: str = ""
    """What exactly, for the reader."""
    brighter: float = 0.0
    """How much brighter these images are than all others, in σ. Those of a steady body are not."""
    alone: bool = False
    """Whether a few minutes hold most of the light. Then nobody can know that something moved."""

    @property
    def counts(self) -> bool:
        """Whether it is real, and explains a part of the light."""
        return self.share > EXPLAINS and (self.brighter > BRIGHTER or self.alone)

    @property
    def nothing(self) -> bool:
        """Whether nearly all of the light is still there without these images."""
        return self.share < NOTHING


@dataclass(frozen=True)
class Evidence:
    """Everything that is known about one candidate."""

    code: str
    """Of the result in which it was found."""
    number: int
    """Of the candidate in this result, counted from 1."""
    candidate: Candidate
    when: str
    """First and last day of its visit."""
    size: float
    """Side of the searched field in arcseconds."""
    false: float
    """How many signals of this strength chance gives in such a search."""
    known: str = ""
    """The name of a known body on the same path."""
    looks: tuple[Look, ...] = ()
    """Images that have not been used to find it."""
    skipped: tuple[str, ...] = ()
    """Why other images could not be asked."""
    complete: bool = True
    """Whether every archive has answered. If not, asking again later can help."""
    again: float = 0.0
    """Its signal if the same images are searched again with this software, in σ."""
    dimmed: float = 1.0
    """The images of SPHEREx were used as if they had this many times more noise, because it is very
    bright."""
    parts: tuple[Row, ...] = ()
    """The images that have found it, divided in different ways."""
    reasons: tuple[Reason, ...] = ()
    """Ordinary reasons, the one that explains most first."""
    fields: int = 0
    """How many fields of other visits could be loaded at most."""
    every: bool = False
    """Whether everything was asked, also after the answer was clear."""
    made: str = ""
    """When, UTC."""
    software: dict[str, str] = field(default_factory=dict)

    @property
    def before(self) -> float:
        """How many unknown bodies there are for each chance signal, before anybody has looked."""
        return UNKNOWN * self.size**2 / WHOLE_SKY / max(self.false, LEAST)

    @property
    def times(self) -> float:
        """How many times more often a body shows the light of all other images than chance does."""
        return math.prod(look.times for look in self.looks)

    @property
    def after(self) -> float:
        """How many bodies there are for each chance signal with this light in all images."""
        return self.before * self.times

    @property
    def answer(self) -> Answer:
        """What follows from all of it."""
        if self.known:
            return Answer.KNOWN
        if self.times <= AGAINST:
            return Answer.NOTHING
        return Answer.THERE if self.after >= ENOUGH else Answer.UNDECIDED

    @property
    def reason(self) -> Reason | None:
        """The ordinary reason that explains most of the light, if there is one."""
        return next((reason for reason in self.reasons if reason.counts), None)

    def numbers(self) -> dict[str, Any]:
        """Return everything as numbers, ready for a JSON file."""
        said = {"answer": self.answer, "before": self.before, "after": self.after}
        return {**said, **plain(asdict(self))}

    @classmethod
    def of(cls, numbers: Mapping[str, Any]) -> Self:
        """Return the evidence from what `numbers` has returned."""
        values: dict[str, Any] = {one.name: numbers[one.name] for one in fields(cls)}
        values["candidate"] = candidate_of(numbers["candidate"])
        values["looks"] = tuple(_look(look) for look in numbers["looks"])
        values["skipped"] = tuple(numbers["skipped"])
        values["parts"] = _rows(numbers["parts"])
        values["reasons"] = tuple(_reason(reason) for reason in numbers["reasons"])
        return cls(**values)


def _look(stored: Mapping[str, Any]) -> Look:
    values: dict[str, Any] = {**stored, "rows": _rows(stored["rows"])}
    return Look(**values)


def _reason(stored: Mapping[str, Any]) -> Reason:
    values: dict[str, Any] = {**stored, "error": number_of(stored["error"])}
    return Reason(**values)


def _rows(rows: Sequence[Mapping[str, Any]]) -> tuple[Row, ...]:
    found = []
    for row in rows:
        values: dict[str, Any] = {**row, "picture": np.array(row["picture"], float)}
        found.append(Row(**values))
    return tuple(found)


@dataclass(frozen=True)
class Shown:
    """The light along the path of a candidate, in each image that has found it."""

    light: Table
    """Times its weight. No image counts more than it does in the search."""
    weight: Table
    days: Table
    """Since the middle of the visit."""
    detectors: NDArray[np.intp]

    @property
    def signal(self) -> float:
        """Of all images together, in σ."""
        return float(self.light.sum() / np.sqrt(self.weight.sum()))

    def part(self, own: NDArray[np.bool_]) -> tuple[float, float]:
        """Return the signal of some images, and what a steady body shows in them."""
        weight = float(self.weight[own].sum())
        if weight <= 0:
            return 0.0, 0.0
        average = float(self.light.sum() / self.weight.sum())
        return float(self.light[own].sum() / np.sqrt(weight)), average * float(np.sqrt(weight))

    def without(self, touched: NDArray[np.bool_]) -> tuple[float, float, float]:
        """Return what some images change: three numbers.

        The share of the light that is gone without them, its uncertainty, and how much brighter
        they are than the others, in σ. A steady body loses nothing, because the others show as much
        light as before.
        """
        found, expected = self.part(~touched)
        if expected <= 0:
            return 0.0, math.inf, 0.0
        share = float(np.clip(1 - found / expected, 0, 1))
        here, there = float(self.weight[touched].sum()), float(self.weight[~touched].sum())
        if here <= 0:
            return share, 1 / expected, 0.0
        more = self.light[touched].sum() / here - self.light[~touched].sum() / there
        return share, 1 / expected, float(more / np.sqrt(1 / here + 1 / there))

    def strongest(self, count: int = 1) -> list[NDArray[np.bool_]]:
        """Return the images of each of the moments that give most of the signal.

        The telescope takes several images of a place in some minutes. Something that passes, and
        most mistakes of a detector, are in all of them.
        """
        number = moments(self.days)
        light = np.bincount(number, self.light)
        return [number == one for one in np.argsort(-light)[:count]]


def divisions(shown: Shown) -> list[tuple[str, NDArray[np.bool_]]]:
    """Divide the images that have found a candidate: detectors, halves, and without the strongest."""
    found = [
        (f"detector {detector}", shown.detectors == detector)
        for detector in np.unique(shown.detectors).tolist()
    ]
    order = np.argsort(shown.days)
    passed = np.cumsum(shown.weight[order])
    first = np.zeros(len(order), bool)
    first[order[passed <= passed[-1] / 2]] = True
    return [
        *found,
        ("first half of the visit", first),
        ("second half of the visit", ~first),
        ("without its strongest moment", ~shown.strongest()[0]),
    ]


def reasons(shown: Shown, touched: Sequence[tuple[str, str, NDArray[np.bool_]]]) -> list[Reason]:
    """Return how much each ordinary reason explains, the most likely one first.

    One bright moment is also a bright detector, and an asteroid that passes is also a bright
    moment. If several explain the light equally well, the most exact one comes first.

    Parameters
    ----------
    shown
        The light along the path.
    touched
        Further reasons: a name, what exactly, and the images that each of them touches.
    """

    def reason(name: str, about: str, own: NDArray[np.bool_]) -> Reason:
        share, error, brighter = shown.without(own)
        return Reason(name, share, error, about, brighter)

    found = [reason(name, about, own) for name, about, own in touched if own.any()]
    (strongest,) = shown.strongest()
    number = np.count_nonzero(strongest)
    moment = reason("one single moment", f"{number} image{'s' if number > 1 else ''}", strongest)
    alone = shown.light[strongest].sum() > ALONE * shown.light.sum()
    found.append(replace(moment, alone=bool(alone)))
    several = np.unique(shown.detectors).tolist()
    if len(several) > 1:
        each = [
            reason("one single detector", f"detector {one}", shown.detectors == one)
            for one in several
        ]
        found.append(max(each, key=lambda reason: reason.share - reason.error))
    most = max((reason.share for reason in found if reason.counts), default=0.0)

    def place(number: int) -> tuple[bool, bool, float]:
        reason = found[number]
        equal = reason.counts and reason.share + reason.error >= most
        return not reason.counts, not equal, number if equal else -reason.share

    return [found[number] for number in sorted(range(len(found)), key=place)]
