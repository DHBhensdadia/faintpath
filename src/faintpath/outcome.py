"""What a search has found: its numbers, and the text, the tables and the drawing made from them.

A search that has just ended and one that was stored months ago are shown by the same functions, so
both look the same.
"""

import csv
import io
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any, Self

import numpy as np

from faintpath.chance import ALARM, LEAST, Chance
from faintpath.engine import Candidate
from faintpath.limit_drawing import draw_limits
from faintpath.limits import HALF, MOST, Limits
from faintpath.motion import directions
from faintpath.orbit_search import EDGE
from faintpath.square import SquareField
from faintpath.worlds import Seen

ENOUGH = 10
"""Limits are not stated with fewer planets than this."""
COLUMNS = (
    "signal",
    "ra_deg",
    "dec_deg",
    "mjd_utc",
    "distance_au",
    "distance_low_au",
    "distance_high_au",
    "motion_east_arcsec_per_day",
    "motion_north_arcsec_per_day",
    "light_ujy",
    "chance",
    "candidate",
    "known_as",
)

UNUSUAL_PLACE = """This place is unusual: false signals are much stronger than in other places, most often because
of a very bright star. Every chance stated here comes from this place alone, and is less certain."""
CENTRE, CROWDED = (266.405, -28.936), 20.0
"""The centre of the Milky Way, and how far from it false candidates are more frequent, in degrees."""
NEAR_THE_CENTRE = """This place is closer than 20° to the centre of the Milky Way. Searches there had three times more
false candidates than stated here (4 in 24 searches, 1.2 expected). So test it before you believe it."""
LEGEND = """signal: how far the light stands out, in units of the noise
place:  in the middle of the visit, seen from the centre of the Earth
68 %:   the true distance is in this range in at least 68 % of all cases, also for bodies with a
        strong colour
motion: its own, without the shift that comes from the motion of the Earth
light:  average over all images. Usually 5 to 30 % is missing, because the model explains a part
        of a slow body as fixed light
chance: how many searches show such a strong signal although nothing moves"""


@dataclass(frozen=True)
class Names:
    """Which candidates are known worlds. JPL is asked, and it learns new names every week."""

    known: Mapping[int, str]
    """Names by the number of the candidate, counted from 0."""
    missed: tuple[Seen, ...] = ()
    """Known worlds in this field that were not found."""
    asked: str = ""
    """When JPL was asked, UTC. Empty if it did not answer."""


@dataclass(frozen=True)
class Outcome:
    """Everything a search has found out about one visit of a place."""

    field: SquareField
    when: str
    """First and last day of the visit."""
    distances: tuple[float, float]
    """Nearest and farthest distance of the search in AU."""
    stays_from: float
    """A body in the middle of the field stays in it during the visit from this distance on."""
    orbits: int
    signals: tuple[Candidate, ...]
    """All signals, strongest first, also those that chance explains."""
    chance: Chance
    limits: Limits | None = None
    """None if no synthetic planets were added."""
    names: Names = Names({})

    @property
    def unknown(self) -> list[int]:
        """Numbers of the candidates that are no known worlds, counted from 0."""
        return [k for k in range(len(self.candidates)) if k not in self.names.known]

    @property
    def candidates(self) -> list[Candidate]:
        """The signals that chance hardly explains."""
        return [signal for signal in self.signals if self.chance(signal.signal) < ALARM]

    def _near_the_centre(self) -> bool:
        """Whether the field is so close to the centre of the Milky Way that the chance is too small."""
        here, there = directions(*np.transpose([(self.field.ra, self.field.dec), CENTRE]))
        return float(here @ there) > np.cos(np.radians(CROWDED))

    @property
    def measured(self) -> Limits | None:
        """The limits, if they come from enough planets to be stated."""
        return self.limits if self.limits and self.limits.count >= ENOUGH else None

    def text(self) -> str:
        """Return everything in words and tables."""
        nearest, farthest = self.distances
        strong, chance = self.candidates, self.chance
        lines = [
            self._leaving(),
            f"{self.orbits:,} orbits from {nearest:g} to {farthest:g} AU were tried at every place "
            + f"that is at least {EDGE:.0f}″ away from the border.",
        ]
        if strong:
            lines += [table(strong, self.names.known, chance), answer(strong, chance)]
            for world in self.names.missed:
                bright = "" if world.magnitude is None else f" (V {world.magnitude:g})"
                lines.append(f"Known in this field, but not found: {world.name}{bright}")
        else:
            lines.append("No candidate." + strongest(self.signals, chance))
        lines.append(
            f"In this place, chance alone reaches {chance.level():.1f} σ in 1 of {1 / ALARM:.0f} "
            f"searches. Whoever searches {1 / ALARM:.0f} places must expect one false candidate."
        )
        if chance.unusual():
            lines.append(UNUSUAL_PLACE)
        if self.unknown and self._near_the_centre():
            lines.append(NEAR_THE_CENTRE)
        if strong:
            lines.append(LEGEND)
        if self.measured:
            lines.append(self.measured.text())
        elif self.limits:
            lines.append(
                f"Its limits are not known. Only {self.limits.count} synthetic planets could be used, "
                f"because others have no\nroom or are beside a candidate."
            )
        return "\n".join(lines)

    def summary(self) -> str:
        """Return the outcome in a few words."""
        known = self.names.known
        strong = self.candidates
        if strong:
            named = [known.get(k, "not known") for k in range(len(strong))]
            text = f"{len(strong)} candidate{'s' * (len(strong) > 1)}: {', '.join(named)}"
        else:
            text = "no candidate"
        limit = self.measured.magnitude(HALF)[0] if self.measured else -math.inf
        return text + (f", limit V {limit:.2f}" if math.isfinite(limit) else "")

    def table(self) -> str:
        """Return all signals as the text of a CSV file."""
        text = io.StringIO(newline="")
        lines = csv.writer(text)
        lines.writerow(COLUMNS)
        for k, candidate in enumerate(self.signals):
            near, far = candidate.distances or (np.nan, np.nan)
            east, north = candidate.motion or (np.nan, np.nan)
            chance = self.chance(candidate.signal)
            lines.writerow(
                [
                    f"{candidate.signal:.2f}",
                    f"{candidate.ra:.6f}",
                    f"{candidate.dec:.6f}",
                    f"{candidate.mjd:.5f}",
                    f"{candidate.distance:.2f}",
                    f"{near:.2f}",
                    f"{far:.2f}",
                    f"{east:.4f}",
                    f"{north:.4f}",
                    f"{candidate.light or np.nan:.2f}",
                    f"{max(chance, LEAST):.3g}",
                    "yes" if chance < ALARM else "no",
                    self.names.known.get(k, ""),
                ]
            )
        return text.getvalue()

    def drawing(self) -> str:
        """Return the limits as the text of an SVG file, or nothing if they are not known."""
        if self.measured is None:
            return ""
        title = (
            f"What the search at {place(self.field.ra, self.field.dec)}, {self.when}, would have"
        )
        return draw_limits(f"{title} found", self.measured, self.field.size)

    def numbers(self) -> dict[str, Any]:
        """Return everything as numbers with all their digits, ready for a JSON file."""
        return plain({**vars(self), "field": asdict(self.field), "names": asdict(self.names)})

    @classmethod
    def of(cls, numbers: Mapping[str, Any]) -> Self:
        """Return the outcome from what `numbers` has returned."""
        limits, names = numbers["limits"], numbers["names"]
        chance = numbers["chance"]
        return cls(
            field=SquareField(**numbers["field"]),
            when=str(numbers["when"]),
            distances=_two(numbers["distances"]),
            stays_from=number_of(numbers["stays_from"]),
            orbits=int(numbers["orbits"]),
            signals=tuple(candidate_of(signal) for signal in numbers["signals"]),
            chance=Chance(
                *(number_of(chance[name]) for name in ("start", "count", "covered")),
                tops=tuple(map(number_of, chance["tops"])),
            ),
            limits=None
            if limits is None
            else Limits(
                *(np.array(limits[name], float) for name in ("distance", "places", "needed")),
                searched=_two(limits["searched"]),
                predicted=np.array(limits["predicted"], bool),
                found=np.array(limits["found"], bool),
            ),
            names=Names(
                {int(number): str(name) for number, name in names["known"].items()},
                tuple(Seen(**world) for world in names["missed"]),
                str(names["asked"]),
            ),
        )

    def _leaving(self) -> str:
        """Return which bodies stay in the field during the visit."""
        if self.stays_from <= self.distances[0]:
            return "Every body in the middle of the field stays in it during the whole visit."
        return (
            f"During this visit, a body in the middle of the field can leave it if it is nearer than "
            f"{self.stays_from:.0f} AU.\nThen fewer images show it, and the limits below take that "
            f"into account."
        )


def plain(value: Any) -> Any:
    """Return a value as JSON knows it: NaN becomes nothing, and an infinite number a word."""
    if isinstance(value, (Candidate, Chance, Limits)):
        value = vars(value)
    match value:
        case Mapping():
            return {str(name): plain(part) for name, part in value.items()}
        case np.ndarray() | np.generic():
            return plain(value.tolist())
        case list() | tuple():
            return [plain(part) for part in value]
        case float() if math.isnan(value):
            return None
        case float() if math.isinf(value):
            return "inf" if value > 0 else "-inf"
    return value


def number_of(value: float | str | None) -> float:
    """Return a number that `plain` has stored."""
    return math.nan if value is None else float(value)


def _two(values: Iterable[float | str | None]) -> tuple[float, float]:
    first, second = values
    return number_of(first), number_of(second)


def candidate_of(numbers: Mapping[str, Any]) -> Candidate:
    """Return a candidate that `plain` has stored."""
    values: dict[str, Any] = dict(numbers)
    for name in ("distances", "motion"):
        values[name] = None if values[name] is None else _two(values[name])
    return Candidate(**values)


def share(chance: float) -> str:
    """Return a small chance in words."""
    return f"1 in {1 / chance:,.0f}" if chance >= LEAST else f"below 1 in {1 / LEAST:,.0f}"


def answer(strong: Sequence[Candidate], chance: Chance) -> str:
    """Say in plain words whether the candidates can be chance."""
    lines = []
    for k, candidate in enumerate(strong):
        own = chance(candidate.signal)
        verdict = (
            f"This can be chance: {share(own)} searches show such a signal although nothing moves."
            if own >= LEAST
            else f"Too strong for chance: {share(own)} searches."
        )
        lines.append(f"{k + 1:2d}  {verdict}")
    return "\n".join(["Could it be chance?", *lines])


def strongest(every: Sequence[Candidate], chance: Chance) -> str:
    """Return a sentence about the strongest signal if it is no candidate."""
    if not every:
        return ""
    signal = every[0].signal
    return (
        f" The strongest signal has {signal:.1f} σ. Chance alone reaches this in "
        f"{100 * chance(signal):.0f} of 100 searches."
    )


def table(strong: Sequence[Candidate], names: Mapping[int, str], chance: Chance) -> str:
    """Return the candidates as text."""
    head = f"{'signal':>10s}  {'place (J2000)':22s}{'distance':>9s}{'68 %':>14s}"
    lines = [f"{head}{'motion':>13s}{'light':>11s}{'chance':>17s}"]
    for k, candidate in enumerate(strong):
        near, far = candidate.distances or (np.nan, np.nan)
        limits = f"{near:.0f} to {far:.0f}" if np.isfinite(far) else f"over {near:.0f}"
        motion = np.hypot(*(candidate.motion or (np.nan, np.nan)))
        lines.append(
            f"{k + 1:2d}{candidate.signal:6.1f} σ  {place(candidate.ra, candidate.dec):22s}"
            f"{candidate.distance:6.0f} AU{limits:>14s}{motion:6.2f} ″/day"
            f"{candidate.light or np.nan:7.0f} µJy{share(chance(candidate.signal)):>17s}"
            f"  {names.get(k, 'not known')}"
        )
    return "\n".join(lines)


def place(ra: float, dec: float) -> str:
    """Return a place as hours and degrees, with minutes and seconds."""
    tenths = round(ra * 2400) % (24 * 36000)
    seconds = round(abs(dec) * 3600)
    hours = f"{tenths // 36000:02d}:{tenths // 600 % 60:02d}:{tenths % 600 / 10:04.1f}"
    degrees = f"{seconds // 3600:02d}:{seconds // 60 % 60:02d}:{seconds % 60:02d}"
    return f"{hours} {'-' if dec < 0 else '+'}{degrees}"


@dataclass(frozen=True)
class Compared:
    """How far the numbers of two searches with the same recipe differ.

    The weak signals behind the candidates are not compared. They are noise, and which of them are
    just strong enough for the list changes with the last digit of any number.
    """

    identical: bool
    """Whether every number is the same in every digit, also those of the weak signals."""
    signals: float
    """Largest difference of the signal of a candidate in σ. Infinite if one of the searches has
    more candidates."""
    places: float
    """Largest distance between the places of the same candidate in arcseconds."""
    level: float
    """Difference of the signal that chance reaches, in σ."""
    limits: float
    """Largest difference of the brightness that half and nine of ten planets need, as a share of
    its uncertainty. Infinite if only one of the searches knows it."""

    @classmethod
    def of(cls, old: Outcome, new: Outcome) -> Self:
        """Compare two outcomes."""
        first, second = (plain({**one.numbers(), "names": None}) for one in (old, new))
        signals = places = math.inf
        if len(old.candidates) == len(new.candidates):
            # Two that are equally strong can change their order.
            pairs = [
                (a, min(new.candidates, key=lambda b, a=a: _apart(a, b))) for a in old.candidates
            ]
            signals = max((abs(a.signal - b.signal) for a, b in pairs), default=0.0)
            places = max((_apart(a, b) for a, b in pairs), default=0.0)
        return cls(
            identical=first == second,
            signals=signals,
            places=places,
            level=abs(old.chance.level() - new.chance.level()),
            limits=max(_changed(old.measured, new.measured, share) for share in (HALF, MOST)),
        )


def _apart(one: Candidate, other: Candidate) -> float:
    """Return the distance between two places in arcseconds."""
    middle = SquareField(one.ra, one.dec, 0)
    return float(np.hypot(*middle.offsets(np.array(other.ra), np.array(other.dec))))


def _changed(old: Limits | None, new: Limits | None, share: float) -> float:
    """Return the difference of a limit as a share of its uncertainty."""
    if old is None or new is None:
        return 0.0 if old is new else math.inf
    (before, doubt), (now, _) = old.magnitude(share), new.magnitude(share)
    if before == now:
        return 0.0
    return abs(before - now) / doubt if doubt > 0 and math.isfinite(before - now) else math.inf
