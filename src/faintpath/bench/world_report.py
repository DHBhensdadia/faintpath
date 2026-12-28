"""Compare the known bodies that were found with those that our limits promise.

Every visit gets a chance before anybody looks at its result. The light of the body comes from its
other visits, and the light that is needed comes from the synthetic planets of this one. If the limits
are right, the number of bodies found is as large as the sum of these chances.
"""

import csv
import io
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cached_property
from itertools import pairwise

import numpy as np
from numpy.typing import NDArray
from scipy.special import ndtr

from faintpath.bench.world_search import Truth
from faintpath.bench.worlds import FAINTEST, FEWEST, MOVED, NEAREST, Plan
from faintpath.chance import ALARM
from faintpath.engine import Candidate
from faintpath.limits import HALF
from faintpath.motion import directions
from faintpath.orbit_search import SAME
from faintpath.outcome import share
from faintpath.results import Result

type Table = NDArray[np.float64]

TURNING = 0.1
"""Bodies turn and their colours differ, so their light changes by about this share."""
SIMILAR = 0.5
"""Planets whose distances differ by this factor (as natural logarithm) count for a body."""
INSIDE = 150.0
"""Planets farther from the middle than this do not count, in arcseconds in each direction. They can
leave the field during the visit, and the body does so less often."""
GROUPS = 0.0, 0.1, 0.5, 0.9, 1.0
"""Borders between the chances that are compared one by one."""
SURE = 0.95
"""Share of all cases that the stated ranges of numbers hold."""
DOUBTFUL = 0.05
"""If chance makes such a difference less often than this, the limits are called wrong."""
RANGE = 0.68
"""Share of the cases in which the true distance is in the stated range."""
CENTRE = 266.405, -28.936
"""RA and Dec of the centre of the Milky Way."""
CROWDED = 20.0
"""So close to it, in degrees, false candidates are counted apart. This was decided after the first
examination, which had most of them there."""
COVERED = 0.3
"""If more than this share of the weight is missing, a star is named as the reason."""
OPENING = (
    "Known distant bodies, searched as if nobody knew them. The search gets a position up to "
    f"{MOVED:g}″ beside the body in each direction, and not its name. How likely it is found is "
    "calculated from its light in other visits, and from the light that synthetic planets need in "
    "this one. If the limits of our searches are right, as many bodies are found as these chances "
    "promise together."
)

STRANGERS = (
    "No known body is at these places. After so many searches, signals like these have to appear by "
    "chance, or because a star was not removed well. Nothing else confirms them."
)


@dataclass(frozen=True)
class Row:
    """One visit of a known body that was searched."""

    result: Result
    truth: Truth
    expected: tuple[float, float]
    """Light of the body in this visit as its other visits tell it, in µJy, with its uncertainty. NaN
    if there is no other visit."""

    @property
    def found(self) -> bool:
        """Whether the search has found the body."""
        return self.truth.found is not None

    @property
    def candidate(self) -> Candidate | None:
        """The candidate that is the body."""
        number = self.truth.found
        return None if number is None else self.result.outcome.candidates[number]

    @cached_property
    def chance(self) -> float:
        """How likely such a body is found in this visit, according to our limits."""
        limits, (light, error) = self.result.outcome.limits, self.expected
        if limits is None or np.isnan(light):
            return np.nan
        needed = limits.needed[0]
        distance = np.sqrt(self.truth.appearance.sun * self.truth.appearance.distance)
        weight = np.exp(-0.5 * (np.log(limits.distance / distance) / SIMILAR) ** 2)
        weight *= ~np.isnan(needed) & (np.abs(limits.places) < INSIDE).all(axis=1)
        if not weight.any():
            return np.nan
        enough = ndtr((light - np.nan_to_num(needed, nan=0)) / error)
        return float(weight @ enough / weight.sum())

    @property
    def away(self) -> float:
        """How far the candidate is from the body in arcseconds, or NaN if there is none."""
        number = self.truth.found
        return np.nan if number is None else self.truth.away[number]

    @cached_property
    def others(self) -> list[Candidate]:
        """All candidates that are neither this body nor another known world."""
        known = self.result.outcome.names.known
        places = zip(self.truth.away, self.truth.same, strict=True)
        return [
            self.result.outcome.candidates[number]
            for number, (away, same) in enumerate(places)
            if away >= SAME and not same and number not in known
        ]

    @property
    def from_centre(self) -> float:
        """How far the field is from the centre of the Milky Way in degrees."""
        field = self.result.outcome.field
        return float(np.degrees(np.arccos(directions(field.ra, field.dec) @ directions(*CENTRE))))

    @property
    def right_distance(self) -> bool | None:
        """Whether the true distance is in the stated range, if the body was found."""
        if self.candidate is None or self.candidate.distances is None:
            return None
        near, far = self.candidate.distances
        return near <= self.truth.appearance.distance <= far

    @property
    def why(self) -> str:
        """Why the body was not found, from what was measured along its known path."""
        truth, (light, error) = self.truth, self.expected
        if self.found:
            return ""
        level = self.result.outcome.chance.level()
        if any(truth.same):
            number = truth.same.index(True)
            signal, away = self.result.outcome.candidates[number].signal, truth.away[number]
            return (
                f"its light is a candidate of {signal:.1f} σ, but on a wrong orbit: {away:.0f}″ off"
            )
        if np.isnan(truth.signal):
            return "no image shows its path"
        if truth.signal > level:
            return f"the search did not follow it, although its path has {truth.signal:.1f} σ"
        few = f"{max(truth.signal, 0):.1f} σ on its path, {level:.1f} are needed"
        if truth.hidden > COVERED:
            return f"{few}. A star hides {100 * truth.hidden:.0f} % of it"
        if truth.light < light - 2 * np.hypot(error, truth.error):
            return f"{few}. In its other visits it is brighter"
        return f"too faint: {few}"


def rows(searches: Sequence[tuple[Result, Truth]]) -> list[Row]:
    """Return all searches, the brightest bodies first, with the light from the other visits."""
    own: dict[str, list[Truth]] = {}
    for _, truth in searches:
        own.setdefault(truth.appearance.number, []).append(truth)
    bright = {k: min(one.appearance.magnitude for one in seen) for k, seen in own.items()}
    found = []
    for result, truth in searches:
        others = [one for one in own[truth.appearance.number] if one is not truth]
        found.append(Row(result, truth, expected_light(truth, others)))
    return sorted(
        found,
        key=lambda row: (
            bright[row.truth.appearance.number],
            row.truth.appearance.number,
            row.truth.appearance.first,
        ),
    )


def expected_light(truth: Truth, others: Sequence[Truth]) -> tuple[float, float]:
    """Return the light of a body in one visit, from what it was in others, and its uncertainty."""
    here = truth.appearance.sun * truth.appearance.distance
    known = [one for one in others if np.isfinite(one.light) and one.error > 0]
    if not known:
        return np.nan, np.nan
    nearer = np.array([(one.appearance.sun * one.appearance.distance / here) ** 2 for one in known])
    light = nearer * [one.light for one in known]
    weight = 1 / (nearer * [one.error for one in known]) ** 2
    usual = float(weight @ light / weight.sum())
    return usual, float(np.hypot(weight.sum() ** -0.5, TURNING * usual))


def spread(chances: Table) -> Table:
    """Return how likely each number of successes is, from none to all."""
    every = np.ones(1)
    for chance in chances:
        every = np.convolve(every, [1 - chance, chance])
    return every


def unlikely(chances: Table, count: int) -> float:
    """Return how often chance alone gives a number that is as unlikely as this one, or more."""
    every = spread(chances)
    return float(min(every[every <= every[count] * (1 + 1e-9)].sum(), 1))


def usual_range(chances: Table) -> tuple[int, int]:
    """Return the smallest and largest number of successes that are no surprise."""
    reached = np.cumsum(spread(chances))
    low, high = np.searchsorted(reached, [(1 - SURE) / 2, (1 + SURE) / 2])
    return int(low), int(high)


def in_a_table(name: str) -> str:
    """Return a name for a cell of a table. The stroke in G!kun||'homdima would end the cell."""
    return name.replace("|", r"\|")


@dataclass(frozen=True)
class Report:
    """The whole examination."""

    rows: Sequence[Row]
    plan: Plan

    @property
    def judged(self) -> list[Row]:
        """The searches with a chance. Without another visit, nobody knows how bright a body is."""
        return [row for row in self.rows if not np.isnan(row.chance)]

    def summary(self) -> str:
        """Return what the examination says, in words and one small table."""
        rows, judged = self.rows, self.judged
        count = len({row.truth.appearance.number for row in rows})
        wanted = len(self.plan.searched)
        lines = [f"{len(rows)} of {wanted} visits were searched, of {count} known bodies."]
        if not judged:
            return "\n".join([*lines, "There is nothing to compare yet."])
        chances = np.array([row.chance for row in judged])
        found = np.array([row.found for row in judged])
        likely, doubt = unlikely(chances, int(found.sum())), np.sum(chances * (1 - chances))
        wrong = "are easier" if found.sum() > chances.sum() else "are harder"
        verdict = (
            f"{wrong} to find than our limits say" if likely < DOUBTFUL else "agree with our limits"
        )
        lines += [
            "",
            f"**{found.sum()} were found, and {chances.sum():.1f} ± {np.sqrt(doubt):.1f} were "
            + "expected.** Chance alone gives a difference like this, or a larger one, in "
            + f"{100 * likely:.0f} of 100 cases, so the real bodies {verdict}.",
            "",
            "| Chance to be found, stated before | Visits | Expected | Usual range | Found |",
            "|---|---|---|---|---|",
        ]
        for low, high in pairwise(GROUPS):
            inside = (chances >= low) & ((chances < high) | (high == 1))
            if inside.any():
                least, most = usual_range(chances[inside])
                lines.append(
                    f"| {100 * low:.0f} to {100 * high:.0f} % | {inside.sum()} | "
                    f"{chances[inside].sum():.1f} | {least} to {most} | {found[inside].sum()} |"
                )
        return "\n".join([*lines, "", *self._found(), self._others()])

    def _found(self) -> list[str]:
        """Return how good the places and distances of the bodies found are."""
        away = [row.away for row in self.rows if row.found]
        if not away:
            return []
        places = (
            f"- Places: half of the bodies found are within {np.median(away):.1f}″ of the place "
            f"from JPL, 95 % within {np.quantile(away, 0.95):.1f}″, and all within "
            f"{max(away):.1f}″."
        )
        inside = [row.right_distance for row in self.rows if row.right_distance is not None]
        if not inside:
            return [places]
        low, high = usual_range(np.full(len(inside), RANGE))
        distances = (
            f"- Distances: the true one is in the stated 68 % range for {sum(inside)} of "
            f"{len(inside)}. Usual are {low} to {high}."
        )
        return [places, distances]

    def _others(self) -> str:
        """Return in how many searches there is a candidate that nobody knows."""
        some = np.array([bool(row.others) for row in self.rows])
        crowded = np.array([row.from_centre < CROWDED for row in self.rows])
        low, high = usual_range(np.full(len(some), ALARM))
        line = (
            f"- Other candidates: in {some.sum()} of {len(some)} searches. Chance alone gives about "
            f"{ALARM * len(some):.0f} (usual are {low} to {high}), because a signal counts as a "
            f"candidate if chance reaches it in 1 of {1 / ALARM:.0f} searches."
        )
        if crowded.any() and not crowded.all():
            line += (
                f" Closer than {CROWDED:g}° to the centre of the Milky Way it is {some[crowded].sum()}"
                f" of {crowded.sum()}, everywhere else {some[~crowded].sum()} of {(~crowded).sum()}."
            )
        return line

    def _strangers(self) -> list[str]:
        """Return a line for each candidate that is no known body."""
        lines = [
            "| In the search for | Visit from | RA, Dec | Signal | Chance alone reaches it in "
            + "| Distance | From the centre of the Milky Way |",
            "|---|---|---|---|---|---|---|",
        ]
        for row in self.rows:
            one, chance = row.truth.appearance, row.result.outcome.chance
            lines += [
                f"| {in_a_table(one.name)} | {one.day} | {own.ra:.4f}, {own.dec:+.4f} | {own.signal:.1f} σ | "
                f"{share(chance(own.signal))} | {own.distance:.0f} AU | "
                f"{row.from_centre:.0f}° |"
                for own in row.others
            ]
        return lines

    def page(self, picture: str = "") -> str:
        """Return everything as a page in Markdown.

        `picture` is the address of the drawing.
        """
        made = sorted(row.result.made for row in self.rows)
        software = Counter(
            row.result.recipe.software.get("faintpath", "") for row in self.rows
        ).most_common()
        lines = [
            OPENING,
            "",
            f"Searched from {made[0][:10]} to {made[-1][:10]} with "
            + " and ".join(f"faintpath {number}" for number, _ in software)
            + f". The list of images is from {self.plan.images[:10]}."
            if made
            else "",
            "",
            self.summary(),
            "",
        ]
        if picture:
            lines += [f"![Share of the bodies found against their brightness]({picture})", ""]
        rule = (
            f"The rule: V {FAINTEST:g} or brighter according to JPL, at least {NEAREST:g} AU away, "
            f"and a finished visit with at least {FEWEST} images. These visits of the same bodies "
            "do not fulfil it:"
        )
        left = [one for one in self.plan.visits if one.left_out]
        lines += ["## Every search", "", *self._table(), ""]
        if any(row.others for row in self.rows):
            lines += ["## Other candidates", "", STRANGERS, "", *self._strangers(), ""]
        lines += ["## Left out", "", rule, ""]
        lines += [f"- {one.name}, {one.day}: {one.left_out}" for one in left]
        here = {row.truth.appearance.key for row in self.rows}
        absent = [one for one in self.plan.searched if one.key not in here]
        if absent:
            lines += ["", "Not searched yet:", ""]
            lines += [f"- {one.name}, {one.day}" for one in absent]
        if self.plan.dark:
            lines += ["", f"JPL knows no brightness of {self.plan.dark} other bodies."]
        return "\n".join([*lines, ""])

    def _table(self) -> list[str]:
        """Return a line for each search."""
        lines = [
            "| Body | Visit from | Distance | V | Chance | Found | Signal | Off by | "
            + "Measured distance | Why not |",
            "|---|---|---|---|---|---|---|---|---|---|",
        ]
        for row in self.rows:
            one, own = row.truth.appearance, row.candidate
            cells = [
                in_a_table(one.name),
                one.day,
                f"{one.distance:.1f} AU",
                f"{one.magnitude:.1f}",
                "?" if np.isnan(row.chance) else f"{100 * row.chance:.0f} %",
                "yes" if row.found else "**no**",
                *("", "", ""),
                row.why,
            ]
            if own:
                near, far = own.distances or (np.nan, np.nan)
                ends = f"{near:.0f} to {far:.0f}" if np.isfinite(far) else f"over {near:.0f}"
                cells[6:9] = [
                    f"{own.signal:.1f} σ",
                    f"{row.away:.1f}″",
                    f"{own.distance:.0f} AU ({ends})",
                ]
            lines.append(f"| {' | '.join(cells)} |")
        return lines

    def csv(self) -> str:
        """Return all numbers as the text of a CSV file."""
        text = io.StringIO(newline="")
        lines = csv.writer(text)
        lines.writerow(COLUMNS)
        for row in self.rows:
            truth, one, own = row.truth, row.truth.appearance, row.candidate
            limits = row.result.outcome.limits
            near, far = own.distances or (np.nan, np.nan) if own else (np.nan, np.nan)
            half = limits.magnitude(HALF)[0] if limits else np.nan
            lines.writerow(
                [
                    one.number,
                    one.name,
                    f"{one.first:.5f}",
                    f"{one.last:.5f}",
                    truth.shown,
                    f"{one.magnitude:.2f}",
                    f"{one.sun:.3f}",
                    f"{one.distance:.3f}",
                    f"{truth.light:.2f}",
                    f"{truth.error:.2f}",
                    f"{row.expected[0]:.2f}",
                    f"{row.expected[1]:.2f}",
                    f"{half:.2f}",
                    f"{row.chance:.3f}",
                    "yes" if row.found else "no",
                    f"{truth.signal:.2f}",
                    f"{row.result.outcome.chance.level():.2f}",
                    f"{truth.hidden:.2f}",
                    f"{own.signal:.2f}" if own else "",
                    f"{row.away:.2f}" if own else "",
                    f"{own.distance:.2f}" if own else "",
                    f"{near:.2f}" if own else "",
                    f"{far:.2f}" if own else "",
                    len(row.others),
                    row.why,
                    row.result.code,
                    truth.command,
                ]
            )
        return text.getvalue()


COLUMNS = (
    "number",
    "name",
    "first_mjd_utc",
    "last_mjd_utc",
    "images",
    "v_jpl",
    "sun_au",
    "distance_au",
    "light_ujy",
    "light_error_ujy",
    "light_other_visits_ujy",
    "light_other_visits_error_ujy",
    "v_half_found",
    "chance",
    "found",
    "signal_on_path",
    "signal_needed",
    "hidden_share",
    "signal_found",
    "off_by_arcsec",
    "distance_found_au",
    "distance_low_au",
    "distance_high_au",
    "other_candidates",
    "why_not",
    "result",
    "command",
)
