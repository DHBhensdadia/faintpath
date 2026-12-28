"""Turn found and missed planets into scores, and compare two engines."""

import json
import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from functools import cached_property
from itertools import chain
from pathlib import Path
from typing import Any, Self

import numpy as np
from numpy.typing import NDArray

from faintpath.completeness import Curve, fit_curve, resample
from faintpath.measurement import Measurement, Origin, Recipe

FALSE_ALARMS = 0.05
"""Share of empty searches that may give a false alarm."""
REPEATS = 200
"""Random selections used to find an uncertainty."""
SMALLEST = 1e-3
"""No measured value is more certain than this."""
CLEAR = 1.5
"""A planet is clearly found from this multiple of the level on. Nearly every engine should keep it."""


@dataclass(frozen=True)
class Answers:
    """What an engine found among the planted planets of one population."""

    magnitude: NDArray[np.float64]
    """Magnitudes, one row for each trial."""
    signal: NDArray[np.float64]
    """Strongest signal at the place of each planet, or 0 if the engine reported nothing."""

    def curve(
        self,
        level: float,
        trials: NDArray[np.intp] | slice = slice(None),
        near: Curve | None = None,
    ) -> Curve:
        """Fit the share of planets found above a signal level."""
        found = self.signal[trials] > level
        return fit_curve(self.magnitude[trials].ravel(), found.ravel(), near)


@dataclass(frozen=True)
class FieldResult:
    """Everything the bench learned about one engine in one field."""

    engine: str
    field: str
    empty: NDArray[np.float64]
    """Strongest signal in each search with the visit in another order."""
    answers: Mapping[str, Answers]
    """By population."""
    false_candidates: tuple[float, ...]
    """Signals of candidates above the level in the real images, where no planet is known."""
    known: Mapping[str, tuple[float, float]]
    """Real objects: signal, and distance from the true place in arcseconds."""
    recipe: Recipe

    @cached_property
    def level(self) -> float:
        """The signal that only a few empty searches reach."""
        return float(np.quantile(self.empty, 1 - FALSE_ALARMS))

    @cached_property
    def curves(self) -> dict[str, Curve]:
        """The fitted share of planets found, by population."""
        return {name: answers.curve(self.level) for name, answers in self.answers.items()}

    @cached_property
    def other_levels(self) -> list[float]:
        """The level for many random selections of the empty searches."""

        def level(chosen: NDArray[np.intp]) -> float:
            return float(np.quantile(self.empty[chosen], 1 - FALSE_ALARMS))

        return resample(level, len(self.empty), REPEATS, seed=1)

    @cached_property
    def other_curves(self) -> dict[str, list[Curve]]:
        """The curves for many random selections of planets and of empty searches."""

        def curves(answers: Answers, near: Curve) -> list[Curve]:
            levels = iter(self.other_levels)
            return resample(
                lambda trials: answers.curve(next(levels), trials, near),
                len(answers.magnitude),
                REPEATS,
                seed=2,
            )

        return {name: curves(a, self.curves[name]) for name, a in self.answers.items()}

    def depths(self, population: str, share: float = 0.5) -> NDArray[np.float64]:
        """Return the depth for many random selections of planets and of empty searches."""
        return np.array([curve.magnitude(share) for curve in self.other_curves[population]])

    def depth(self, population: str, share: float = 0.5) -> Measurement | None:
        """Return the magnitude at which a share of the planets is found, or None if never."""
        curve = self.curves[population]
        value = curve.magnitude(share)
        if math.isnan(value):
            return None
        warnings = []
        if self.false_candidates:
            count = len(self.false_candidates)
            warnings.append(f"{count} false candidate{'s' * (count > 1)} above the level")
        bright = float(curve.share(self.answers[population].magnitude.min()))
        if bright < 0.95:
            warnings.append(f"only {100 * bright:.0f} % of the bright planets are found")
        # Never reaching the share is worse than every depth.
        others = np.nan_to_num(self.depths(population, share), nan=-np.inf)
        return self._measured(value, others, "mag", warnings)

    def found_shares(self, population: str) -> NDArray[np.float64]:
        """Return the share of planets found for many random selections."""
        answers, levels = self.answers[population], iter(self.other_levels)

        def share(trials: NDArray[np.intp]) -> float:
            return 100 * float((answers.signal[trials] > next(levels)).mean())

        return np.array(resample(share, len(answers.signal), REPEATS, seed=2))

    def found(self, population: str) -> Measurement:
        """Return the share of all planets that was found. It exists for every engine."""
        value = 100 * float((self.answers[population].signal > self.level).mean())
        return self._measured(value, self.found_shares(population), "%", [])

    def alarm_level(self) -> Measurement:
        """Return the signal above which a candidate counts."""
        return self._measured(self.level, self.other_levels, "", [])

    def _measured(
        self,
        value: float,
        others: list[float] | NDArray[np.float64],
        unit: str,
        warnings: list[str],
    ) -> Measurement:
        lower, upper = _errors(value, others)
        return Measurement(
            value=value,
            lower=max(lower, SMALLEST),
            upper=max(upper, SMALLEST),
            unit=unit,
            origin=Origin.MEASURED,
            recipe=self.recipe.code,
            warnings=tuple(warnings),
        )

    def to_dict(self) -> dict[str, Any]:
        """Return everything as simple values, for a file."""
        return {
            "engine": self.engine,
            "field": self.field,
            "empty": self.empty.tolist(),
            "answers": {
                name: {
                    "magnitude": a.magnitude.tolist(),
                    "signal": a.signal.tolist(),
                }
                for name, a in self.answers.items()
            },
            "false_candidates": list(self.false_candidates),
            "known": {name: list(pair) for name, pair in self.known.items()},
            "recipe": asdict(self.recipe),
        }

    @classmethod
    def from_dict(cls, stored: dict[str, Any]) -> Self:
        """Read what `to_dict` wrote."""
        return cls(
            engine=stored["engine"],
            field=stored["field"],
            empty=np.array(stored["empty"]),
            answers={
                name: Answers(np.array(a["magnitude"]), np.array(a["signal"]))
                for name, a in stored["answers"].items()
            },
            false_candidates=tuple(stored["false_candidates"]),
            known={name: (pair[0], pair[1]) for name, pair in stored["known"].items()},
            recipe=Recipe(**stored["recipe"]),
        )


def save(results: list[FieldResult], path: Path) -> None:
    """Write results to a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps([r.to_dict() for r in results], separators=(",", ":")) + "\n")


def load(path: Path) -> list[FieldResult]:
    """Read results from a file."""
    return [FieldResult.from_dict(r) for r in json.loads(path.read_text())]


def _errors(value: float, others: list[float] | NDArray[np.float64]) -> tuple[float, float]:
    """Return how far the central 68 % of other results reach below and above a value."""
    low, high = np.quantile(others, [0.16, 0.84], method="nearest")
    return max(0.0, value - float(low)), max(0.0, float(high) - value)


def difference(old: FieldResult, new: FieldResult, population: str) -> Measurement:
    """Return how much better the new engine is.

    The result is the change of the depth in magnitudes. If one of the engines never finds half of
    the planets, it is the change of the share of all planets found, in percent.

    Both engines were tested on the same planets, and their empty searches had the same orders. The
    same random selections are used for both, so whatever they share cancels out.
    """
    planets = old.answers[population].magnitude, new.answers[population].magnitude
    if old.field != new.field or not np.array_equal(*planets) or len(old.empty) != len(new.empty):
        raise ValueError("only results for the same planets in the same field can be compared")
    before, after = old.depth(population), new.depth(population)
    if before and after:
        unit = "mag"
        # Never finding half of the planets is worse than every depth, and equal to itself.
        depths = [np.nan_to_num(r.depths(population), nan=-1e9) for r in (old, new)]
        changes = depths[1] - depths[0]
    else:
        unit = "%"
        before, after = old.found(population), new.found(population)
        changes = new.found_shares(population) - old.found_shares(population)
    value = after.value - before.value
    lower, upper = _errors(value, changes)
    identical = not changes.any() and not value
    smallest = 0.0 if identical else SMALLEST
    return Measurement(
        value=value,
        lower=max(lower, smallest),
        upper=max(upper, smallest),
        unit=unit,
        origin=Origin.CALCULATED if identical else Origin.MEASURED,
        recipe=f"{old.recipe.code} and {new.recipe.code}",
        warnings=("both engines gave identical answers",) if identical else (),
    )


def verdict(change: Measurement) -> str:
    """Say in one word whether a change is real. It has to exceed twice its uncertainty."""
    if change.value - 2 * change.lower > 0:
        return "better"
    if change.value + 2 * change.upper < 0:
        return "worse"
    return "same"


def score_table(results: list[FieldResult]) -> str:
    """Return the scores of an engine as a table in Markdown."""
    titles = [
        "Field",
        "Half found, any orbit",
        "Half found, near-circular orbit",
        "80 % found, any orbit",
        "All planets, any orbit",
        "Alarm level (σ)",
        "False candidates",
    ]
    lines = ["| " + " | ".join(titles) + " |", "|" + "---|" * len(titles)]
    for r in results:
        cells = [
            r.field,
            str(r.depth("any-orbit") or "never"),
            str(r.depth("near-circular") or "never"),
            str(r.depth("any-orbit", 0.8) or "never"),
            str(r.found("any-orbit")),
            str(r.alarm_level()),
            ", ".join(f"{s:.1f}σ" for s in r.false_candidates) or "none",
        ]
        lines.append("| " + " | ".join(cells) + " |")
    lines += [
        f"\nReal object: {name} found with {signal:.1f}σ, {away:.1f}″ from its true place."
        if signal
        else f"\nReal object: {name} was not found."
        for r in results
        for name, (signal, away) in r.known.items()
    ]
    return "\n".join(lines)


def comparison_table(old: list[FieldResult], new: list[FieldResult]) -> str:
    """Return the change from one engine to another as a table in Markdown."""
    before = {r.field: r for r in old}
    lines = [
        "| Field | Change, any orbit | Verdict | Change, near-circular orbit | Verdict |",
        "|---|---|---|---|---|",
    ]
    for r in new:
        if r.field in before:
            cells = [r.field]
            for population in ("any-orbit", "near-circular"):
                change = difference(before[r.field], r, population)
                sign = "+" if change.value > 0 else ""
                cells += [f"{sign}{change}", verdict(change)]
            lines.append("| " + " | ".join(cells) + " |")
    changed = [(before[r.field], r) for r in new if r.field in before]
    lines += [
        "",
        clear_changes("Clearly found before, lost now", changed),
        clear_changes("Lost before, clearly found now", [(late, early) for early, late in changed]),
    ]
    return "\n".join(lines)


def clear_changes(title: str, pairs: list[tuple[FieldResult, FieldResult]]) -> str:
    """Say how many planets the first engine of each pair finds clearly and the second one loses.

    A few bright planets among thousands do not change the depth, but losing them is a mistake.
    """
    lost: dict[str, list[float]] = {}
    clear = 0
    for finds, loses in pairs:
        for population, answers in finds.answers.items():
            clearly = answers.signal > CLEAR * finds.level
            gone = clearly & (loses.answers[population].signal <= loses.level)
            clear += int(clearly.sum())
            lost.setdefault(finds.field, []).extend(answers.signal[gone].tolist())
    signals = sorted(chain(*lost.values()), reverse=True)
    if not signals:
        return f"{title}: none of {clear:,} planets."
    where = ", ".join(f"{field} {len(own)}" for field, own in lost.items() if own)
    strongest = ", ".join(f"{signal:.1f}" for signal in signals[:5])
    return (
        f"{title}: {len(signals)} of {clear:,} planets ({where}). The strongest had {strongest}σ."
    )
