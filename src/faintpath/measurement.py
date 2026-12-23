"""Numbers that say how sure they are and where they come from."""

import hashlib
import json
import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from enum import StrEnum
from typing import Any

from astropy.units import Unit

from faintpath.environment import software_versions


class Origin(StrEnum):
    """How a number came to be."""

    MEASURED = "measured"
    """From data, in a way that anybody can repeat."""
    CALCULATED = "calculated"
    """From a formula. Real data were not asked."""
    PUBLISHED = "published"
    """Taken from somebody else's work."""
    ASSUMED = "assumed"
    """Our own choice."""


@dataclass(frozen=True)
class Recipe:
    """Everything needed to make a result again."""

    task: str
    settings: Mapping[str, Any]
    inputs: Mapping[str, str]
    """Fingerprints of the data, by name."""
    software: Mapping[str, str]

    @classmethod
    def now(cls, task: str, settings: Mapping[str, Any], inputs: Mapping[str, str]) -> "Recipe":
        """Return a recipe for the software that is running."""
        return cls(task, dict(settings), dict(inputs), software_versions())

    @property
    def code(self) -> str:
        """A short code. The same recipe always has the same one."""
        text = json.dumps(asdict(self), sort_keys=True, default=str)
        return hashlib.sha256(text.encode()).hexdigest()[:12]


@dataclass(frozen=True, kw_only=True)
class Measurement:
    """A value with its uncertainty, unit, origin and recipe. None of them can be left out."""

    value: float
    lower: float
    """How far the 68 % range reaches below the value. Infinite if there is no lower limit."""
    upper: float
    unit: str
    """In the notation of astropy, for example ``mag`` or ``arcsec``. Empty for a pure number."""
    origin: Origin
    recipe: str
    """Code of the recipe, or the publication."""
    warnings: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        """Refuse numbers that would mislead."""
        if math.isnan(self.value):
            raise ValueError("a measurement needs a value")
        if not (self.lower >= 0 and self.upper >= 0):
            raise ValueError("a measurement needs an uncertainty on both sides")
        if not self.recipe.strip():
            raise ValueError("a measurement needs a recipe or a source")
        Unit(self.unit)
        if Origin(self.origin) is Origin.MEASURED and self.lower == self.upper == 0:
            raise ValueError("nothing is measured without any uncertainty")

    def __str__(self) -> str:
        """Return the value with as many digits as its uncertainty allows."""
        error = max(e for e in (self.lower, self.upper, 0) if math.isfinite(e))
        digits = max(0, -math.floor(math.log10(error))) if error else 2
        if error and error * 10**digits < 2:  # 0.013 rather than 0.01
            digits += 1
        if f"{self.lower:.{digits}f}" == f"{self.upper:.{digits}f}":
            text = f"{self.value:.{digits}f} ± {self.upper:.{digits}f}"
        else:
            text = f"{self.value:.{digits}f} (+{self.upper:.{digits}f} −{self.lower:.{digits}f})"
        return f"{text} {self.unit}".rstrip()
