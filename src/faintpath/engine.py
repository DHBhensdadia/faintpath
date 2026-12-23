"""What every search engine must offer, so that engines can be exchanged and compared."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from faintpath.exposure import Exposure


@dataclass(frozen=True)
class SquareField:
    """The area of the sky to search. North is up."""

    ra: float
    """Centre in degrees."""
    dec: float
    size: float
    """Side length in arcseconds."""


@dataclass(frozen=True)
class Candidate:
    """Something that looks like a moving object."""

    signal: float
    """How far it stands out, in units of the noise in the final map (σ)."""
    mjd: float
    """Moment at which the position is given, UTC."""
    ra: float
    dec: float
    distance: float
    """Distance in AU of the orbit that fits best."""


class Search(Protocol):
    """An engine that has studied one field and is ready to search it."""

    def __call__(self, searched: Sequence[Exposure]) -> list[Candidate]:
        """Search images of the field and return the candidates, strongest first.

        The images are those the engine was prepared with, but their brightness or their times may
        have changed.
        """
        ...


class Engine(Protocol):
    """A way to search for moving objects."""

    @property
    def name(self) -> str:
        """A short name for tables and files."""
        ...

    def prepare(
        self, field: SquareField, searched: Sequence[Exposure], others: Sequence[Exposure]
    ) -> Search:
        """Study a field.

        Parameters
        ----------
        field
            The area to search.
        searched
            Images of the visit that will be searched.
        others
            Images of the same area from other visits, when a distant planet was somewhere else.
        """
        ...
