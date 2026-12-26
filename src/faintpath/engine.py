"""What every search engine must offer, so that engines can be exchanged and compared."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from faintpath.exposure import Exposure
from faintpath.square import SquareField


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
    distances: tuple[float, float] | None = None
    """The true distance is between these two in 68 % of all cases, if the engine knows it. This holds
    for bodies that reflect all colours equally."""
    motion: tuple[float, float] | None = None
    """Its own motion to the east and to the north in arcseconds per day, if the engine knows it.
    The swing that comes from the motion of the Earth is not included."""
    light: float | None = None
    """Its average light in all images in µJy, if the engine knows it."""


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
