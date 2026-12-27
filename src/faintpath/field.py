"""Load a field from many images at the same time, with the glow of the sky removed."""

from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from dataclasses import field as made_by

import numpy as np
from numpy.typing import NDArray

from faintpath.archive import ArchiveError
from faintpath.exposure import Exposure
from faintpath.focal_plane import BENT, bend
from faintpath.glow import MARGIN, sky_glow, unevenness
from faintpath.reader import field_area, read_piece
from faintpath.square import SquareField

READERS = 32
"""Images read at the same time. More do not help: the internet line is full."""


@dataclass(frozen=True)
class Piece:
    """The part of one image that shows a field."""

    exposure: Exposure
    glow: NDArray[np.float32]
    """Glow of the sky in every pixel, in MJy/sr."""
    unevenness: float
    """What is left of the glow, in units of the noise of one pixel. Not known in crowded sky."""

    @property
    def clean(self) -> NDArray[np.float32]:
        """The brightness without the glow. Pixels that cannot be trusted have no value."""
        exposure = self.exposure
        return np.where(exposure.usable(), exposure.image - self.glow, np.float32(np.nan))


@dataclass(frozen=True)
class FieldImages:
    """A square field in many images."""

    field: SquareField
    pieces: list[Piece] = made_by(default_factory=list)
    failed: dict[str, str] = made_by(default_factory=dict)
    """Images that could not be read, with the reason."""
    unusable: dict[str, str] = made_by(default_factory=dict)
    """Images that show too little of the field, have too few good pixels, or bad positions."""


def load_field(
    names: Sequence[str],
    field: SquareField,
    report: Callable[[int], None] = lambda _: None,
) -> FieldImages:
    """Read the pieces of many images, also of those that show only a part of the field.

    An image that cannot be read does not stop the others. The caller has to look at `failed`.
    """
    result = FieldImages(field)

    def load(name: str) -> Piece | ArchiveError | ValueError:
        try:
            wide = read_piece(name, field, extra_columns=MARGIN, partly=True)
            if wide is None:
                return ValueError(f"{name} does not show the field")
            if not wide.positions_are_good or bend(wide) > BENT:
                return ValueError(f"NASA could not measure the positions in {name} well")
            area = field_area(wide, field)
            glow, exposure = sky_glow(wide)[area], wide.part(*area)
            return Piece(exposure, glow, unevenness(exposure, glow))
        except (ArchiveError, ValueError) as problem:
            return problem

    pool = ThreadPoolExecutor(READERS)
    try:
        for done, (name, found) in enumerate(zip(names, pool.map(load, names), strict=True), 1):
            match found:
                case Piece():
                    result.pieces.append(found)
                case ArchiveError():
                    result.failed[name] = str(found)
                case _:
                    result.unusable[name] = str(found)
            report(done)
    finally:
        pool.shutdown(cancel_futures=True)
    return result
