"""Say what disturbed the images of an object, and whether that changed its measured light."""

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from faintpath.apart import Measurements
from faintpath.disturbances import (
    CAUSES,
    DEFECT,
    TOO_BRIGHT,
    TOUCHED,
    Cause,
    disturbances,
    main_causes,
)
from faintpath.exposure import Exposure
from faintpath.field import Piece
from faintpath.overfull import MOST, SPILLS, in_time
from faintpath.spectrum import RANGES, Spectrum, shown

CLEAR = 4.0
"""Images with a cause differ clearly from the others if their light is this many σ away."""
VAGUE = 0.3
"""A comparison with a larger error than this share of the light says nothing."""
UNKNOWN = "no known reason"
HEAD = "Detector  Wavelengths      Images  Average light in µJy"
"""Of the table with a line for each detector."""


@dataclass(frozen=True)
class Disturbed:
    """The images that one cause has touched."""

    cause: str
    images: int
    left_out: int
    """How many of them are not used because of it."""
    difference: float = np.nan
    """How much more light the used ones show, compared with images without it, as a share."""
    error: float = np.nan

    @property
    def clear(self) -> bool:
        """Whether the light in these images is different."""
        return abs(self.difference) > CLEAR * self.error

    def line(self) -> str:
        """Return a line of the table."""
        value = (
            f"{self.difference:+.1%} ± {max(self.error, 0.001):.1%}" if self.error < VAGUE else "–"
        )
        return f"  {self.cause:<40}  {self.images:6d}  {self.left_out:8d}  {value}"


def disturbed(measured: Measurements, spectrum: Spectrum | None = None) -> list[Disturbed]:
    """Return what disturbed the images, the most frequent cause first.

    Parameters
    ----------
    measured
        All measurements of an object, also those that cannot be used.
    spectrum
        What was made of them.
    """
    good = shown(measured)
    left_out = ~good
    if spectrum is not None:
        left_out[np.flatnonzero(good)[~spectrum.used]] = True
    reasons = np.array([cause.name if cause else UNKNOWN for cause in main_causes(measured.causes)])
    found = []
    for k, cause in enumerate(CAUSES):
        touched = measured.causes[:, k] > TOUCHED
        if not touched.any():
            continue
        lost = int(np.sum(left_out & (reasons == cause.name)))
        # An object that changes fills its pixels when it is bright. This says nothing about errors.
        difference = (
            (np.nan, np.nan)
            if spectrum is None or cause is TOO_BRIGHT
            else spectrum.compared(touched[good])
        )
        found.append(Disturbed(cause.name, int(touched.sum()), lost, *difference))
    found.sort(key=lambda one: -one.images)
    lost = int(np.sum(left_out & (reasons == UNKNOWN)))
    if lost:
        found.append(Disturbed(UNKNOWN, lost, lost))
    return found


def explained(found: list[Disturbed], images: int) -> list[str]:
    """Return the table of everything that disturbed the images, and what it means.

    Parameters
    ----------
    found
        From `disturbed`.
    images
        How many images there are.
    """
    if not found:
        return [f"Nothing disturbed the {images} images at this place."]
    lost = sum(one.left_out for one in found)
    lines = [
        f"What disturbed the images ({lost} of {images} are left out)",
        f"  {'':<40}  Images  Left out  Light, compared with the other images",
        *(one.line() for one in found),
    ]
    clear = [one for one in found if one.clear]
    if clear:
        lines += [
            f"The light is clearly different in the images with this cause: {one.cause}."
            for one in clear
        ]
    elif any(one.error < VAGUE for one in found):
        lines.append("Nothing of this changes the light clearly.")
    return lines


def too_bright(measured: Measurements, detector: int) -> str | None:
    """Return the line of a detector for which the object is too bright, or None if it is not."""
    least = measured.at_least(detector)
    if not least:
        return None
    first, last = RANGES[detector - 1]
    images = int(np.sum(measured.detector == detector))
    return (
        f"D{detector}        {first:.2f} to {last:.2f} µm  {images:6d}  "
        f"too bright, at least {_rounded(least):,.0f}"
    )


def refusal(name: str, measured: Measurements) -> str:
    """Return why an object cannot be measured at all, and what is known in spite of that."""
    good, found = int(shown(measured).sum()), disturbed(measured)
    well = f"only {good} of {len(measured)} images show" if good else "no image shows"
    lines = [f"{name} cannot be measured: {well} it well."]
    rows = [row for d in range(1, len(RANGES) + 1) if (row := too_bright(measured, d))]
    if rows:
        lines += ["", HEAD, *rows, "", why_too_bright(name)]
    return "\n".join([*lines, "", *explained(found, len(measured))])


def listed(detectors: Sequence[int]) -> str:
    """Return detectors in words, like "detectors 1, 2 and 4"."""
    *first, last = map(str, detectors)
    return f"detectors {', '.join(first)} and {last}" if first else f"detector {last}"


def why_too_bright(name: str, detectors: Sequence[int] = ()) -> str:
    """Return a sentence about objects of which no pixel is right."""
    where = f"in {listed(detectors)}, " if detectors else ""
    return (
        f"{where}{name} fills its middle pixels more than {MOST / SPILLS:.0f} times during one exposure. They spill "
        f"into all others around, so nothing there is right. It is only known how bright it is at least."
    )


def why_middle(measured: Measurements) -> str | None:
    """Return a sentence about bright objects of which only the middle is right, if this is one."""
    count = int(np.sum(measured.spilled & shown(measured)))
    if not count:
        return None
    return (
        f"it is so bright that its middle pixels get full and spill into others. In "
        f"{count} images, only the pixels that stopped in time are used, and each of these values "
        f"has an error of {_percent(measured)}."
    )


def _percent(measured: Measurements) -> str:
    """Return the usual errors of images in which the object spills."""
    errors = 100 * np.unique(measured.scatter[measured.spilled])
    least, most = f"{errors.min():.0f}", f"{errors.max():.0f}"
    return f"{most} %" if least == most else f"{least} to {most} %"


def _rounded(light: float) -> float:
    """Return a value with two digits, because it is only a lower limit."""
    size = 10 ** (np.floor(np.log10(light)) - 1)
    return float(np.floor(light / size) * size)


def codes(shares: NDArray[np.float64]) -> list[str]:
    """Return the causes that touch each image as short codes, for a file."""
    return [
        " ".join(cause.code for cause, share in zip(CAUSES, row, strict=True) if share > TOUCHED)
        for row in shares
    ]


def why_hidden(
    exposures: Sequence[Exposure], ra: NDArray[np.float64], dec: NDArray[np.float64]
) -> Cause:
    """Return what hides an object in most of the images that do not show its middle.

    Parameters
    ----------
    exposures
        Images of one field.
    ra, dec
        Where the object is in each of them, in degrees.
    """
    # The glow of the sky is far below the light that stops a pixel.
    dark = [Piece(e, np.zeros_like(e.image), 0.0) for e in exposures]
    _, filling = in_time(dark, ra, dec)
    causes = main_causes(disturbances(exposures, ra, dec, filling.times))
    count = Counter(cause for cause in causes if cause is not None)
    return count.most_common(1)[0][0] if count else DEFECT
