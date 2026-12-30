"""The warnings that NASA attaches to every pixel, and which of them make a pixel unusable."""

from enum import IntFlag

import numpy as np
from astropy.io.fits import Header
from numpy.typing import NDArray


class Flag(IntFlag):
    """NASA's flags, with the names from the header of the FLAGS layer."""

    TRANSIENT = 1 << 0
    OVERFLOW = 1 << 1
    SUR_ERROR = 1 << 2
    NONFUNC = 1 << 6
    DICHROIC = 1 << 7
    MISSING_DATA = 1 << 9
    HOT = 1 << 10
    COLD = 1 << 11
    FULLSAMPLE = 1 << 12
    PHANMISS = 1 << 14
    NONLINEAR = 1 << 15
    PERSIST = 1 << 17
    OUTLIER = 1 << 19
    CROSSTALK = 1 << 20
    SOURCE = 1 << 21
    GHOST = 1 << 22
    GHOST_FPA = 1 << 23
    GHOST_EXT = 1 << 24
    STREAK = 1 << 25
    BLOOM = 1 << 26
    SNOWBALL = 1 << 27
    HALO = 1 << 28
    SATELLITE_HALO = 1 << 29
    SPILLED = 1 << 30
    """Ours, not NASA's: spoiled by a star that is too bright, see `faintpath.overfull`."""


HARMLESS = Flag.FULLSAMPLE | Flag.OUTLIER | Flag.SOURCE
"""Flags that never reject a pixel. All others do, also those that NASA may add later.

OUTLIER means "brighter than its surroundings and not a known star". That is what a faint moving
object looks like: the flag is on almost all pixels of Eris, Haumea and Makemake, and without them
a quarter to a half of their light is gone. On empty sky it only marks the upper end of the noise.
SOURCE marks known stars, which cover the whole image in the Milky Way.
"""


def usable(
    image: NDArray[np.float32], flags: NDArray[np.int32], variance: NDArray[np.float32]
) -> NDArray[np.bool_]:
    """Tell for every pixel whether its brightness can be trusted."""
    good = (flags & ~int(HARMLESS)) == 0
    return good & np.isfinite(image) & np.isfinite(variance) & (variance > 0)


def unknown_meaning(header: Header) -> list[str]:
    """Compare the flags explained in the header of a file with ours, and list what differs."""
    named = {int(key[4:]): header[key] for key in header if key.startswith("MSKN")}
    if not named:
        return ["the flags are not explained"]
    ours = {flag.bit_length() - 1: flag.name for flag in Flag}
    return [
        f"bit {bit} means {name}, not {ours[bit]}"
        for bit, name in named.items()
        if ours.get(bit, name) != name
    ]
