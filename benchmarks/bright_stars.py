"""Compare the light of stars that are too bright for the camera with their known light.

The camera stops a pixel when it is half full, and the middle pixels of these stars get much more
light than that. Their true light is known from models that the Hubble telescope has confirmed
(CALSPEC). Eleven of these twelve stars were not used to find out which pixels are right. All of them
were used for the size of the correction for bright stars (`faintpath.wings.BRIGHT`).

    uv run python benchmarks/bright_stars.py [STAR ...]

Every star is measured with `faintpath spectrum`, which takes two or three minutes for each. The
results are stored in the folder `spectra`, in the place for downloaded files, and are not measured
again.
"""

import sys

import numpy as np
from spectra import known, measured

from faintpath.archive import DETECTORS

STARS = {
    "bd60d1753_mod_007": ["BD+60 1753"],
    "hd180609_mod_006": ["HD 180609"],
    "hd116405_mod_006": ["HD 116405"],
    "hd37725_mod_007": ["HD 37725"],
    "hd2811_mod_006": ["HD 2811"],
    "hd165459_mod_005": ["HD 165459"],
    "hd163466_mod_005": ["HD 163466"],
    "hd37962_mod_009": ["HD 37962"],
    "hd106252_mod_007": ["HD 106252"],
    "hd158485_mod_005": ["HD 158485"],
    "hd205905_mod_008": ["HD 205905"],
    "hd159222_mod_007": ["HD 159222"],
}


def compare(names: list[str]) -> None:
    """Print the measured light as a share of the known one, for each star and detector."""
    print("Known light in Jy / measured share", *(f"           D{d}" for d in DETECTORS))
    shares: dict[int, list[float]] = {detector: [] for detector in DETECTORS}
    for name in names:
        channels = measured(name, STARS[name])
        lost = measured(name, STARS[name], "LEFT_OUT")
        true = known(name, channels)
        row = []
        for detector in DETECTORS:
            own = channels["DETECTOR"] == detector
            light, seen = np.median(true[own]) / 1e6, own & np.isfinite(channels["LIGHT"])
            if seen.sum() > np.sum(own) / 2:
                shares[detector].append(float(np.median(channels["LIGHT"][seen] / true[seen])))
                row.append(f"{light:6.2f} {shares[detector][-1]:6.3f}")
            else:
                least = lost["AT_LEAST"][(lost["DETECTOR"] == detector) & (lost["AT_LEAST"] > 0)]
                row.append(f"{light:6.2f} > {np.median(least) / 1e6 / light:4.2f}")
        print(f"{name:34s}", *row)
    middle = [np.median(found) if found else np.nan for found in shares.values()]
    print(f"{'middle':34s}", *(f"{share:13.3f}" for share in middle))


if __name__ == "__main__":
    compare(sys.argv[1:] or list(STARS))
