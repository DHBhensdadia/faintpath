"""Compare measured spectra with spectra of the Hubble telescope.

The spectra of these eleven stars are known from the Hubble telescope (CALSPEC). None of them was
used to set the brightness scale of the software (see `star_shapes.py`), and two of them are cold
dwarfs with deep bands of water and methane.

    uv run python benchmarks/spectra.py [STAR ...]

Every star is measured with `faintpath spectrum`, which takes two or three minutes for each. The
spectra are stored in the folder `spectra`, in the place for downloaded files, and are not measured
again.
"""

import sys
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

import numpy as np
from astropy.io import fits
from numpy.typing import NDArray

from faintpath.archive import DETECTORS, data_folder, download
from faintpath.cli import main
from faintpath.spectrum import SHARPNESS

SPECTRA = "https://archive.stsci.edu/hlsps/reference-atlases/cdbs/current_calspec/"
STARS = {
    "1732526_stisnic_009": ["263.21933", "71.07864"],
    "1743045_stiswfcnic_001": ["265.76869", "66.91713"],
    "1812095_stisnic_008": ["273.03988", "63.49508"],
    "2m003618_stiswfcnic_006": ["2MASS J00361617+1821104"],
    "2m055914_stiswfcnic_005": ["2MASS J05591914-1404488"],
    "agk_81d266_stisnic_007": ["140.32992", "81.72433"],
    "c26202_stiswfcnic_008": ["53.13654", "-27.86336"],
    "g191b2b_stiswfcnic_004": ["76.37754", "52.83108"],
    "lds749b_stiswfcnic_001": ["323.06767", "0.25400"],
    "vb8_stiswfcnic_004": ["VB 8"],
    "wd1057_719_stiswfcnic_001": ["165.14250", "71.63414"],
}


def measured(name: str, target: list[str], layer: str = "SPECTRUM") -> NDArray:
    """Return a table from the measurement of a star, usually the one with its channels."""
    path = _store(f"{name}-measured")
    if not path.exists():
        with redirect_stdout(StringIO()):
            main(["spectrum", *target, "--save", str(path)])
    with fits.open(path) as file:
        return np.array(file[layer].data)


def known(name: str, channels: NDArray) -> NDArray:
    """Return the light that Hubble saw in µJy, as SPHEREx sees it in each channel."""
    path = _store(name)
    if not path.exists():
        download([f"{SPECTRA}{name}.fits"], path)
    with fits.open(path) as file:
        waves = np.array(file[1].data["WAVELENGTH"], float) / 1e4
        # From erg/s/cm²/Å to µJy.
        light = np.array(file[1].data["FLUX"], float) * waves**2 * 1e8 / 2.99792458e18 * 1e29
    width = 1 / SHARPNESS[channels["DETECTOR"] - 1]
    offsets = np.linspace(-0.9, 0.9, 61)
    window = 1 / (1 + np.exp((np.abs(offsets) - 0.5) / 0.05))
    places = channels["WAVELENGTH"][:, None] * (1 + offsets * width[:, None])
    sums = np.sum(np.interp(places, waves, light) * window / places, axis=1)
    return np.where(places[:, -1] < waves[-1], sums / np.sum(window / places, axis=1), np.nan)


def compare(names: list[str]) -> None:
    """Print the measured light as a share of the known one, for each star and detector."""
    print("Measured light / light seen by Hubble", *(f"     D{d}" for d in DETECTORS), sep="  ")
    table = []
    for name in names:
        channels = measured(name, STARS[name])
        true = known(name, channels)
        row = []
        for detector in DETECTORS:
            # Sums, because a cold dwarf has channels without light.
            k = (channels["DETECTOR"] == detector) & np.isfinite(channels["LIGHT"] + true)
            row.append(channels["LIGHT"][k].sum() / true[k].sum() if k.any() else np.nan)
        table.append(row)
        print(f"{name:37s}", *(f"{share:7.3f}" for share in row), sep="  ")
    middle = [np.median(column[np.isfinite(column)]) for column in np.array(table).T]
    print(f"{'middle':37s}", *(f"{share:7.3f}" for share in middle), sep="  ")


def _store(name: str) -> Path:
    path = data_folder() / "spectra" / f"{name}.fits"
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


if __name__ == "__main__":
    compare(sys.argv[1:] or list(STARS))
