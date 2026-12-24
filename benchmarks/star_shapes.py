"""How the correction of NASA's star shapes was made. Run it again when NASA publishes new shapes.

NASA's shapes are a little too wide. The images of isolated Gaia stars at four places in the sky
show by how much, for each distance from the star, and how the light depends on the place inside a
pixel. Then the brightness scale is set with standard stars, whose spectra are known from the Hubble
telescope (CALSPEC). Twelve brighter stars show the halo outside of the shapes. None of the places
is a test field.

    uv run python benchmarks/star_shapes.py learn DETECTOR ...
    uv run python benchmarks/star_shapes.py scale STAR ...
    uv run python benchmarks/star_shapes.py halo DETECTOR ...
    uv run python benchmarks/star_shapes.py finish
    uv run python benchmarks/star_shapes.py catalogues

The first three store their results in the folder `star-shapes`, in the place for downloaded files.
The fourth puts them together into `src/faintpath/star_shapes.npz` and `halo.npz`. The last one uses
no image. It compares the same standard stars with 2MASS, WISE and Gaia, and prints the scale of each band in
`src/faintpath/catalogues.py`.
"""

import sys
import warnings
from pathlib import Path

import numpy as np
from astropy.io import fits
from numpy.typing import NDArray
from scipy.ndimage import gaussian_filter

from faintpath import halo as halos
from faintpath.archive import DETECTORS, data_folder, download, find_images
from faintpath.catalogues import BANDS, known_brightness, sensitivity
from faintpath.field import Piece, load_field
from faintpath.light import TO_MICROJANSKY, measure
from faintpath.motion import Viewpoints
from faintpath.shapes import WINDOW, StarShapes, pixel_waves, star_shape_table
from faintpath.square import SquareField
from faintpath.stars import Stars, field_stars, isolated

PLACES = (105.0, 50.0), (255.0, 15.0), (325.0, 30.0), (80.0, -30.0)
LAST_DAY = 61394.0
"""2026-12-20, so that a repetition uses the same images."""
SIZE = 720.0
BRIGHTEST, FAINTEST = 10.5, 16.0
ROUNDS = 4
CELLS = 33
"""Values of a shape in each direction, five for each pixel."""

SPECTRA = "https://archive.stsci.edu/hlsps/reference-atlases/cdbs/current_calspec/"
STANDARDS = {
    "p330e_stiswfcnic_008": (247.89087, 30.14622),
    "p177d_stiswfcnic_001": (239.80658, 47.61164),
    "grw_70d5824_stiswfcnic_003": (204.71029, 70.28544),
    "gd153_stiswfcnic_004": (194.25971, 22.03128),
    "gd71_stiswfcnic_004": (88.11508, 15.88700),
    "wd2341_322_stiswfc_005": (355.96125, 32.54631),
    "feige110_stisnic_008": (349.99333, -5.16561),
    "1757132_stiswfc_007": (269.30517, 67.06136),
    "1802271_stiswfcnic_007": (270.61317, 60.72656),
    "1805292_stiswfcnic_001": (271.37196, 64.46444),
    "1808347_stiswfc_006": (272.14475, 69.45794),
}
EACH = 25
"""Images of a standard star in each detector."""
HALO_IMAGES = 24
"""Images of a bright star in each detector."""
BRIGHT = (
    (194.4054, -5.9431),
    (12.6138, 9.1608),
    (355.0255, -4.0487),
    (236.3593, 47.5522),
    (69.8800, -52.9634),
    (39.3144, -22.0964),
    (319.9219, -43.8600),
    (209.1189, 9.6730),
    (203.7557, 75.4894),
    (34.7097, -14.2512),
    (232.6580, 33.9677),
    (43.2237, 9.1595),
)
"""Stars of G 9.3 to 9.9 without a neighbour above G 15 within 110". Much brighter stars are
saturated in their middle, and nothing could tell how much light they have."""
OTHER_SCATTER = 0.02
"""Scatter of bright stars beyond their noise, about. It only decides how much each pair counts."""


def windows(piece: Piece, places: NDArray) -> tuple[NDArray, NDArray, NDArray]:
    """Return the light and the variance around each place, and how far each pixel is from it."""
    middle = np.rint(places).astype(int)
    rows, columns = middle[:, 0, None, None] + WINDOW[:, None], middle[:, 1, None, None] + WINDOW
    away = np.stack(
        np.broadcast_arrays(rows - places[:, 0, None, None], columns - places[:, 1, None, None])
    )
    return piece.clean[rows, columns], piece.exposure.variance[rows, columns], away


def learn(detector: int) -> None:
    """Compare stars with NASA's shapes, improve the shapes, and compare again."""
    seen = []
    for ra, dec in PLACES:
        field = SquareField(ra, dec, SIZE)
        stars = isolated(field_stars(field)[0], BRIGHTEST, FAINTEST)
        names = [e.name for e in find_images(field, detectors=[detector], last=LAST_DAY)]
        images = load_field(names, field)
        for piece in images.pieces:
            here = piece.exposure
            sky = stars.seen_from(Viewpoints.of([here]))
            chosen, places = here.inside(sky[0][:, 0], sky[1][:, 0])
            whole = np.all((places > 4) & (places < np.array(here.image.shape) - 5), axis=1)
            seen.append((piece, stars.number[chosen[whole]], places[whole]))
        print(f"D{detector} {ra} {dec}: {len(images.pieces)} images, {len(images.failed)} failed")
    table = star_shape_table(seen[0][0].exposure)
    correction = np.zeros((CELLS, CELLS))
    for _ in range(ROUNDS):
        shapes = StarShapes(table, correction)
        total, weight, count = np.zeros((CELLS, CELLS)), np.zeros((CELLS, CELLS)), 0
        for piece, _, places in seen:
            light = measure(piece, places, shapes)
            good = (light.brightness > 30 * light.noise) & (light.seen > 0.99)
            if not good.any():
                continue
            here, chosen = piece.exposure, places[good]
            middle = np.rint(chosen).astype(int)
            unit = here.pixel_areas()[middle[:, 0], middle[:, 1]] * TO_MICROJANSKY
            amount = (light.brightness[good] / unit)[:, None, None]
            shares = shapes.shares(chosen + np.array([here.row, here.column]))
            pixels, variance, away = windows(piece, chosen)
            rest = (pixels - light.sky[good][:, None, None]) / amount - shares
            importance = 1 / (variance / amount**2 + (0.02 * shares) ** 2 + 1e-7)
            cells = np.rint(16 + 5 * away).astype(int)
            use = np.isfinite(rest) & np.all((cells >= 0) & (cells < CELLS), axis=0)
            use &= np.abs(rest) * np.sqrt(importance) < 5
            np.add.at(total, tuple(cells[:, use]), (rest * importance)[use])
            np.add.at(weight, tuple(cells[:, use]), importance[use])
            count += int(good.sum())
        correction += total / np.maximum(weight, 1)
        # A constant cannot be told apart from the sky. A correction moves light, it adds none.
        correction -= correction.mean()
    # What is not larger than its own uncertainty is left out.
    noise = 1 / np.maximum(weight, 1)
    correction *= np.maximum(1 - noise / np.maximum(correction**2, 1e-30), 0)
    sensitivity, pairs = compare_repeated(seen, StarShapes(table, correction))
    np.savez(
        _store(f"learned-{detector}"),
        correction=correction,
        sensitivity=sensitivity,
        count=count,
        pairs=pairs,
    )
    print(f"D{detector}: {count} star images, middle {100 * correction[16, 16]:+.2f} points")
    print(f"D{detector}: sensitivity from {pairs} pairs in %:", np.round(100 * sensitivity, 2))


def compare_repeated(
    seen: list[tuple[Piece, NDArray, NDArray]], shapes: StarShapes
) -> tuple[NDArray, int]:
    """Learn how the light depends on the place inside the pixel, and from how many pairs.

    A pair is the same star in two images, at almost the same wavelength. So nothing has to be
    known about the star.
    """
    found = []
    for piece, numbers, places in seen:
        light = measure(piece, places, shapes)
        for k in np.flatnonzero((light.brightness > 30 * light.noise) & (light.seen > 0.97)):
            noise = light.noise[k] / light.brightness[k]
            waves = pixel_waves(places[[k]])[0]
            order = numbers[k], light.wavelength[k]
            found.append((order, light.band[k], np.log(light.brightness[k]), noise, waves))
    found.sort(key=lambda one: one[0])
    change, light_change, error, k = [], [], [], 0
    while k < len(found) - 1:
        (star, wave), band, one, noise, waves = found[k]
        (next_star, next_wave), _, other, next_noise, next_waves = found[k + 1]
        k += 1
        if star == next_star and next_wave - wave < 0.25 * band and abs(one - other) < 0.2:
            change.append(waves - next_waves)
            light_change.append(one - other)
            error.append(np.sqrt(noise**2 + next_noise**2 + 2 * OTHER_SCATTER**2))
            k += 1
    rows = np.array(change) / np.array(error)[:, None]
    unsure = np.linalg.inv(rows.T @ rows)
    sensitivity = unsure @ rows.T @ (np.array(light_change) / np.array(error))
    # What is not larger than its own uncertainty is left out.
    kept = np.maximum(1 - np.diag(unsure) / np.maximum(sensitivity**2, 1e-30), 0)
    return sensitivity * kept, len(change)


def standard(name: str) -> tuple[SquareField, Stars, NDArray, NDArray]:
    """Return the place of a standard star, its Gaia entry, and its spectrum in µm and µJy."""
    path = data_folder() / "star-shapes" / f"{name}.fits"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        download([f"{SPECTRA}{name}.fits"], path)
    with fits.open(path) as file:
        waves = np.array(file[1].data["WAVELENGTH"], float) / 1e4
        # From erg/s/cm²/Å to µJy.
        known = np.array(file[1].data["FLUX"], float) * waves**2 * 1e8 / 2.99792458e18 * 1e29
    ra, dec = STANDARDS[name]
    field = SquareField(ra, dec, 180)
    stars = field_stars(field)[0]
    east = (stars.ra - ra) * np.cos(np.radians(dec))
    near = np.flatnonzero(np.hypot(east, stars.dec - dec) * 3600 < 12)
    return field, stars[near[[np.argmin(stars.g[near])]]], waves, known


def scale(name: str) -> None:
    """Compare the measured light of a standard star with its known spectrum."""
    field, star, waves, known = standard(name)
    names = []
    for detector in DETECTORS:
        entries = find_images(field, detectors=[detector], last=LAST_DAY)
        chosen = np.unique(np.linspace(0, len(entries) - 1, EACH).astype(int))
        names += [entries[k].name for k in chosen]
    found = []
    for piece in load_field(names, field).pieces:
        here = piece.exposure
        sky = star.seen_from(Viewpoints.of([here]))
        places = here.inside(sky[0][:, 0], sky[1][:, 0])[1]
        table = star_shape_table(here)
        learned = np.load(_store(f"learned-{here.detector}"))
        shapes = StarShapes(table, learned["correction"], sensitivity=learned["sensitivity"])
        light = measure(piece, places, shapes)
        for k in range(len(light)):
            band = np.exp(-4 * np.log(2) * ((waves - light.wavelength[k]) / light.band[k]) ** 2)
            if waves[-1] < light.wavelength[k] + light.band[k] or not light.seen[k] > 0.95:
                continue
            band *= np.gradient(waves)
            expected = np.sum(band * known) / band.sum()
            values = light.brightness[k] / expected, light.noise[k] / expected
            found.append((here.detector, *values, light.wavelength[k], here.mjd))
    np.save(_store(name).with_suffix(".npy"), np.array(found))
    print(name, len(found), "measurements")


def amount_of_light(piece: Piece, place: NDArray, shapes: StarShapes) -> float:
    """Return the light of a bright star, also if some pixels in its middle are lost."""
    here = piece.exposure
    pixels, variance, _ = (values[0] for values in windows(piece, place[None]))
    changes = shapes.changes(place[None] + np.array([here.row, here.column]))[:, 0]
    good = np.isfinite(pixels)
    if good.sum() < 36:
        return np.nan
    pixels, variance, shares = pixels[good], variance[good], changes[0][good]
    light = np.sum(pixels * shares / variance) / np.sum(shares**2 / variance)
    # The light, a shift, a smear and the sky. The star shape is known to about 0.5 %.
    columns = np.stack([*light * changes[:, good], np.ones(good.sum())], axis=1)
    weights = 1 / (variance + (0.005 * light * shares) ** 2 + (3e-4 * light) ** 2)
    limits = np.diag([0, 0.1, 0.1, 0.03, 0.03, 0.03, 0])
    limits[limits > 0] **= -2
    matrix = columns.T @ (columns * weights[:, None]) + limits
    return light * np.linalg.solve(matrix, columns.T @ (weights * pixels))[0]


def halo(detector: int) -> None:
    """Measure the light outside of the window of the star shapes."""
    side = 2 * halos.REACH * halos.SAMPLING + 1
    seen = []
    for ra, dec in BRIGHT:
        field = SquareField(ra, dec, 260)
        stars = field_stars(field, 18.0)[0]
        star = stars[np.array([np.argmin(stars.g)])]
        entries = find_images(field, detectors=[detector], last=LAST_DAY)
        chosen = np.unique(np.linspace(0, len(entries) - 1, HALO_IMAGES).astype(int))
        for piece in load_field([entries[k].name for k in chosen], field).pieces:
            here = piece.exposure
            sky = star.seen_from(Viewpoints.of([here]))
            place = here.pixel(sky[0][:, 0], sky[1][:, 0])[0]
            if np.any(place < 4) or np.any(place > np.array(here.image.shape) - 5):
                continue
            light = amount_of_light(piece, place, StarShapes.of(here))
            rows, columns = np.indices(here.image.shape)
            away = np.stack([rows - place[0], columns - place[1]])
            cells = np.rint(halos.SAMPLING * (away + halos.REACH)).astype(int)
            far = np.maximum(*np.abs([rows - np.rint(place[0]), columns - np.rint(place[1])])) > 3
            use = far & np.all((cells >= 0) & (cells < side), axis=0) & np.isfinite(piece.clean)
            sky_level = np.median(piece.clean[use & (np.hypot(*away) > 13.5)])
            one = np.full((side, side), np.nan)
            one[tuple(cells[:, use])] = (piece.clean[use] - sky_level) / light
            seen.append(one)
        print(f"D{detector} {ra} {dec}: {len(seen)} images so far")
    images = np.array(seen)[np.isfinite(seen).any(axis=(1, 2))]
    known = np.isfinite(images).sum(axis=0)
    with warnings.catch_warnings(action="ignore"):  # the cells inside the window have no values
        middle = np.nanmedian(images, axis=0)
        scatter = 1.4826 * np.nanmedian(np.abs(images - middle), axis=0)
    error = 1.25 * scatter / np.sqrt(np.maximum(known, 1))
    np.savez(_store(f"halo-{detector}"), middle=middle, error=error, count=len(images))


def smooth_halo(middle: NDArray, error: NDArray) -> NDArray:
    """Average neighbouring cells, more of them farther out, and leave out what is only noise."""
    away = np.hypot(*np.indices(middle.shape) - halos.REACH * halos.SAMPLING) / halos.SAMPLING
    known = np.isfinite(middle)
    results = []
    for width in (0.7, 2.0):
        weight = gaussian_filter(known.astype(float), width)
        light = gaussian_filter(np.where(known, middle, 0), width) / np.maximum(weight, 1e-3)
        together = max(4 * np.pi * width**2, 1)
        noise = gaussian_filter(np.where(known, error, 0), width) / np.maximum(weight, 1e-3)
        kept = np.maximum(1 - noise**2 / together / np.maximum(light**2, 1e-30), 0)
        results.append(np.where(weight > 0.2, light * kept, 0))
    outer = np.clip((away - 5) / 3, 0, 1)
    end = np.clip((halos.REACH - 0.5 - away) / 3, 0, 1)
    return np.maximum((1 - outer) * results[0] + outer * results[1], 0) * end


def finish() -> None:
    """Put everything together. Each star counts once, however many images it has."""
    learned, scales = {}, []
    for detector in DETECTORS:
        learned[detector] = np.load(_store(f"learned-{detector}"))
        ratios = []
        for name in STANDARDS:
            found = np.load(_store(name).with_suffix(".npy"))
            here = found[found[:, 0] == detector]
            sure = 1.25 * np.median(here[:, 2]) / np.sqrt(max(len(here), 1)) if len(here) else 1
            if len(here) >= 10 and sure < 0.02:
                ratios.append(np.median(here[:, 1]))
                print(f"D{detector} {name:28s} {ratios[-1]:.3f}")
        scales.append(np.median(ratios))
        spread = np.std(ratios)
        print(
            f"D{detector}: scale {scales[-1]:.4f}, {len(ratios)} stars, they differ by {spread:.3f}"
        )
    package = Path(__file__).parents[1] / "src" / "faintpath"
    found = [np.load(_store(f"halo-{detector}")) for detector in DETECTORS]
    np.savez_compressed(
        package / "halo.npz",
        detector=np.array(DETECTORS),
        halo=np.array([smooth_halo(one["middle"], one["error"]) for one in found], np.float32),
        star_images=np.array([one["count"] for one in found]),
    )
    np.savez_compressed(
        package / "star_shapes.npz",
        detector=np.array(DETECTORS),
        correction=np.array([learned[d]["correction"] for d in DETECTORS], np.float32),
        sensitivity=np.array([learned[d]["sensitivity"] for d in DETECTORS], np.float32),
        scale=np.array(scales),
        star_images=np.array([learned[d]["count"] for d in DETECTORS]),
    )


def catalogues() -> None:
    """Compare the spectra of the standard stars with catalogues, in the bands of the catalogues."""
    ratios: dict[str, list[float]] = {band.name: [] for band in BANDS}
    for name in STANDARDS:
        _, star, waves, known = standard(name)
        listed = known_brightness(star.ra, star.dec)[0]
        for band in BANDS:
            places, response = sensitivity(band)
            if band.name in listed and waves[-1] > places[-1]:
                share = response / places
                light = np.sum(share * np.interp(places, waves, known)) / share.sum()
                ratios[band.name].append(light / listed[band.name][0] * band.scale)
    for band in BANDS:
        found = np.array(ratios[band.name])
        found = found[np.isfinite(found)]
        error = 1.25 * 1.4826 * np.median(np.abs(found - np.median(found))) / np.sqrt(len(found))
        print(f"{band.name:3s} {np.median(found):.3f} ± {error:.3f}, {len(found)} stars")


def _store(name: str) -> Path:
    path = data_folder() / "star-shapes" / f"{name}.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


if __name__ == "__main__":
    task, *what = sys.argv[1:]
    if task == "learn":
        for detector in what or DETECTORS:
            learn(int(detector))
    elif task == "halo":
        for detector in what or DETECTORS:
            halo(int(detector))
    elif task == "scale":
        for name in what or STANDARDS:
            scale(name)
    elif task == "catalogues":
        catalogues()
    else:
        finish()
