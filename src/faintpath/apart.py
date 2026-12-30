"""Measure the light of one object in every image, apart from everything around it.

A pixel of SPHEREx is 6.15 arcseconds wide. In a single image, the light of two stars that are one
pixel apart can hardly be told from each other, and nobody knows which faint stars and galaxies are
hidden beside the object. All images together know more: a neighbour is always at the same place of
the sky, but on another part of the pixels each time, and its spectrum is smooth. So one calculation
explains the pixels around the object in all images of a detector.

- The object has its own light in every image. Nothing is assumed about it.
- Every known neighbour has one smooth spectrum, and may differ from it a little in each image.
- Unknown faint light may be everywhere. How strong it is, is measured in the same pixels.
- The sky has its own level in every image.

What the pixels cannot decide becomes a part of the uncertainty. A hidden star would make the object
brighter in all images, so they share this part.

An object that moves is at a place only in some of the images. All others show what is behind it.
"""

from collections.abc import Sequence
from dataclasses import dataclass, fields, replace
from typing import Self

import numpy as np
from numpy.typing import NDArray

from faintpath.calibration import exact_wavelengths
from faintpath.disturbances import CAUSES
from faintpath.field import Piece
from faintpath.halo import REACH as HALO_REACH
from faintpath.halo import Halo
from faintpath.light import GROWTH, NOISE_FACTOR, SCATTER, TO_MICROJANSKY, without_stars
from faintpath.motion import Viewpoints
from faintpath.overfull import SPILLED_SCATTER, SPILLS
from faintpath.shapes import REACH, WINDOW, StarShapes
from faintpath.spectra import Curves
from faintpath.stack import PIXEL
from faintpath.stars import Stars

AROUND = 6
"""Pixels that are used on each side of the object."""
SIDE = 2 * AROUND + 1
OUTSIDE = 2
"""Known stars up to this many pixels outside of them count ..."""
FAR, BRIGHT = 6, 16.0
"""... and up to this many, if they are brighter than this G magnitude."""
CLOSE = 1.0
"""Unknown light is looked for in finer steps up to this many pixels from the object ..."""
FAINT = 100.0
"""... if it has less than this many σ in a typical image. The shape of a star is only known within
a few percent. In finer steps, this error of a bright star would be taken for a hidden one."""
MOST = 100
"""Stars that get a spectrum of their own: the brightest ones, and those close to the object ..."""
FARTHER = 0.5
"""... where a pixel of distance counts as much as this many magnitudes."""
GROUPS = 8
"""In a crowded place, all other stars are put into this many groups of the same colour. The stars of
a group have the same spectrum, and Gaia says how much light each of them has."""
STAR_NUMBERS, UNKNOWN_NUMBERS = 9, 4
"""Numbers that describe the spectrum of a neighbour, and that of unknown light, in a detector."""
CHANGE = 0.02
"""Typical difference of a neighbour from its spectrum in a single image, as a share."""
SHIFT = 0.02
"""Typical error of the place of an image, in pixels."""
UNLIMITED = 1e-12
"""Nothing is known before. Not 0, because an image may have no good pixel at all."""
QUIETEST = 0.2
"""Smallest variance of a pixel, compared with the usual one in the whole image of the field."""
ROUNDING = 1e-11
"""Share that is added on the diagonal of equations, far above the last digit of a number."""
FIRST_GUESS = 0.3
"""Typical unknown light at a place, in units of the noise of a pixel, before it is measured."""
ALIKE = 2.0
"""How strongly the places of unknown light are drawn to their usual value. A small number allows a
few places to be much brighter than all others."""
ROUNDS = 5
"""How often the calculation is repeated with better weights."""
CERTAIN, CERTAIN_INSIDE = 5.0, 8.0
"""A pixel that differs by this many σ is left out. In the middle of the object it takes more."""
INSIDE = 0.02
"""Pixels with this share of the light of the brightest pixel are the middle of the object."""
SHAPE_ERROR = 0.05
"""A pixel may differ by this share of its star light, because no star shape is perfect. Measured
with a standard star of the Hubble telescope: with less, good pixels are lost."""
LEFT_OVER = 0.02
"""Share of the light of a neighbour that stays after it was taken away, for the same reason. It is
much the same in all images. Measured with 528 artificial brown dwarfs in real images."""
SAME_PLACE = 6.0
"""Positions of a moving object up to this many arcseconds apart are measured together."""


@dataclass(frozen=True)
class Measurements:
    """The light of one object, with a value for each image."""

    image: NDArray[np.str_]
    """Name of the image."""
    detector: NDArray[np.intp]
    mjd: NDArray[np.float64]
    wavelength: NDArray[np.float64]
    """In µm, at the place of the object."""
    band: NDArray[np.float64]
    """Range of wavelengths that the pixel is sensitive to, in µm."""
    light: NDArray[np.float64]
    """In µJy."""
    noise: NDArray[np.float64]
    """Uncertainty that belongs to this image alone, in µJy."""
    shared: NDArray[np.float64]
    """Covariance of the images from what they share, in µJy²: unknown light, and what neighbours
    leave behind."""
    beside: NDArray[np.float64]
    """Light of known neighbours that lies on top of the object, in µJy. It was taken away."""
    seen: NDArray[np.float64]
    """Share of the light of the object that falls on usable pixels."""
    full: NDArray[np.float64]
    """How often the brightest pixel would be half full, see `faintpath.overfull`. 0 if the camera
    did not stop there."""
    least: NDArray[np.float64]
    """Light in µJy that the object has at least, if it is too bright for this image. Otherwise 0."""
    causes: NDArray[np.float64]
    """Share of its light that each cause touches. A column for each one of
    `faintpath.disturbances.CAUSES`."""

    def __len__(self) -> int:
        """Return the number of images."""
        return len(self.light)

    def __getitem__(self, chosen: NDArray[np.bool_] | NDArray[np.intp]) -> Self:
        """Return some of the images."""
        columns = {part.name: getattr(self, part.name)[chosen] for part in fields(self)}
        columns["shared"] = self.shared[chosen][:, chosen]
        return type(self)(**columns)

    @classmethod
    def joined(cls, parts: Sequence[Self]) -> Self:
        """Put measurements together that share nothing."""
        ends = np.cumsum([0, *map(len, parts)])
        shared = np.zeros((ends[-1], ends[-1]))
        for part, first, end in zip(parts, ends, ends[1:], strict=False):
            shared[first:end, first:end] = part.shared
        columns = [part.name for part in fields(cls) if part.name != "shared"]
        joined = {name: np.concatenate([getattr(p, name) for p in parts]) for name in columns}
        return cls(**joined, shared=shared)

    def times(self, factor: NDArray[np.float64]) -> Self:
        """Return the same with a factor for each image."""
        return replace(
            self,
            light=self.light * factor,
            noise=self.noise * factor,
            shared=self.shared * np.outer(factor, factor),
            beside=self.beside * factor,
            least=self.least * factor,
        )

    @property
    def scatter(self) -> NDArray[np.float64]:
        """Usual scatter of steady bright stars, as a share of their light."""
        tables = zip(self.detector.tolist(), self.spilled.tolist(), strict=True)
        return np.array([(SPILLED_SCATTER if spilled else SCATTER)[d] for d, spilled in tables])

    @property
    def spilled(self) -> NDArray[np.bool_]:
        """Whether the object is so bright that only the pixels in its middle are right."""
        return self.full >= SPILLS

    def at_least(self, detector: int) -> float:
        """Return the light in µJy that the object has at least, or 0 if this is not known.

        It is known if the object is too bright for most images of a detector.
        """
        least = self.least[self.detector == detector]
        return float(np.median(least[least > 0])) if 2 * np.sum(least > 0) > len(least) else 0.0

    @property
    def error(self) -> NDArray[np.float64]:
        """Uncertainty of each value from everything that is known, in µJy."""
        usual = self.scatter * np.maximum(self.light, 0)
        return np.sqrt(self.noise**2 + np.diag(self.shared) + usual**2)


def measure_apart(
    pieces: Sequence[Piece],
    ra: NDArray[np.float64],
    dec: NDArray[np.float64],
    stars: Stars,
) -> list[Measurements]:
    """Return the light of an object, for each detector and each place where it was.

    Parameters
    ----------
    pieces
        Parts of images. Those that do not show the object help to know what is behind it.
    ra, dec
        Where the object is in each of them, in degrees.
    stars
        The known stars around, without the object itself.
    """
    found = []
    detectors = np.array([piece.exposure.detector for piece in pieces])
    for detector in np.unique(detectors):
        own = np.flatnonzero(detectors == detector)
        images = [pieces[k] for k in own.tolist()]
        east, north = ra[own], dec[own]
        shown = np.array(
            [_shows(p, e, n) for p, e, n in zip(images, east.tolist(), north.tolist(), strict=True)]
        )
        for group in _places(east, north, shown):
            surroundings = Surroundings(
                images, float(east[group].mean()), float(north[group].mean())
            )
            found.append(surroundings.explain(east, north, stars, group))
    return found


def _shows(piece: Piece, ra: float, dec: float) -> bool:
    """Return whether the pixel of this place is in a piece."""
    found, _ = piece.exposure.inside(np.array([ra]), np.array([dec]))
    return len(found) > 0


def _places(
    ra: NDArray[np.float64], dec: NDArray[np.float64], shown: NDArray[np.bool_]
) -> list[NDArray[np.intp]]:
    """Return the numbers of images in which the object is at the same place, for each place."""
    left, groups = shown.copy(), []
    while left.any():
        first = int(np.argmax(left))
        east = (ra - ra[first]) * np.cos(np.radians(dec[first]))
        near = left & (np.hypot(east, dec - dec[first]) * 3600 < SAME_PLACE)
        groups.append(np.flatnonzero(near))
        left &= ~near
    return groups


class Surroundings:
    """The pixels around one place of the sky in all images of a detector.

    Arrays have a row for each image and a column for each pixel.
    """

    def __init__(self, pieces: Sequence[Piece], ra: float, dec: float) -> None:
        """Collect the pixels. Images whose pieces do not reach this place are left out."""
        middles = [piece.exposure.pixel(np.array([ra]), np.array([dec]))[0] for piece in pieces]
        firsts = [np.rint(np.nan_to_num(middle, nan=-1e6)) - AROUND for middle in middles]
        used = [
            k
            for k, first in enumerate(firsts)
            if np.all((first + SIDE > 0) & (first < pieces[k].exposure.image.shape))
        ]
        self.ra, self.dec = ra, dec
        self.images = np.array(used, np.intp)
        """Numbers of the pieces."""
        self.exposures = [pieces[k].exposure for k in used]
        self.detector = pieces[0].exposure.detector
        self.first = np.array([firsts[k] for k in used]).astype(int)
        """Row and column of the first pixel in the piece."""
        self.corner = self.first + np.array([(e.row, e.column) for e in self.exposures])
        """The same on the detector."""
        size = len(used), SIDE, SIDE
        light, variance = np.full((2, *size), np.nan)
        waves = np.empty((*size, 2))
        least = np.ones(len(used))
        self.unit = np.empty(len(used))
        """Light in µJy of a pixel with 1 MJy/sr."""
        for k, (number, first) in enumerate(zip(used, self.first, strict=True)):
            piece, exposure = pieces[number], self.exposures[k]
            rows, columns = (start + np.arange(SIDE) for start in first)
            height, width = exposure.image.shape
            nearest = np.ix_(np.clip(rows, 0, height - 1), np.clip(columns, 0, width - 1))
            inside = np.ix_((rows >= 0) & (rows < height), (columns >= 0) & (columns < width))
            waves[k] = exact_wavelengths(exposure)[nearest]
            light[k][inside] = piece.clean[nearest][inside]
            variance[k][inside] = exposure.variance[nearest][inside]
            self.unit[k] = exposure.pixel_areas()[nearest][AROUND, AROUND] * TO_MICROJANSKY
            whole = exposure.variance[exposure.usable()]
            if whole.size:
                least[k] = QUIETEST * float(np.median(whole))
        good = np.isfinite(light) & np.isfinite(variance)
        light[~good] = 0
        quiet = without_stars(variance - GROWTH[self.detector] * light, good)
        # In the light of an extremely bright star, no pixel tells how large it is without light.
        quiet = np.maximum(quiet, least[:, None, None])
        self.good, self.light = good.reshape(len(used), -1), light.reshape(len(used), -1)
        self.quiet = quiet.reshape(len(used), -1) * NOISE_FACTOR[self.detector] ** 2
        """Variance of the pixels without any star."""
        self.wavelength = waves[..., 0]
        self.band = waves[:, AROUND, AROUND, 1]
        self.curves = [
            Curves(float(self.wavelength.min()), float(self.wavelength.max()), numbers)
            for numbers in (STAR_NUMBERS, UNKNOWN_NUMBERS)
        ]

    def places(self, ra: NDArray[np.float64], dec: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return the row and column of points in the window of each image.

        `ra` and `dec` have a row for each point and a column for each image.
        """
        found = [
            exposure.pixel(ra[:, k], dec[:, k]) - self.first[k]
            for k, exposure in enumerate(self.exposures)
        ]
        return np.stack(found, axis=1) if found else np.empty((len(ra), 0, 2))

    def shares(
        self, places: NDArray[np.float64], *, halo: bool, shifts: bool = False
    ) -> NDArray[np.float64]:
        """Return which share of the light of each point falls on each pixel of each image.

        With `shifts` there are three such arrays: the shares, and how they change if the point
        moves by one pixel down, and by one to the right.
        """
        points, images = places.shape[:2]
        shares = np.zeros((3 if shifts else 1, points, images, SIDE, SIDE))
        places = np.nan_to_num(places, nan=-1e6)
        middle = np.rint(places).astype(int)
        point, image = np.nonzero(np.all((middle >= -REACH) & (middle < SIDE + REACH), axis=2))
        shapes, exact = StarShapes.of(self.exposures[0]), places[point, image] + self.corner[image]
        near = shapes.changes(exact)[:3] if shifts else shapes.shares(exact)[None]
        rows, columns = (middle[point, image, axis, None] + WINDOW for axis in (0, 1))
        inside = ((rows >= 0) & (rows < SIDE))[:, :, None] & ((columns >= 0) & (columns < SIDE))[
            :, None, :
        ]
        which, down, right = np.nonzero(inside)
        rows, columns = rows[which, down], columns[which, right]
        shares[:, point[which], image[which], rows, columns] = near[:, inside]
        if halo:
            table = Halo.of(self.detector)
            reached = np.all((middle > -HALO_REACH) & (middle < SIDE + HALO_REACH), axis=2)
            for point, image in np.argwhere(reached).tolist():
                down, right, light = table.light(places[point, image], (SIDE, SIDE))
                shares[0, point, image, down, right] += light
        shares = shares.reshape(len(shares), points, images, SIDE**2)
        return shares if shifts else shares[0]

    def bumps(self, places: NDArray[np.float64], curves: Curves) -> NDArray[np.float64]:
        """Return how much the numbers of a spectrum count for each point in each image."""
        row, column = np.moveaxis(np.clip(np.nan_to_num(np.rint(places)), 0, SIDE - 1), -1, 0)
        waves = self.wavelength[np.arange(len(self.images)), row.astype(int), column.astype(int)]
        return curves.bumps(waves).astype(float)

    def neighbours(self, stars: Stars) -> tuple[Stars, NDArray[np.float64]]:
        """Return the known stars whose light reaches these pixels, and their places.

        Those that disturb the most come first.
        """
        if not len(stars):
            return stars, np.empty((0, len(self.images), 2))
        places = self.places(*stars.seen_from(Viewpoints.of(self.exposures)))
        middle = np.abs(np.nan_to_num(places, nan=1e6) - AROUND).max(axis=2).min(axis=1)
        away = middle - AROUND
        near = np.flatnonzero((away < OUTSIDE) | ((away < FAR) & (stars.g < BRIGHT)))
        near = near[np.argsort(stars.g[near] + FARTHER * middle[near], kind="stable")]
        return stars[near], places[near]

    def known(self, stars: Stars) -> "_Points":
        """Return the points of all known stars whose light reaches these pixels."""
        near, places = self.neighbours(stars)
        own = _Points.of(self, places[:MOST], self.curves[0], halo=True)
        if len(near) <= MOST:
            return own
        others = _Points.of(self, places[MOST:], self.curves[0], halo=False)
        red = np.where(np.isfinite(near.rp), near.rp, near.g)[MOST:]
        order = np.argsort(near.g[MOST:] - red, kind="stable")
        return own.joined(others.grouped(np.array_split(order, GROUPS), 10 ** (-0.4 * red)))

    def raster(self, *, fine: bool) -> NDArray[np.float64]:
        """Return the places where unknown light is assumed.

        They are a pixel apart on the sky. If they are fine, it is half a pixel close to the object,
        where it matters most where exactly a hidden star is.
        """
        wide = np.arange(-AROUND - 1, AROUND + 2.0)
        close = np.arange(-CLOSE, CLOSE + 0.5, 0.5 if fine else 1)
        north, east = np.concatenate(
            [np.stack(np.meshgrid(k, k, indexing="ij")).reshape(2, -1) for k in (wide, close)], 1
        )
        far = np.maximum(np.abs(north), np.abs(east)) > CLOSE
        far[len(wide) ** 2 :] = True  # the close ones replace those of the wide raster
        north, east = (part[far] * PIXEL / 3600 for part in (north, east))
        every = np.ones(len(self.images))
        return self.places(
            np.outer(self.ra + east / np.cos(np.radians(self.dec)), every),
            np.outer(self.dec + north, every),
        )

    def _sigma(self, own: NDArray[np.float64]) -> float:
        """Return how many σ the light at the place of the object has in a typical image."""
        weight = np.where(self.good, 1 / self.quiet, 0)
        light, strength = ((weight * own * part).sum(axis=1) for part in (self.light, own))
        seen = strength > 0
        return float(np.median(light[seen] / np.sqrt(strength[seen]))) if seen.any() else 0.0

    def explain(
        self,
        ra: NDArray[np.float64],
        dec: NDArray[np.float64],
        stars: Stars,
        wanted: NDArray[np.intp],
    ) -> Measurements:
        """Return the light of the object in the wanted images.

        Parameters
        ----------
        ra, dec
            Where the object is in each of the pieces.
        stars
            The known stars around.
        wanted
            Numbers of the pieces in which the object is at this place.
        """
        places = self.places(ra[None, self.images], dec[None, self.images])
        whole, *moved = self.shares(places, halo=True, shifts=True)[:, 0]
        unknown = self.raster(fine=self._sigma(whole) < FAINT)
        found = _Explanation(
            self,
            whole,
            np.array(moved),
            self.known(stars),
            _Points.of(self, unknown, self.curves[1], halo=False),
        )
        k = np.flatnonzero(np.isin(self.images, wanted))
        middle = self.good[:, AROUND * SIDE + AROUND]
        total = whole.sum(axis=1)
        seen = np.sum(whole * found.used, axis=1) / np.where(total > 0, total, 1)
        unit = self.unit[k]
        beside = found.beside[k] * unit
        shared = found.shared[k][:, k] * np.outer(unit, unit)
        return Measurements(
            image=np.array([self.exposures[i].name for i in k]),
            detector=np.full(len(k), self.detector),
            mjd=np.array([self.exposures[i].mjd for i in k]),
            wavelength=self.wavelength[k, AROUND, AROUND],
            band=self.band[k],
            light=found.light[k] * unit,
            noise=np.sqrt(found.variance[k]) * unit,
            shared=shared + LEFT_OVER**2 * np.outer(beside, beside),
            beside=beside,
            seen=np.where(middle, seen, 0)[k],
            full=np.zeros(len(k)),
            least=np.zeros(len(k)),
            causes=np.zeros((len(k), len(CAUSES))),
        )


@dataclass(frozen=True)
class _Points:
    """Points with smooth spectra."""

    shares: NDArray[np.float64]
    """For each point, image and pixel."""
    bumps: NDArray[np.float64]
    """For each point, image and number of the spectrum."""
    stiffness: NDArray[np.float64]
    shifts: NDArray[np.float64]
    """How the shares change if a point moves by one pixel down, and by one to the right."""

    @classmethod
    def of(
        cls,
        surroundings: Surroundings,
        places: NDArray[np.float64],
        curves: Curves,
        *,
        halo: bool,
    ) -> Self:
        """Prepare points at these places."""
        shares, *shifts = surroundings.shares(places, halo=halo, shifts=True)
        bumps = surroundings.bumps(places, curves)
        return cls(shares, bumps, curves.stiffness(), np.array(shifts))

    def __len__(self) -> int:
        return len(self.shares)

    def grouped(self, groups: Sequence[NDArray[np.intp]], light: NDArray[np.float64]) -> Self:
        """Make one point of each group, in which each star has its share of the light."""
        weight = np.zeros((len(groups), len(self)))
        for k, group in enumerate(groups):
            weight[k, group] = light[group] / light[group].sum()
        return replace(
            self,
            shares=np.einsum("gj,jnp->gnp", weight, self.shares),
            bumps=np.einsum("gj,jnm->gnm", weight, self.bumps),
            shifts=np.einsum("gj,ajnp->agnp", weight, self.shifts),
        )

    def joined(self, others: Self) -> Self:
        """Return these points and others with the same kind of spectrum."""
        return replace(
            self,
            shares=np.concatenate([self.shares, others.shares]),
            bumps=np.concatenate([self.bumps, others.bumps]),
            shifts=np.concatenate([self.shifts, others.shifts], axis=1),
        )

    def light(self) -> NDArray[np.float64]:
        """Return the light in each pixel from each number, with the axes image, number, pixel."""
        points, images, pixels = self.shares.shape
        light = self.shares[:, :, None, :] * self.bumps[:, :, :, None]
        return light.transpose(1, 0, 2, 3).reshape(images, points * self.bumps.shape[2], pixels)


class _Explanation:
    """The most likely light of everything around an object.

    Some numbers belong to a single image: the light of the object, the level of the sky, and how
    much each neighbour differs from its spectrum. All others are shared by the images. The own
    numbers are eliminated image by image, and what is left is one small system of equations. Its
    solution is exact, and so is the uncertainty.
    """

    def __init__(
        self,
        around: Surroundings,
        own: NDArray[np.float64],
        moved: NDArray[np.float64],
        stars: _Points,
        unknown: _Points,
    ) -> None:
        light, quiet, good = around.light, around.quiet, around.good
        usual = float(np.sqrt(np.median(quiet[good]))) if good.any() else 1.0
        growth = GROWTH[around.detector]
        there = own.max(axis=1) > 0
        inside = own > INSIDE * np.maximum(own.max(axis=1, keepdims=True), 1e-9)
        steady = np.concatenate([stars.light(), unknown.light()], axis=1).swapaxes(1, 2)
        count = stars.bumps.shape[2] * len(stars)
        weight = np.where(good, 1 / quiet, 0)
        # A first guess of each neighbour alone. Too bright does no harm, it only means more freedom.
        strength = np.einsum("jnp,np->j", stars.shares**2, weight)
        height = np.einsum("jnp,np->j", stars.shares, weight * light)
        height = np.maximum(height / np.maximum(strength, 1e-12), usual)
        amounts = np.repeat(height[:, None], len(light), axis=1)
        typical = np.full(len(unknown), (FIRST_GUESS * usual) ** 2)
        model, starlight = np.zeros((2, *light.shape))
        used = good.copy()
        shift = np.zeros((len(light), 2, SIDE**2))
        flat = np.ones((len(light), 1, SIDE**2))
        for _ in range(ROUNDS):
            variance = quiet + growth * np.maximum(model, 0)
            weight = np.where(used, 1 / variance, 0)
            single = np.concatenate(
                [own[:, None], flat, shift, stars.shares.swapaxes(0, 1)], axis=1
            )
            free = np.zeros((len(light), single.shape[1]))
            free[:, 0] = np.where(there, UNLIMITED, 1)  # if it is not there, it has no light
            free[:, 1] = UNLIMITED
            free[:, 2:4] = 1 / SHIFT**2
            free[:, 4:] = 1 / np.maximum(CHANGE * np.abs(amounts.T), 1e-3 * usual) ** 2
            weighted = single * weight[:, None]
            matrix = weighted @ single.swapaxes(1, 2)
            # If only a few pixels are left, they cannot tell everything apart. A tiny share on the
            # diagonal keeps the equations solvable. It changes no other result.
            free += ROUNDING * np.diagonal(matrix, axis1=1, axis2=2)
            matrix += free[:, :, None] * np.eye(single.shape[1])
            inverse = np.linalg.inv(matrix)
            right = (weighted @ light[:, :, None])[..., 0]
            both = weighted @ steady
            every = steady.reshape(-1, steady.shape[2]) * np.sqrt(weight).reshape(-1, 1)
            solved = inverse @ both
            narrow = both.reshape(-1, both.shape[2])
            whole = every.T @ every - narrow.T @ solved.reshape(narrow.shape)
            whole += self._limits(stars, height, unknown, typical)
            covariance = np.linalg.inv(whole)
            target = every.T @ (light * np.sqrt(weight)).ravel()
            shared = covariance @ (target - solved.reshape(narrow.shape).T @ right.ravel())
            alone = (inverse @ right[:, :, None])[..., 0] - solved @ shared
            starlight = np.einsum("np,n->np", own, alone[:, 0])
            starlight += np.einsum("njp,nj->np", single[:, 2:], alone[:, 2:])
            starlight += steady[:, :, :count] @ shared[:count]
            model = starlight + alone[:, 1, None] + steady[:, :, count:] @ shared[count:]
            numbers = shared[:count].reshape(len(stars), stars.bumps.shape[2])
            amounts = np.einsum("jnm,jm->jn", stars.bumps, numbers)
            height = np.maximum(np.median(np.abs(amounts), axis=1), usual)
            every_star = np.maximum(amounts + alone[:, 4:].T, 0)
            shift = np.einsum("ajnp,jn->nap", stars.shifts, every_star)
            shift += np.einsum("anp,n->nap", moved, np.maximum(alone[:, 0], 0))
            typical = self._typical(shared[count:], covariance[count:, count:], unknown, typical)
            typical = np.maximum(typical, (1e-3 * usual) ** 2)
            away = np.abs(light - model) / np.hypot(np.sqrt(variance), SHAPE_ERROR * starlight)
            used = good & (away < np.where(inside, CERTAIN_INSIDE, CERTAIN))
        self.light, self.shift = alone[:, 0], alone[:, 2:4]
        self.used = used
        others = np.einsum("jnp,jn->np", stars.shares, every_star)
        overlap = np.sum(weight * own * others, axis=1)
        self.beside = overlap / np.maximum(np.sum(weight * own**2, axis=1), 1e-12)
        self.variance = np.where(there, inverse[:, 0, 0], np.inf)
        first = solved[:, 0]
        self.shared = first @ covariance @ first.T

    @staticmethod
    def _limits(
        stars: _Points, height: NDArray[np.float64], unknown: _Points, typical: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        """Return what is known about the shared numbers before any pixel is looked at."""
        sizes = [part.bumps.shape[2] for part in (stars, unknown)]
        count = sizes[0] * len(stars)
        limits = np.zeros((count + sizes[1] * len(unknown),) * 2)
        limits[:count, :count] = np.kron(np.diag(1 / height**2), stars.stiffness)
        limits[count:, count:] = np.kron(np.diag(1 / typical), unknown.stiffness)
        return limits

    @staticmethod
    def _typical(
        numbers: NDArray[np.float64],
        covariance: NDArray[np.float64],
        unknown: _Points,
        before: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        """Return the mean square of the unknown light at each place.

        It comes from what was found there and what may be there. Most places are alike, but a star
        that no list contains can shine at one of them. So each place has its own value, and is
        only drawn to the usual one, as if this had been measured a few times.
        """
        size = unknown.bumps.shape[2]
        found = numbers.reshape(len(unknown), size)
        blocks = covariance.reshape(len(unknown), size, len(unknown), size)
        each = np.arange(len(unknown))
        possible = found[:, :, None] * found[:, None, :] + blocks[each, :, each, :]
        own = np.einsum("jmn,mn->j", possible, unknown.stiffness)
        usual = 1 / np.mean(1 / before)
        return (ALIKE * usual + own) / (ALIKE + size)
