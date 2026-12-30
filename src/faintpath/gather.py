"""Gather all images of one object, and measure its light in each of them.

An object that stays is in one small field. One that moves is followed: its path is cut into short
stretches, and each has a field of its own. Images from other days show what is behind it there.
"""

from collections.abc import Sequence
from dataclasses import dataclass, replace
from dataclasses import field as made_by
from typing import Self

import numpy as np
from astropy.time import Time
from numpy.typing import NDArray

from faintpath.apart import Measurements, measure_apart
from faintpath.archive import ArchiveError, ImageEntry
from faintpath.copies import copies_on, infrared, without_copies
from faintpath.disturbances import disturbances
from faintpath.exposure import Exposure
from faintpath.field import Piece
from faintpath.index_update import find_images
from faintpath.motion import Viewpoints
from faintpath.options import Found, say
from faintpath.overfull import SPILLS, in_time, without_spilled
from faintpath.pieces import load_pieces
from faintpath.square import SquareField
from faintpath.stars import Stars
from faintpath.strip import NearLight
from faintpath.study import StarLists
from faintpath.target import Target, from_earth
from faintpath.visits import visits
from faintpath.wings import left_beside, whole
from faintpath.worlds import World

NEEDED = 180.0
"""Arcseconds around an object that are loaded."""
LONGEST = 240.0
"""Arcseconds of a path that are loaded as one field."""
FEW_PARTS = 5
"""With more parts of a path, the user is told how long it takes."""
MOST_IMAGES = 100
"""Images of the object that are used, for each detector. There can be thousands close to the poles
of the ecliptic."""
MOST_STRETCHES = 40
"""An asteroid crosses many fields."""
MOST_BEHIND, ALL_BEHIND = 25, 450
"""Images that show what is behind a moving object: for each stretch and detector, and in total."""
SAME_STAR = 3.0
"""Arcseconds between a star that was asked for and the known star that is meant. A pixel is 6."""
YEARS = range(2000, 2025)
"""Many lists give the place of a star for the year 2000, and others for a year since then. If no star
is at a place today, the one that was there in one of these years is meant."""
GONE = 60.0
"""Not if it is more arcseconds away today, because the loaded images do not show it well."""
ONE_LIGHT = 2.0
"""Known stars this close to the object cannot be told from it. They are measured together."""

ONE_PIXEL = 6.15
MUCH_FAINTER = 0.01
"""So are stars in the same pixel that have less than this share of its light. They change nothing,
but the fit could give them much of its light: 23 to 70 % of HD 163466 and HD 2811 went to stars that
do not exist. Gaia's newest list has such entries around bright stars."""
CROWD = 50.0
"""Known stars up to this many arcseconds from the object can disturb it."""
MOSTLY = 0.75
"""If an object is too bright for more than this share of the images of a detector, the others are not
used either. They are the ones in which it looked too faint by chance: by 12 % in the middle."""
MUCH_BRIGHTER = 20.0
"""An object this many times brighter than the electronic copy of a star is measured under it."""


@dataclass(frozen=True)
class Stretch:
    """A part of the path of an object."""

    field: SquareField
    shown: list[ImageEntry]
    """Images that show the object."""
    behind: list[ImageEntry] = made_by(default_factory=list)
    """Images of the same place from other days."""


@dataclass(frozen=True)
class Gathered:
    """The measurements of an object, and what has to be known about them."""

    measured: Measurements | None
    """None if the object is in none of the images."""
    images: int
    """Images that were looked at."""
    star: Stars | None
    """The object in the list of Gaia, if it is there."""
    away: float
    """Arcseconds between this star and the place that was asked for."""
    year: int | None
    """When the star was at this place, if it has left it."""
    together: Stars | None
    """Known stars that cannot be told from the object."""
    crowd: int
    """How many other known stars are around the object, where there are the most."""
    near: NearLight
    """The pixels around the object, for a drawing."""
    failed: dict[str, str]
    """Images that could not be loaded, with the reason."""
    from_sun: float | None
    """Typical distance of a world from the Sun in AU. Its light is the one at this distance."""


def stretches(found: Found, only: int | None = None) -> list[Stretch]:
    """Return the fields and the images that are needed.

    Parameters
    ----------
    found
        The object and its images.
    only
        Number of the only visit that is used.
    """
    entries = found.shown
    if only is not None:
        entries = [entries[k] for k in visits([entry.mjd for entry in entries])[only - 1]]
    entries = evenly(entries, MOST_IMAGES)
    if not entries:
        return []
    target = found.target
    ra, dec = target.places(np.array([entry.mjd for entry in entries]))
    parts = _cut(ra, dec)
    if len(parts) > MOST_STRETCHES:
        steps = np.linspace(0, len(parts) - 1, MOST_STRETCHES)
        parts = [parts[k] for k in np.rint(steps).astype(int)]
    detectors = len(found.limits["detectors"])
    behind = min(MOST_BEHIND, ALL_BEHIND // (len(parts) * detectors))
    result = []
    for part in parts:
        shown = [entries[k] for k in part]
        field = _around(ra[part], dec[part])
        others = []
        if isinstance(target.body, World) and behind:
            names = {entry.name for entry in shown}
            every = find_images(field, detectors=found.limits["detectors"], say=lambda _: None)
            others = evenly([entry for entry in every if entry.name not in names], behind)
        result.append(Stretch(field, shown, others))
    return result


def evenly(entries: Sequence[ImageEntry], most: int) -> list[ImageEntry]:
    """Return images that are spread evenly over time, at most this many of each detector."""
    chosen = []
    for detector in sorted({entry.detector for entry in entries}):
        own = [entry for entry in entries if entry.detector == detector]
        steps = np.linspace(0, len(own) - 1, min(most, len(own)))
        chosen += [own[k] for k in np.rint(steps).astype(int)]
    return sorted(chosen, key=lambda entry: (entry.mjd, entry.detector))


def _offsets(
    ra: NDArray[np.float64], dec: NDArray[np.float64], first: int
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return how far places are from one of them, in arcseconds to the north and the west."""
    return SquareField(float(ra[first]), float(dec[first]), 0).offsets(ra, dec)


def _cut(ra: NDArray[np.float64], dec: NDArray[np.float64]) -> list[NDArray[np.intp]]:
    """Return the numbers of the places of each stretch. The places are in the order of time."""
    parts, start = [], 0
    while start < len(ra):
        north, west = (np.nan_to_num(part[start:], nan=np.inf) for part in _offsets(ra, dec, start))
        spans = [
            np.maximum.accumulate(side) - np.minimum.accumulate(side) for side in (north, west)
        ]
        far = np.maximum(*spans) > LONGEST
        count = int(np.argmax(far)) if far.any() else len(far)
        parts.append(np.arange(start, start + count))
        start += count
    return parts


def _around(ra: NDArray[np.float64], dec: NDArray[np.float64]) -> SquareField:
    """Return a field around places."""
    north, west = _offsets(ra, dec, 0)
    middle = [np.array([(side.max() + side.min()) / 2]) for side in (north, west)]
    span = max(np.ptp(north), np.ptp(west))
    first = SquareField(float(ra[0]), float(dec[0]), 0)
    centre = (round(float(value[0]), 5) for value in first.places(*middle))
    return SquareField(*centre, float(np.ceil(span) + NEEDED))


def gather(target: Target, parts: Sequence[Stretch]) -> Gathered:
    """Load the images and measure the object in each of them."""
    measured, near, failed, meant, crowd = [], [], {}, None, 0
    if len(parts) > FEW_PARTS:
        say(
            f"The path has {len(parts)} parts, and each takes about a minute. With --visit, only one "
            f"visit is measured."
        )
    for number, part in enumerate(parts, 1):
        if len(parts) > 1:
            say(f"Part {number} of {len(parts)} of the path:")
        entries = [*part.shown, *part.behind]
        loaded = load_pieces([(entry.name, entry.code) for entry in entries], part.field, say)
        failed |= loaded.failed
        if not loaded.pieces:
            continue
        lists = StarLists.around(part.field)
        if isinstance(target.body, Stars):
            lists = replace(
                lists,
                field=with_motion(lists.field, target.body),
                bright=with_motion(lists.bright, target.body),
            )
        meant = Meant.of(target, [piece.exposure for piece in loaded.pieces], lists.field)
        shown = [entry.name for entry in part.shown]
        own = np.array([piece.exposure.name in shown for piece in loaded.pieces])
        pieces = [piece for piece, here in zip(loaded.pieces, own, strict=True) if here]
        near.append(NearLight.of(pieces, meant.ra[own], meant.dec[own]))
        if pieces:
            views = Viewpoints.of([piece.exposure for piece in pieces])
            away = _between(*meant.others.seen_from(views), meant.ra[own], meant.dec[own])
            crowd = max(crowd, int(np.sum(away < CROWD)))
        for found in measure_object(loaded.pieces, meant, lists.bright):
            measured.append(found[np.isin(found.image, shown)])
    if meant is None:
        raise ArchiveError("None of the images could be used.")
    joined, from_sun = Measurements.joined(measured) if measured else None, None
    if joined is not None and isinstance(target.body, World):
        joined, from_sun = _at_one_distance(joined, target.body)
    images = sum(len(part.shown) for part in parts)
    return Gathered(
        joined,
        images,
        meant.star,
        meant.away,
        meant.year,
        meant.together,
        crowd,
        NearLight.joined(near),
        failed,
        from_sun,
    )


@dataclass(frozen=True)
class Meant:
    """Where the object is in some images, and the stars around it."""

    ra: NDArray[np.float64]
    dec: NDArray[np.float64]
    others: Stars
    """All known stars but the object."""
    star: Stars | None = None
    away: float = 0.0
    year: int | None = None
    together: Stars | None = None
    """These have the same meaning as in `Gathered`."""

    @classmethod
    def of(cls, target: Target, exposures: Sequence[Exposure], stars: Stars) -> Self:
        """Find the object among the known stars.

        A typed position is often a second of arc beside the star that is meant, and lists give
        the place of a moving star for some year. Gaia knows place and motion best.
        """
        views = Viewpoints.of(exposures)
        ra, dec = (part[0] if part.ndim == 2 else part for part in target.body.seen_from(views)[:2])
        if isinstance(target.body, World) or not len(stars):
            return cls(ra, dec, stars)
        away = _between(*stars.seen_from(views), ra, dec)
        nearest, year = int(np.argmin(away)), None
        if away[nearest] > SAME_STAR:
            nearest, year = earlier(stars, float(np.median(ra)), float(np.median(dec)))
            if year is None or away[nearest] > GONE:
                return cls(ra, dec, stars)
        star = stars[nearest : nearest + 1]
        ra, dec = (part[0] for part in star.seen_from(views))
        away_now = _between(*stars.seen_from(views), ra, dec)
        light = 10 ** (-0.4 * infrared(stars, 3))
        fainter = light < MUCH_FAINTER * light[nearest]
        near = (away_now < ONE_LIGHT) | (fainter & (away_now < ONE_PIXEL))
        others = near & (np.arange(len(stars)) != nearest)
        together = stars[others] if others.any() else None
        return cls(ra, dec, stars[~near], star, float(away[nearest]), year, together)


def with_motion(stars: Stars, known: Stars) -> Stars:
    """Return stars in which one gets its motion from another source, if its list does not know it.

    The newest list of Gaia has no motion for some stars with companions, even for bright ones.

    Parameters
    ----------
    stars
        The list.
    known
        One star, with its motion.
    """
    resting = np.flatnonzero(np.isnan(stars.motion_east))
    if not len(resting) or not np.any([known.motion_east, known.motion_north]):
        return stars
    then = known.in_year(float(np.median(stars.epoch[resting])))
    away = _between(stars.ra[resting, None], stars.dec[resting, None], then.ra, then.dec)
    if away.min() > SAME_STAR:
        return stars
    same = np.arange(len(stars)) == resting[np.argmin(away)]
    east, north, parallax = (
        np.where(same & np.isnan(getattr(stars, name)), getattr(then, name), getattr(stars, name))
        for name in ("motion_east", "motion_north", "parallax")
    )
    return replace(stars, motion_east=east, motion_north=north, parallax=parallax)


def earlier(stars: Stars, ra: float, dec: float) -> tuple[int, int | None]:
    """Return the number of the star that was at a place some years ago, and in which year."""
    ras, decs = stars.seen_from(from_earth(Time(list(YEARS), format="jyear").mjd))
    east = ((ras - ra + 180) % 360 - 180) * np.cos(np.radians(dec))
    away = np.hypot(east, decs - dec) * 3600
    star, year = (int(k) for k in np.unravel_index(np.argmin(away), away.shape))
    return star, YEARS[year] if away[star, year] <= SAME_STAR else None


def _between(
    ras: NDArray[np.float64],
    decs: NDArray[np.float64],
    ra: NDArray[np.float64],
    dec: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Return the usual distance between each star and an object, in arcseconds."""
    east = ((ras - ra + 180) % 360 - 180) * np.cos(np.radians(dec))
    return np.median(np.hypot(east, decs - dec), axis=1) * 3600


def measure_object(pieces: Sequence[Piece], meant: Meant, bright: Stars) -> list[Measurements]:
    """Measure an object with the pixels that can be trusted, and an honest uncertainty.

    Bright stars around it spill into the pixels beside them, spread light over their surroundings,
    and have electronic copies. The object itself can be too bright for its middle pixels.
    """
    ra, dec, exposures = meant.ra, meant.dec, [piece.exposure for piece in pieces]
    around = bright[_between(*bright.seen_from(Viewpoints.of(exposures)), ra, dec) > ONE_LIGHT]
    apart = without_spilled(pieces, around)
    pieces, filling = in_time(apart, ra, dec)
    copied = without_copies([piece.exposure for piece in apart], around)
    causes = disturbances(copied, ra, dec, filling.times)
    left = left_beside(exposures, around, ra, dec) * np.sqrt(0.5)
    lines, found = {exposure.name: k for k, exposure in enumerate(exposures)}, []
    for part in _without_copies(pieces, meant, bright):
        own = np.array([lines[name] for name in part.image.tolist()], np.intp)
        full = filling.times[own]
        if np.mean(np.isinf(full)) > MOSTLY:
            full = np.where(full >= SPILLS, np.inf, full)
        seen = np.where(full >= SPILLS, np.where(np.isinf(full), 0, filling.seen[own]), part.seen)
        some = (seen > 0) & np.isfinite(part.light)
        factor = whole(float(np.median(part.light[some]))) if some.any() else 1.0
        found.append(
            replace(
                part,
                light=part.light * factor,
                noise=np.hypot(part.noise, left[own]) * factor,
                shared=(part.shared + np.outer(left[own], left[own])) * factor**2,
                seen=seen,
                full=full,
                least=filling.least[own],
                causes=causes[own],
            )
        )
    return found


def _without_copies(pieces: Sequence[Piece], meant: Meant, bright: Stars) -> list[Measurements]:
    """Measure an object without the pixels that show the electronic copy of a bright star.

    If a copy lies on the object itself, no pixels would be left. For an object that is much
    brighter than the copy they are used, and the copy counts as uncertainty.
    """
    exposures = [piece.exposure for piece in pieces]
    detectors = np.array([exposure.detector for exposure in exposures])
    copies = copies_on(exposures, bright, meant.ra, meant.dec)
    cleaned = without_copies(exposures, bright)
    marked = [replace(p, exposure=e) for p, e in zip(pieces, cleaned, strict=True)]
    found = []
    for detector in np.unique(detectors):
        own = np.flatnonzero(detectors == detector)
        place = meant.ra[own], meant.dec[own], meant.others
        covered = {exposures[k].name: float(copies[k]) for k in own.tolist()}
        if any(covered.values()):
            every = measure_apart([pieces[k] for k in own.tolist()], *place)
            light = np.concatenate([part.light for part in every]) if every else np.zeros(0)
            if len(light) and np.nanmedian(light) > MUCH_BRIGHTER * max(covered.values()):
                for part in every:
                    copy = np.array([covered[name] for name in part.image.tolist()])
                    found.append(replace(part, shared=part.shared + np.outer(copy, copy)))
                continue
        found += measure_apart([marked[k] for k in own.tolist()], *place)
    return found


def _at_one_distance(found: Measurements, world: World) -> tuple[Measurements, float]:
    """Return the light that a world would have at its usual distances from the Sun and from us."""
    views = from_earth(found.mjd)
    from_sun = world.from_sun(views)
    dimmer = (from_sun * world.seen_from(views)[2]) ** 2
    return found.times(dimmer / np.median(dimmer)), float(np.median(from_sun))
