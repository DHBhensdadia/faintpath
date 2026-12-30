"""Draw a spectrum: the light spread out as in a spectrograph, and the exact values below it.

Both have the same scale of wavelengths, so a dark gap above stands over the dip in the curve. What a
molecule takes away is written at the gap itself, with its uncertainty.
"""

from base64 import b64encode
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from html import escape

import numpy as np
from numpy.typing import ArrayLike, NDArray

from faintpath.drawing import FONT, INK, LINES, PAPER, QUIET, write
from faintpath.molecules import Missing
from faintpath.pictures import SOFT, encode
from faintpath.quality import listed
from faintpath.spectrum import CHANNELS, RANGES, Spectrum
from faintpath.strip import REACH, STEP, NearLight

WIDTH, LEFT, RIGHT = 1080, 74, 30
"""Size of the drawing, and space on both sides, in points."""
SLIT_TOP, SLIT_HEIGHT = 104, 124
CHART_TOP, CHART_HEIGHT = 306, 268
BELOW = 151
"""Space under the chart."""
ENDS = 0.735, 5.09
"""Wavelengths at both ends in µm."""
TICKS = 0.8, 1, 1.5, 2, 2.5, 3, 4, 5
MARK = "#ffb000"
"""Colour of everything that points at the object."""
CURVE = "#1f5fae"
WHITE = 1.15
"""White is this many times the brightest light in the row of the object."""
FAINTEST_WHITE = 8.0
"""White is at least this many times the noise, so that an empty sky stays dark."""
UNSEEN = 46
"""Shade of places that were not measured, from 0 to 255."""
CLEAR = f"text-anchor='middle' stroke='{PAPER}' stroke-width='3' paint-order='stroke'"
"""A name with a light edge, so that it can be read over the curve."""
LABEL = 62.0
"""Points that the name of a molecule needs. Names that are closer stand in two rows."""
ROW = 31.0
WHY = (
    "too bright: its middle pixels get full and spill, so no pixel is right here",
    "too bright: no pixel is right here",
    "too bright",
)
"""The longest one that fits into the gap is used."""
LETTER = 6.4
"""Width of a letter in points."""
SYMBOLS = {
    "water": "H₂O",
    "methane": "CH₄",
    "carbon dioxide": "CO₂",
    "carbon monoxide": "CO",
    "water ice": "H₂O ice",
    "methane ice": "CH₄ ice",
}


@dataclass(frozen=True)
class Reference:
    """The light in the band of another telescope."""

    name: str
    band: tuple[float, float]
    """Wavelengths at which it is half as sensitive as at its best."""
    light: float
    """In µJy."""


def draw(
    name: str,
    about: str,
    spectrum: Spectrum,
    near: NearLight,
    missing: Sequence[Missing],
    references: Sequence[Reference],
    scale_error: float,
    least: Mapping[int, float] | None = None,
    larger: Mapping[int, float] | None = None,
) -> str:
    """Return an SVG drawing of a spectrum.

    Parameters
    ----------
    name, about
        Of the object, and one line about it.
    spectrum
        The measured spectrum.
    near
        Pixels around the object.
    missing
        What molecules take away.
    references
        Measurements of other telescopes.
    scale_error
        Share by which all points together can be wrong.
    least
        Light in µJy that the object has at least, for each detector for which it is too bright.
    larger
        The detectors with a larger `scale_error`, and this error.
    """
    least = least or {}
    recoloured = bool(spectrum.recoloured)
    below = CHART_TOP + CHART_HEIGHT
    errors = f"± {100 * scale_error:.0f} %"
    if larger:
        errors += f", and in {listed(list(larger))} by ± {100 * max(larger.values()):.0f} %"
    meaning = _meaning(below + 68, missing, references, errors, least, recoloured=recoloured)
    height = below + max(BELOW, 66 + 17 * len(meaning))
    chart = _Chart.of(spectrum, [*(reference.light for reference in references), *least.values()])
    middle, centred = SLIT_TOP + SLIT_HEIGHT / 2, "text-anchor='middle'"
    end = WIDTH - RIGHT
    parts = [
        f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 {WIDTH} {height}' {FONT}>",
        f"<title>{escape(name)}</title>",
        f"<rect width='{WIDTH}' height='{height}' fill='{PAPER}'/>",
        write(LEFT, 32, name, INK, 19, "font-weight='600'"),
        write(LEFT, 53, about, QUIET, 12),
        *_slit(near),
        *_too_bright(sorted(least)),
        # Two marks beside the slit hold on to the row of the object.
        (
            f"<path d='M{LEFT - 12} {middle:.1f}h8M{end + 4} {middle:.1f}h8' stroke='{MARK}' "
            "stroke-width='3'/>"
        ),
        write(LEFT - 16, SLIT_TOP + 11, "north", QUIET, 11, "text-anchor='end'"),
        write(LEFT - 16, SLIT_TOP + SLIT_HEIGHT - 2, "south", QUIET, 11, "text-anchor='end'"),
    ]
    for number, ends in enumerate(RANGES, 1):
        a, b = _across(np.array(ends) * _half_step(ends)).tolist()
        parts.append(
            f"<path d='M{a + 1:.1f} {SLIT_TOP - 7}H{b - 1:.1f}' stroke='{QUIET}' stroke-width='1.5'/>"
        )
        label = "detector 1" if number == 1 else str(number)
        parts.append(write((a + b) / 2, SLIT_TOP - 13, label, QUIET, 11, centred))
    parts += [*chart.grid(), *chart.molecules(spectrum, missing), *chart.points(spectrum)]
    parts += chart.least(least)
    parts += [*chart.references(references), *chart.scale(scale_error)]
    parts.append(
        write((LEFT + end) / 2, below + 40, "wavelength in µm", QUIET, 12, "text-anchor='middle'")
    )
    return "\n".join([*parts, *meaning, "</svg>\n"])


def _across(wavelength: ArrayLike) -> NDArray[np.float64]:
    """Return where wavelengths are, from the left."""
    first, last = np.log(ENDS)
    share = (np.log(np.asarray(wavelength, float)) - first) / (last - first)
    return LEFT + (WIDTH - RIGHT - LEFT) * share


def _half_step(ends: tuple[float, float]) -> NDArray[np.float64]:
    """Return the factors from the middle of the first and last channel to their outer edges."""
    half = (ends[1] / ends[0]) ** (0.5 / (CHANNELS - 1))
    return np.array([1 / half, half])


def _slit(near: NearLight) -> list[str]:
    """Return the light around the object, with a picture for each detector."""
    light, noise = near.strip()
    own = light[np.abs(np.arange(len(light)) - len(light) // 2) <= 1]
    known = np.isfinite(light)
    if not known.any():
        return []
    usual = float(np.nanmedian(noise))
    top = max(WHITE * float(np.nanmax(own, initial=0)), FAINTEST_WHITE * usual)
    shade = np.arcsinh(np.where(known, light, 0) / usual / SOFT) / np.arcsinh(top / usual / SOFT)
    grey = np.where(known, np.rint(255 * np.clip(shade, 0, 1)), UNSEEN).astype(np.uint8)
    parts = []
    for k, ends in enumerate(RANGES):
        a, b = _across(np.array(ends) * _half_step(ends)).tolist()
        picture = encode(grey[::-1, k * CHANNELS : (k + 1) * CHANNELS])
        parts.append(
            f"<image x='{a:.2f}' y='{SLIT_TOP}' width='{b - a:.2f}' height='{SLIT_HEIGHT}' "
            f"preserveAspectRatio='none' style='image-rendering:pixelated' "
            f"href='data:image/png;base64,{b64encode(picture).decode()}'/>"
        )
    return parts


def _too_bright(detectors: Sequence[int]) -> list[str]:
    """Return why there is no light in the middle of the slit, written where it is missing."""
    parts = []
    for first in detectors:
        if first - 1 in detectors:
            continue
        last = next(d for d in range(first, len(RANGES) + 1) if d + 1 not in detectors)
        a, b = _across([RANGES[first - 1][0], RANGES[last - 1][1]]).tolist()
        text = next((words for words in WHY if len(words) * LETTER < b - a), "")
        y = SLIT_TOP + SLIT_HEIGHT / 2 + 4
        parts.append(write((a + b) / 2, y, text, PAPER, 12, "text-anchor='middle'"))
    return parts


@dataclass(frozen=True)
class _Chart:
    """The exact values, on an even scale that begins at zero."""

    top: float
    """Light at the upper edge, in the unit of the chart."""
    lowest: float
    unit: str
    size: float
    """µJy in one unit."""

    @classmethod
    def of(cls, spectrum: Spectrum, others: Sequence[float]) -> "_Chart":
        channels = spectrum.channels
        known = np.isfinite(channels.light)
        upper = np.max((channels.light + channels.error)[known], initial=0)
        upper = max([upper, *others])
        lower = np.min((channels.light - channels.error)[known], initial=0)
        size, unit = (
            next(
                (size, unit)
                for size, unit in ((1e6, "Jy"), (1e3, "mJy"), (1, "µJy"))
                if upper >= size
            )
            if upper >= 1
            else (1.0, "µJy")
        )
        return cls(1.08 * float(upper) / size, 1.08 * float(lower) / size, unit, size)

    def down(self, light: ArrayLike) -> NDArray[np.float64]:
        """Return where light in µJy is, from above."""
        share = (np.asarray(light, float) / self.size - self.lowest) / (self.top - self.lowest)
        return CHART_TOP + CHART_HEIGHT * (1 - share)

    def grid(self) -> list[str]:
        """Return the lines and numbers of both scales."""
        end, below = WIDTH - RIGHT, CHART_TOP + CHART_HEIGHT
        step = 10 ** np.floor(np.log10(self.top))
        step *= next((k for k in (1, 0.5, 0.2, 0.1) if self.top / (k * step) >= 4), 0.1)
        parts = []
        for level in np.arange(np.ceil(self.lowest / step), self.top / step) * step + 0.0:
            y = float(self.down(level * self.size))
            colour = QUIET if abs(level) < step / 2 else LINES
            parts.append(f"<path d='M{LEFT} {y:.1f}H{end}' stroke='{colour}' stroke-width='1'/>")
            parts.append(write(LEFT - 9, y + 4, f"{level:g}", QUIET, 12, "text-anchor='end'"))
        for tick in TICKS:
            x = float(_across(tick))
            parts.append(f"<path d='M{x:.1f} {below}v6' stroke='{QUIET}'/>")
            parts.append(write(x, below + 21, f"{tick:g}", QUIET, 12, "text-anchor='middle'"))
        parts.append(write(LEFT - 9, CHART_TOP - 12, self.unit, QUIET, 12, "text-anchor='end'"))
        return parts

    def points(self, spectrum: Spectrum) -> list[str]:
        """Return single measurements, the curve with its uncertainty, and the channels."""
        own, used = spectrum.measured, spectrum.used
        below = CHART_TOP + CHART_HEIGHT
        places = zip(_across(own.wavelength[used]), self.down(own.light[used]), strict=True)
        dots = "".join(f"M{x:.1f} {y:.1f}h0" for x, y in places if CHART_TOP - 6 <= y <= below + 1)
        parts = [
            (
                f"<path d='{dots}' stroke='{QUIET}' stroke-width='2' stroke-linecap='round' "
                "opacity='0.35'/>"
            )
        ]
        for number, ends in enumerate(RANGES, 1):
            wavelength = np.geomspace(*(np.array(ends) * _half_step(ends)), 120)
            detector = np.full(len(wavelength), number)
            light, covariance = spectrum.at(wavelength, detector)
            error = np.sqrt(np.diag(covariance))
            covered = spectrum.covered(wavelength, detector) & np.isfinite(light)
            for part in np.split(np.arange(120), np.flatnonzero(np.diff(covered)) + 1):
                if len(part) < 2 or not covered[part[0]]:
                    continue
                x = _across(wavelength[part])
                upper, lower = (self.down(light[part] + side * error[part]) for side in (1, -1))
                around = np.concatenate([x, x[::-1]]), np.concatenate([upper, lower[::-1]])
                parts.append(
                    f"<polygon points='{_points(*around)}' fill='{CURVE}' opacity='0.25'/>"
                )
                line = _points(x, self.down(light[part]))
                parts.append(
                    f"<polyline points='{line}' fill='none' stroke='{CURVE}' stroke-width='2' "
                    "stroke-linejoin='round'/>"
                )
        return parts

    def molecules(self, spectrum: Spectrum, missing: Sequence[Missing]) -> list[str]:
        """Return a fine line in each gap, from the curve to the light without the molecule."""
        parts, last, row = [], -np.inf, 0
        for found in missing:
            if not (found.there or found.perhaps):
                continue
            x = float(_across(found.band.middle))
            row = 1 - row if x - last < LABEL else 0
            last = x
            inside = np.geomspace(*found.band.inside, 9)
            left = float(np.nanmean(spectrum.at(inside)[0]))
            y, without = self.down([left, left / (1 - min(found.depth, 0.99))]).tolist()
            text = CHART_TOP - 28 - ROW * row
            above = text + 19
            place = float(np.clip(x, LEFT + 20, WIDTH - RIGHT - 20))
            parts += [
                f"<path d='M{x:.1f} {above:.1f}V{without:.1f}' stroke='{LINES}' stroke-width='1'/>",
                (
                    f"<path d='M{x:.1f} {without:.1f}V{y:.1f}M{x - 5:.1f} {without:.1f}h10"
                    f"M{x - 5:.1f} {y:.1f}h10' stroke='{MARK}' stroke-width='2' fill='none'/>"
                ),
                write(
                    place, text, _symbol(found), INK, 12, "text-anchor='middle' font-weight='600'"
                ),
                write(
                    place,
                    text + 14,
                    f"{'perhaps ' if found.perhaps else ''}{100 * found.depth:.0f} ± "
                    f"{max(100 * found.error, 1):.0f} %",
                    QUIET,
                    11,
                    "text-anchor='middle'",
                ),
            ]
        return parts

    def references(self, references: Sequence[Reference]) -> list[str]:
        """Return an open diamond for each measurement of another telescope."""
        parts = []
        for reference in references:
            y = float(self.down(reference.light))
            first, last = _across(reference.band).tolist()
            x = (first + last) / 2
            parts.append(f"<path d='M{first:.1f} {y:.1f}H{last:.1f}' stroke='{INK}'/>")
            parts.append(
                f"<path d='M{x:.1f} {y - 5:.1f}l5 5l-5 5l-5 -5z' fill='{PAPER}' stroke='{INK}' "
                "stroke-width='1.4'/>"
            )
            parts.append(write(x, y - 9, reference.name, INK, 11, CLEAR))
        return parts

    def least(self, least: Mapping[int, float]) -> list[str]:
        """Return a dotted line with arrows where the light is only known to be higher."""
        parts = []
        for detector, light in least.items():
            a, b = _across(RANGES[detector - 1]).tolist()
            y = float(self.down(light))
            parts.append(
                f"<path d='M{a + 8:.1f} {y:.1f}H{b - 8:.1f}' stroke='{CURVE}' stroke-width='1.6' "
                "stroke-dasharray='0.1 4' stroke-linecap='round'/>"
            )
            count = max(1, round((b - a) / 75))
            for x in (a + (b - a) * (np.arange(count) + 0.5) / count).tolist():
                parts.append(
                    f"<path d='M{x:.1f} {y - 5:.1f}v-15m-3.5 4.5l3.5 -4.5l3.5 4.5' fill='none' "
                    f"stroke='{CURVE}' stroke-width='1.3'/>"
                )
        return parts

    def scale(self, error: float) -> list[str]:
        """Return a bracket that shows how far all points together can be wrong."""
        middle = self.top / 1.08 * self.size
        upper, lower = self.down([middle * (1 + error), middle * (1 - error)]).tolist()
        x = WIDTH - RIGHT + 10
        return [
            (
                f"<path d='M{x - 4} {upper:.1f}h8M{x} {upper:.1f}V{lower:.1f}M{x - 4} {lower:.1f}h8' "
                f"stroke='{QUIET}' stroke-width='1.5' fill='none'/>"
            )
        ]


def _symbol(missing: Missing) -> str:
    return SYMBOLS.get(missing.band.molecule, missing.band.molecule)


def _points(x: NDArray[np.float64], y: NDArray[np.float64]) -> str:
    return " ".join(f"{a:.1f},{b:.1f}" for a, b in zip(x.tolist(), y.tolist(), strict=True))


def _meaning(
    y: float,
    missing: Sequence[Missing],
    references: Sequence[Reference],
    errors: str,
    least: Mapping[int, float],
    recoloured: bool,
) -> list[str]:
    """Return what the signs in the drawing mean, in lines."""
    found = [part for part in missing if part.there or part.perhaps]
    names = dict.fromkeys(part.band.molecule for part in found)
    lines = [
        (
            f"Above: thin slices of all images side by side, {2 * REACH + STEP:.0f} arcseconds of sky "
            f"from south to north. The object is in the marked row."
        ),
        (
            f"Below: dots are single images, the line is the spectrum, its shade is ± 1 σ. The bracket at "
            f"the right: all points together can be wrong by {errors}."
        ),
    ]
    if recoloured:
        lines.append(
            "Its colour changed between the visits. So the line is an average of different spectra, "
            "and can look wavy."
        )
    if least:
        lines.append(
            "Arrows: it is too bright here. Its light is higher than the dotted line, by an unknown "
            "amount."
        )
    if found:
        symbols = ", ".join(f"{SYMBOLS.get(name, name)} = {name}" for name in names)
        lines.append(
            f"Numbers: share of the light that is missing where a molecule absorbs. {symbols}."
        )
    elif any(not part.why_not for part in missing):
        lines.append("No molecule or ice takes a clear part of the light.")
    if references:
        lines.append(
            "Diamonds: averages over the range of their bar, from 2MASS (J, H, Ks), WISE (W1) and "
            "Gaia (z, y). Compare them with the same average of the curve, as in the printed table."
        )
    return [write(LEFT, y + 17 * k, line, QUIET, 11) for k, line in enumerate(lines)]
