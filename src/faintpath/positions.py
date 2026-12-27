"""Read a position in the sky from a text, in all common ways of writing.

The text can hold right ascension and declination, galactic or ecliptic coordinates, in degrees or
in hours, minutes and seconds, with labels like "RA(J2000) =" or without. A text that can mean two
things is refused with the reason, and never guessed.
"""

import re
from dataclasses import dataclass

import erfa
import numpy as np

SIGNS = {
    **dict.fromkeys("−–—‐‑﹣－", "-"),
    **dict.fromkeys("＋", "+"),
    **dict.fromkeys("º˚ᵈ", "°"),
    **dict.fromkeys("′’‘`´ʹ", "'"),
    **dict.fromkeys("″”“ʺ", '"'),
    "ʰ": "h",
    "ᵐ": "m",
    "ˢ": "s",
    "α": " ra ",
    "δ": " dec ",
    "�": " ",
}
"""Other ways to write a sign. The last one stands where a file has lost a sign."""
LATEX = (
    # In 48\fs50 the unit stands above the point: 48.50 seconds.
    (r"(\d)\s*\\fs(?:ec)?\s*(\d+)", r"\1.\2 s"),
    (r"(\d)\s*\\farcs\s*(\d+)", r'\1.\2"'),
    (r"(\d)\s*\\farcm\s*(\d+)", r"\1.\2'"),
    (r"(\d)\s*\\fdg\s*(\d+)", r"\1.\2°"),
    (r"(\d)\s*\\f([hm])\s*(\d+)", r"\1.\3 \2"),
    (r"\\(?:circ|degr|deg)(?![a-z])", "°"),
    (r"\\farcs|\\arcsec|\\prime\s*\\prime", '"'),
    (r"\\farcm|\\arcmin|\\prime", "'"),
    (r"\\fdg", "°"),
    (r"\\fh", "h"),
    (r"\\fm", "m"),
    (r"\\fs(?:ec)?", "s"),
    (r"\\[a-z]+|\\.|[{}$^~]", " "),
)
UNITS = {
    **dict.fromkeys(("h", "hr", "hrs", "hour", "hours"), "h"),
    **dict.fromkeys(("d", "deg", "degs", "degree", "degrees", "°"), "d"),
    **dict.fromkeys(("m", "min", "mins", "arcmin", "'"), "m"),
    **dict.fromkeys(("s", "sec", "secs", "arcsec", '"'), "s"),
}
SYSTEMS = (
    ("galactic", r"\bgal(?:actic)?\b\.?|\bl(?:ii)?\s*=|\bb(?:ii)?\s*="),
    ("ecliptic", r"\becl(?:iptic)?\b\.?|\blambda\b|\bbeta\b"),
    ("B1950", r"\bb\s?1950(?:\.0*)?(?!\d)|\bfk4\b|(?<=\()\s*1950(?:\.0*)?(?=\s*\))"),
    ("J2000", r"\bj\s?2000(?:\.0*)?(?!\d)|\bicrs\b|\bfk5\b|(?<=\()\s*2000(?:\.0*)?(?=\s*\))"),
)
"""Words that name a system. The first one that is found counts."""
FIRST = r"right ascension|\br\.? ?a\b\.?|\balpha\b"
SECOND = r"declination|\bdecl?\b\.?|\bde\b\.?|\bdelta\b"
HARMLESS = (
    r"\b(?:coordinates?|coords?|positions?|equinox|epoch|longitude|latitude|glon|glat|lon|lat|and)\b"
    r"|\((?:hh?|dd?)[ :]*mm?[ :]*ss?[.s]*\)"
)
PART = re.compile(
    r"(?P<number>\d+\.?\d*|\.\d+)|(?P<sign>[+-])|(?P<unit>[a-z]+|[°'\"])|(?P<cut>[,;/|])"
)


class PositionError(ValueError):
    """The text looks like a position, but it cannot be one, or it can be two."""


@dataclass(frozen=True)
class Position:
    """A place in the sky, and how it was written."""

    ra: float
    """In degrees, for J2000 (ICRS)."""
    dec: float
    step: float
    """Size of the last digit that was written, in arcseconds."""
    meaning: str
    """What was understood, in the units of the text."""


@dataclass(frozen=True)
class _Angle:
    degrees: float
    step: float
    text: str


def read_position(text: str) -> Position | None:
    """Return the position in a text, or None if the text is something else, for example a name."""
    plain = _plain(text)
    if re.match(r"\W*2 ?m(?:ass)? ?j? ?\d{4}", plain):  # an object of the 2MASS survey
        return None
    system = "J2000"
    for name, words in reversed(SYSTEMS):
        plain, found = re.subn(words, " ", plain)
        if found:
            system = name
    plain = re.sub(HARMLESS, " ", plain)
    if re.match(rf"\W*(?:{SECOND})", plain):
        raise PositionError("the declination stands first. Write the right ascension first")
    plain = re.sub(SECOND, " ; ", re.sub(FIRST, " ", plain))
    parts = _parts(plain)
    # "M 31" and "136199" are names, although they have only units and numbers.
    if parts is None or not parts or parts[0][0] == "unit" or len(parts) == 1:
        return None

    first, second = _halves(parts)
    equator = system in {"J2000", "B1950"}
    one, two = _angle(first, time=equator), _angle(second, time=False)
    if abs(two.degrees) > 90:
        raise PositionError(f"{two.text} is not between -90° and 90°")
    if not -360 <= one.degrees <= 360:
        raise PositionError(f"{one.text} is more than a full circle")
    ra, dec = _to_icrs(one.degrees % 360, two.degrees, system)
    step = max(one.step * np.cos(np.radians(two.degrees)), two.step)
    names = ("right ascension", "declination") if equator else ("longitude", "latitude")
    meaning = f"{names[0]} {one.text}, {names[1]} {two.text} ({system})"
    return Position(ra, dec, float(step), meaning)


def _plain(text: str) -> str:
    """Return the text in small letters, with one way to write every sign."""
    plain = text.lower()
    if "\\" in plain or "$" in plain:
        for pattern, sign in LATEX:
            plain = re.sub(pattern, sign, plain)
    for other, sign in SIGNS.items():
        plain = plain.replace(other, sign)
    plain = " ".join(plain.replace("''", '"').split())
    # In 31ˢ.94 and 52″.2, the unit stands before the decimal point.
    plain = re.sub(r"(\d) ?([hmsd°'\"]) ?\.(?=\d)(\d+)", r"\1.\3\2", plain)
    # 085510.83-071442.5 is the short form that is used in names.
    short = r"([+-]?)(\d\d)(\d\d)(\d\d(?:\.\d*)?)"
    return re.sub(rf"^j?{short} ?(?=[+-]){short}$", r"\1\2 \3 \4 \5\6 \7 \8", plain)


def _parts(text: str) -> list[tuple[str, str]] | None:
    """Split a text into numbers, signs and units. None if it has any other word."""
    parts = []
    for word in re.sub(r"[()\[\]=:]", " ", text).split():
        at = 0
        while at < len(word):
            found = PART.match(word, at)
            if not found or (found["unit"] and found["unit"] not in UNITS):
                return None
            kind = str(found.lastgroup)
            parts.append((kind, UNITS[found[0]] if kind == "unit" else found[0]))
            at = found.end()
    return parts


def _halves(parts: list[tuple[str, str]]) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """Return the parts of both angles."""
    numbers = [k for k, (kind, _) in enumerate(parts) if kind == "number"]
    if len(numbers) < 2:
        raise PositionError("a position has two angles, and there is only one number")
    inside = range(numbers[0], numbers[-1])
    signs = [k for k in inside if parts[k][0] == "sign"]
    cuts = [k for k in inside if parts[k][0] == "cut" and parts[k - 1][0] != "cut"]
    if len({parts[k][1] for k in signs}) == 1 and len(cuts) == 1:
        # Some programs repeat the minus of -36° -44′ -29″.
        middle = cuts[0]
        signs = [k for k in signs if k > middle][:1]
    if len(signs) == 1:
        middle = signs[0]
    elif signs:
        raise PositionError("there is a sign in the middle of an angle")
    elif len(cuts) == 1:
        middle = cuts[0]
    elif len(numbers) in {2, 4, 6}:
        middle = numbers[len(numbers) // 2]
    else:
        raise PositionError("it is not clear where the second angle begins. Put a comma there")
    return parts[:middle], parts[middle:]


def _angle(parts: list[tuple[str, str]], *, time: bool) -> _Angle:
    """Return an angle. Minutes and seconds without a unit are those of `time`, or of arc."""
    minus = ("sign", "-") in parts
    numbers, units = [], []
    for kind, text in parts:
        if kind == "number":
            numbers.append(text)
            units.append("")
        elif kind == "unit":
            if not units or units[-1]:
                raise PositionError("a unit stands where a number is expected")
            units[-1] = text
    if not 1 <= len(numbers) <= 3:
        raise PositionError("an angle has one, two or three numbers")
    if any("." in number.rstrip(".") for number in numbers[:-1]):
        raise PositionError("only the last number of an angle can have decimals")

    hours = units[0] == "h" or (time and not units[0] and len(numbers) > 1)
    for unit, expected in zip(units, ("h" if hours else "d", "m", "s"), strict=False):
        if unit not in {"", expected}:
            raise PositionError("the units do not go from hours or degrees to minutes and seconds")
    sizes = [float(number) for number in numbers]
    if hours and minus:
        raise PositionError("hours have no sign")
    if hours and sizes[0] >= 24:
        raise PositionError(f"{numbers[0]} hours are more than a day. Write degrees as one number")
    if any(size > 60 for size in sizes[1:]):
        raise PositionError("there are more than 60 minutes or seconds")

    turn = 15 if hours else 1
    value = turn * sum(size / 60**k for k, size in enumerate(sizes))
    step = turn * 3600 / 60 ** (len(sizes) - 1) / 10 ** len(numbers[-1].partition(".")[2])
    signs = ("h", "m", "s") if hours else ("°", "′", "″")
    written = " ".join(map("".join, zip(numbers, signs, strict=False)))
    return _Angle(-value if minus else value, step, "-" * minus + written)


def _to_icrs(first: float, second: float, system: str) -> tuple[float, float]:
    """Return right ascension and declination in degrees for J2000."""
    a, d = np.radians([first, second])
    match system:
        case "galactic":
            a, d = erfa.g2icrs(a, d)
        case "ecliptic":
            a, d = erfa.eceq06(2451545.0, 0.0, a, d)
        case "B1950":
            a, d, *_ = erfa.fk45z(a, d, 1950.0)
        case _:
            return first, second
    return float(np.degrees(a)) % 360, float(np.degrees(d))
