"""Draw the evidence for a candidate: the light in each set of images, between nothing and a body.

Each row begins with a real picture: all its images added along the path of the candidate. White is as
bright as a body would be there. So the eye sees the same as the number beside it.
"""

from base64 import b64encode
from collections.abc import Sequence

import numpy as np

from faintpath.drawing import FONT, INK, LINES, PAPER, QUIET, write
from faintpath.evidence import Evidence, Reason, Row
from faintpath.pictures import encode

WIDTH, LEFT, RIGHT = 960, 30, 30
"""Size of the drawing, and space on both sides, in points."""
PICTURE = 54
"""Side of a picture."""
STEP = PICTURE + 10
"""From one row to the next."""
NAME = LEFT + PICTURE + 24
FIRST, LAST = 440, 800
"""The axis from the left to the right."""
LEAST, MOST = -0.5, 1.75
"""Light at both ends, as a share of what a body shows."""
TOP = 126
"""Space above the first group."""
MARK = "#ffb000"
"""Colour of everything that points at a body."""
FOUND = "#1f5fae"
DARKEST = -2.0
"""σ that are black."""
WEAKEST_WHITE = 4.0
"""White is at least this many σ, so that noise stays dark if a body would hardly be seen."""
UNSEEN = 46
"""Shade of places without images, from 0 to 255."""
CENTRED = "text-anchor='middle'"


def across(share: float) -> float:
    """Return where a share of the light of a body is, from the left."""
    inside = min(max(share, LEAST), MOST)
    return FIRST + (LAST - FIRST) * (inside - LEAST) / (MOST - LEAST)


def draw(
    evidence: Evidence, title: str, about: str, answer: Sequence[str], notes: Sequence[str]
) -> str:
    """Return an SVG drawing of the evidence for a candidate.

    Parameters
    ----------
    evidence
        All of it.
    title, about
        Which candidate it is, and one line about it.
    answer
        What follows from the evidence, in sentences. The first one is the largest.
    notes
        Sentences below everything else.
    """
    groups = [
        ("Images that were not used to find it. They decide", _rows(evidence), True),
        ("The images that have found it. They only explain", evidence.parts, False),
    ]
    y, body = TOP + 16 * max(len(answer) - 2, 0), []
    top = y
    for name, rows, chance in groups:
        if not rows:
            continue
        body.append(write(LEFT, y, name, INK, 13, "font-weight='600'"))
        y += 14
        for row in rows:
            body += _row(row, y, chance=chance)
            y += STEP
        y += 30
    bottom = y - 36
    reasons = [reason for reason in evidence.reasons if not reason.nothing and reason.error < 1]
    lines = _reasons(reasons, bottom + 62)
    below = bottom + 62 + (30 + 22 * len(reasons) if reasons else 0)
    lines += [write(LEFT, below + 18 * k, note, QUIET, 12) for k, note in enumerate(notes)]
    height = below + 18 * len(notes) + 12
    return "\n".join(
        [
            f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 {WIDTH} {height}' {FONT}>",
            f"<title>{title}</title>",
            f"<rect width='{WIDTH}' height='{height}' fill='{PAPER}'/>",
            write(LEFT, 30, title, QUIET, 12),
            write(LEFT, 47, about, QUIET, 12),
            write(LEFT, 76, answer[0], INK, 18, "font-weight='600'"),
            *(write(LEFT, 96 + 16 * k, line, INK, 12) for k, line in enumerate(answer[1:])),
            *_axis(top, bottom),
            *body,
            *lines,
            "</svg>\n",
        ]
    )


def _rows(evidence: Evidence) -> tuple[Row, ...]:
    return tuple(row for look in evidence.looks for row in look.rows)


def _axis(top: float, bottom: float) -> list[str]:
    """Return the two lines between which the light is measured."""
    nothing, body = across(0), across(1)
    return [
        write(nothing, top, "nothing there", QUIET, 12, CENTRED),
        write(body, top, "a body", INK, 12, f"{CENTRED} font-weight='600'"),
        write(WIDTH - RIGHT, top, "found / a body", QUIET, 12, "text-anchor='end'"),
        f"<path d='M{nothing:.1f} {top + 10}V{bottom}' stroke='{QUIET}'/>",
        f"<path d='M{body:.1f} {top + 10}V{bottom}' stroke='{MARK}' stroke-width='3'/>",
        write(
            (FIRST + LAST) / 2,
            bottom + 18,
            "light along the path, as a share of what a body shows. Grey: what chance shows",
            QUIET,
            11,
            CENTRED,
        ),
    ]


def _row(row: Row, y: float, *, chance: bool) -> list[str]:
    """Return the picture, the name and the light of some images."""
    middle = y + PICTURE / 2
    parts = [_picture(row, y)]
    # Two marks beside the picture hold on to the place where the body has to be.
    parts.append(
        f"<path d='M{LEFT - 7} {middle}h5M{LEFT + PICTURE + 2} {middle}h5' stroke='{MARK}' "
        "stroke-width='3'/>"
    )
    title, _, more = row.name.partition(": ")
    shift = -3 if more else 4
    parts.append(write(NAME, middle + shift, title, INK, 13))
    if more:
        parts.append(write(NAME, middle + 14, more, QUIET, 11))
    if chance and row.usual > 0:
        start, end = across(0), across(row.usual / row.expected)
        parts.append(
            f"<rect x='{start:.1f}' y='{middle - 9}' width='{end - start:.1f}' height='18' "
            f"fill='{LINES}'><title>What chance shows: {row.usual:.1f} σ</title></rect>"
        )
    low, high = across(row.share - row.error), across(row.share + row.error)
    parts.append(
        f"<path d='M{low:.1f} {middle}H{high:.1f}' stroke='{FOUND}' stroke-width='2'/>"
        f"<circle cx='{across(row.share):.1f}' cy='{middle}' r='5' fill='{FOUND}'/>"
    )
    numbers = f"{row.found:.1f} / {row.expected:.1f} σ"
    parts.append(write(WIDTH - RIGHT, middle + 4, numbers, INK, 13, "text-anchor='end'"))
    return parts


def _picture(row: Row, y: float) -> str:
    """Return the images of a row added along the path. North is up, and east is left."""
    white = max(row.expected, WEAKEST_WHITE)
    known = np.isfinite(row.picture)
    shade = (np.where(known, row.picture, 0) - DARKEST) / (white - DARKEST)
    grey = np.where(known, np.rint(255 * np.clip(shade, 0, 1)), UNSEEN).astype(np.uint8)
    data = b64encode(encode(grey[::-1])).decode()
    return (
        f"<image x='{LEFT}' y='{y}' width='{PICTURE}' height='{PICTURE}' "
        f"style='image-rendering:pixelated' href='data:image/png;base64,{data}'>"
        f"<title>{row.size:.0f} arcseconds wide, north is up</title></image>"
    )


def _reasons(reasons: Sequence[Reason], y: float) -> list[str]:
    """Return how much of the light ordinary reasons explain, as bars."""
    if not reasons:
        return []
    title = "How much of its light an ordinary reason explains"
    parts = [write(LEFT, y, title, INK, 13, "font-weight='600'")]
    for k, reason in enumerate(reasons):
        row = y + 24 + 22 * k
        colour = INK if reason.counts else QUIET
        about = f" ({reason.about})" if reason.about else ""
        length = (LAST - FIRST) * reason.share
        parts += [
            write(LEFT, row, reason.name + about, colour, 12),
            f"<rect x='{FIRST}' y='{row - 10}' width='{LAST - FIRST}' height='12' fill='{LINES}'/>",
            (
                f"<rect x='{FIRST}' y='{row - 10}' width='{length:.1f}' height='12' "
                f"fill='{FOUND if reason.counts else QUIET}'/>"
            ),
            write(
                WIDTH - RIGHT,
                row,
                f"{100 * reason.share:.0f} ± {100 * reason.error:.0f} %",
                colour,
                12,
                "text-anchor='end'",
            ),
        ]
    return parts
