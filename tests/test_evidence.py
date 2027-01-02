"""What follows from the evidence for a candidate."""

import json
import math
import re
from base64 import b64decode
from dataclasses import replace
from typing import Any

import numpy as np
import pytest
from test_pictures import read_png

from faintpath.engine import Candidate
from faintpath.evidence import Answer, Evidence, Look, Reason, Row, Shown, divisions, reasons
from faintpath.evidence_command import drawing, text
from faintpath.evidence_drawing import UNSEEN

PICTURE = np.random.default_rng(4).normal(size=(21, 21))
CANDIDATE = Candidate(
    signal=7.5,
    mjd=61000.0,
    ra=134.0,
    dec=27.2,
    distance=66.8,
    distances=(62.5, 89.4),
    motion=(8.5, 2.3),
    light=64.6,
)


def look(times: float, found: float = 2.0, expected: float = 8.0, covered: float = 1.0) -> Look:
    """Return what one other visit says."""
    row = Row("SPHEREx, March 2026", found, expected, PICTURE, 60.0, 3.0)
    return Look("SPHEREx, in other visits", times, covered, (row,))


def evidence(*looks: Look, **more: Any) -> Evidence:
    """Return the evidence for a usual candidate: one in 50 searches has one by chance."""
    values: dict[str, Any] = {
        "code": "8984ae82ba1b",
        "number": 2,
        "candidate": CANDIDATE,
        "when": "26 December 2025 to 2 January 2026",
        "size": 1800.0,
        "false": 0.02,
        "looks": looks,
    }
    return Evidence(**{**values, **more})


def shown(light: float, *, count: int = 60, seed: int = 0, extra: float = 0.0) -> Shown:
    """Return the light of a steady body in images of two detectors, and of one bright moment."""
    weight = np.ones(count)
    found = light + np.random.default_rng(seed).normal(size=count)
    found[7] += extra
    return Shown(found * weight, weight, np.arange(count) / 10 - 3, np.arange(count) % 2 + 1)


def test_before_other_images_are_asked_a_body_is_improbable():
    """20 bodies in 41,253 square degrees, and 0.25 square degrees in the field."""
    assert evidence().before == pytest.approx(20 * 0.25 / 41253 / 0.02, rel=1e-3)
    assert evidence(false=0.0).before == pytest.approx(20 * 0.25 / 41253 / 0.001, rel=1e-3)
    assert evidence().times == 1
    assert evidence().after == evidence().before


@pytest.mark.parametrize(
    ("times", "expected"),
    [
        ((), Answer.UNDECIDED),
        ((0.2,), Answer.UNDECIDED),
        ((0.2, 0.04), Answer.NOTHING),
        ((1e-4,), Answer.NOTHING),
        ((300.0,), Answer.UNDECIDED),
        ((1e4, 30.0), Answer.THERE),
        ((1e4, 0.5), Answer.UNDECIDED),
        ((1e4, 1e-4), Answer.UNDECIDED),
    ],
)
def test_all_images_are_judged_together(times: tuple[float, ...], expected: Answer):
    assert evidence(*map(look, times)).answer is expected


def test_a_known_body_needs_no_other_image():
    assert evidence(look(1e-4), known="Eris").answer is Answer.KNOWN


def test_a_steady_body_is_in_every_part():
    body = shown(1.0)
    parts = {name: body.part(own) for name, own in divisions(body)}
    assert list(parts) == [
        "detector 1",
        "detector 2",
        "first half of the visit",
        "second half of the visit",
        "without its strongest moment",
    ]
    for found, expected in parts.values():
        assert abs(found - expected) < 3
    for first, second in (("detector 1", "detector 2"), ("first half of the visit",) * 2):
        if first != second:
            both = math.hypot(parts[first][1], parts[second][1])
            assert both == pytest.approx(body.signal, rel=1e-6)
    assert not any(reason.counts for reason in reasons(body, []))


def test_halves_have_the_same_weight():
    body = shown(1.0)
    uneven = replace(body, weight=np.where(body.days < 0, 4.0, 1.0))
    parts = {name: uneven.weight[own].sum() for name, own in divisions(uneven)}
    first, second = parts["first half of the visit"], parts["second half of the visit"]
    assert first + second == uneven.weight.sum()
    assert abs(first - second) <= 2 * 4


def test_the_strongest_moment_is_left_out():
    flash = four_images(50)
    (_, rest) = divisions(flash)[-1]
    assert np.flatnonzero(~rest).tolist() == [20, 21, 22, 23]


@pytest.mark.parametrize("seed", range(6))
def test_one_bright_moment_is_found(seed: int):
    """Its detector explains the light as well. But this says less."""
    flash = shown(0.0, extra=60.0, seed=seed)
    first, second = reasons(flash, [])
    assert (first.name, second.name) == ("one single moment", "one single detector")
    assert first.share > 0.7
    assert first.counts


def test_an_asteroid_in_the_bright_moment_says_more():
    flash = shown(0.0, extra=60.0)
    there = np.arange(60) == 7
    first = reasons(flash, [("a known asteroid that passes", "433 Eros", there)])[0]
    assert (first.name, first.about) == ("a known asteroid that passes", "433 Eros")


def test_one_detector_alone_is_found():
    body = shown(0.0, count=120, seed=2)
    light = body.light + 2.0 * (body.detectors == 2)
    first = reasons(replace(body, light=light), [])[0]
    assert (first.name, first.about) == ("one single detector", "detector 2")
    assert first.share > 0.7


def test_light_in_the_images_of_a_star_is_found():
    body = shown(0.0, count=120, seed=3)
    near = np.arange(120) < 30
    light = body.light + 4.0 * near
    found = reasons(
        replace(body, light=light),
        [
            ("the rest of a star beside the path", "magnitude 12", near),
            ("nothing", "", near & False),
        ],
    )
    assert found[0].name == "the rest of a star beside the path"
    assert found[0].counts
    assert "nothing" not in [reason.name for reason in found]


def test_without_any_other_image_nothing_is_explained():
    body = shown(1.0, count=12)
    share, error, brighter = body.without(np.ones(12, bool))
    assert share == 0
    assert math.isinf(error)
    assert brighter == 0
    assert body.part(np.zeros(12, bool)) == (0.0, 0.0)


def full() -> Evidence:
    """Return evidence with everything in it."""
    return evidence(
        look(1e-4),
        parts=(Row("detector 1", 4.2, 4.0, PICTURE, 60.0),),
        reasons=(
            Reason("one single moment", 0.92, 0.15, "4 images", 8.0),
            Reason("the rest of a star beside the path", 0.2, math.inf, "magnitude 12.1 <&"),
        ),
        skipped=("ZTF has no image of these nights",),
        fields=4,
        software={"python": "3.14"},
    )


def test_evidence_is_stored_completely():
    numbers = json.loads(json.dumps(full().numbers(), allow_nan=False))
    again = Evidence.of(numbers)
    assert numbers["answer"] == "no body"
    assert again.numbers() == full().numbers()
    assert again.reason == full().reason
    assert again.answer is Answer.NOTHING


@pytest.mark.parametrize(
    ("found", "words"),
    [
        (
            full(),
            (
                "ANSWER: no body",
                "one single moment (4 images). It explains 92 %",
                "over 10,000 times more",
            ),
        ),
        (evidence(look(1e-4)), ("ANSWER: no body", "adds up by chance")),
        (evidence(known="136199 Eris"), ("ANSWER: known. This is 136199 Eris.",)),
        (evidence(), ("ANSWER: undecided", "1 in 170", "next visit")),
        (
            evidence(look(1e4), look(1e4)),
            ("ANSWER: unexplained", "still a candidate", "now it is 99.9 %"),
        ),
        (evidence(look(1.1)), ("as usual for a body as for chance",)),
        (evidence(look(3.0, covered=0.4)), ("show 40 % of the places", "3 times more often")),
        (
            evidence(skipped=("the places need 9 fields, and 4 were loaded",), fields=4),
            ("--fields 16",),
        ),
        (
            evidence(skipped=("ZTF has no image of these nights that is public yet",)),
            ("become public",),
        ),
    ],
)
def test_the_answer_is_written_in_words(found: Evidence, words: tuple[str, ...]):
    written = text(found)
    for word in words:
        assert word in written
    assert "discover" not in written.lower()
    assert "nan" not in written


def test_the_drawing_shows_every_row():
    drawn = drawing(full())
    assert drawn.count("<image") == 2
    assert drawn.count("<circle") == 2
    assert "2.0 / 8.0 σ" in drawn
    assert "No body" in drawn
    assert "ZTF has no image" in drawn
    assert "<&" not in drawn
    height = float(re.findall(r"viewBox='0 0 960 ([\d.]+)'", drawn)[0])
    places = [float(y) for y in re.findall(r" y='([\d.]+)'", drawn)]
    assert max(places) < height


def test_a_reason_has_to_be_real_and_large_enough():
    assert Reason("one single moment", 0.2, 0.1, brighter=3.5).counts
    assert not Reason("one single moment", 0.4, 0.1, brighter=2.5).counts
    assert not Reason("one single moment", 0.05, 0.1, brighter=3.5).counts


def four_images(extra: float, seed: int = 0) -> Shown:
    """Return the light of a weak steady thing. Each moment has four images, one is brighter."""
    body = shown(0.85, count=64, seed=seed)
    light = body.light.copy()
    light[20:24] = np.minimum(light[20:24] + extra, 4)
    days = np.arange(64) // 4 / 10 + np.arange(64) % 4 / 1000
    return replace(body, light=light, days=days)


def test_all_images_of_a_moment_belong_together():
    """No image counts more than 4 σ, so an artefact only holds a fifth of the light."""
    first = reasons(four_images(50), [])[0]
    assert (first.name, first.about) == ("one single moment", "4 images")
    assert 0.1 < first.share < 0.35
    assert first.brighter > 4
    assert first.counts
    found = evidence(look(1e-4), reasons=(first,))
    told = " ".join(text(found).split())
    assert "Most likely: noise that adds up by chance. One single moment (4 images) has" in told
    assert f"has helped with {100 * first.share:.0f} % of the light." in told


def test_one_moment_that_holds_most_of_the_light_is_named():
    """Where few images show a place, nothing is brighter than the rest. Still it is one moment."""
    days = np.array([0, 0.001, 0.002, 3.0, 7.0])
    few = Shown(np.array([3.5, 3.4, 3.6, 1.2, 1.3]), np.ones(5), days, np.ones(5, int))
    (first,) = reasons(few, [])
    assert first.brighter < 3
    assert first.alone
    assert first.counts


def test_a_steady_body_needs_no_ordinary_reason():
    counted = [any(r.counts for r in reasons(four_images(0, seed), [])) for seed in range(60)]
    assert np.mean(counted) < 0.1


def test_reasons_that_explain_nothing_need_no_table():
    found = evidence(reasons=(Reason("one single moment", 0.01, 0.1),))
    assert "What ordinary reasons explain" not in text(found)
    assert "no reason for the light: one single moment." in text(found)


def test_long_notes_stay_inside_the_drawing():
    found = evidence(
        reasons=tuple(Reason(f"an ordinary reason, number {k}", 0, 0.1) for k in range(9))
    )
    drawn = drawing(found)
    lines = re.findall(r"<text[^>]*>([^<]*)</text>", drawn)
    assert all(len(line) <= 100 for line in [*lines, *text(found).splitlines()])
    for k in range(9):
        assert f"number {k}" in " ".join(lines)


def test_a_very_bright_signal_has_a_note():
    bright = " ".join(text(evidence(dimmed=60.2)).split())
    assert "every σ of SPHEREx on this page is 60 times smaller than with noise alone" in bright
    assert "noise alone" not in text(evidence())


def test_another_signal_than_in_the_search_has_a_note():
    signal = CANDIDATE.signal
    other = " ".join(text(evidence(again=signal - 1.3)).split())
    assert f"searched again with this version, show {signal - 1.3:.1f} σ." in other
    assert "searched again" not in text(evidence(again=signal + 0.3))


def test_a_small_picture_has_north_at_the_top_and_a_body_is_white():
    light = np.zeros((21, 21))
    light[-1, 0], light[0, 0] = 8, np.nan
    row = Row("SPHEREx, March 2026", 6.0, 8.0, light, 60.0, 3.0)
    drawn = drawing(evidence(Look("SPHEREx, in other visits", 30.0, 1.0, (row,))))

    (data,) = re.findall(r"data:image/png;base64,([^']+)'", drawn)
    shades = read_png(b64decode(data))

    assert shades[0, 0] == 255
    assert shades[-1, 0] == UNSEEN
    assert np.all(shades[:, 1:] == round(255 * 2 / 10))


def test_the_drawing_of_nothing_but_a_name():
    drawn = drawing(evidence(known="136199 Eris"))
    assert "Known. This is 136199 Eris." in drawn
    assert "<image" not in drawn
