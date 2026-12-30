import re
from dataclasses import replace

import numpy as np
import pytest
from test_spectrum import measured

from faintpath.apart import Measurements
from faintpath.disturbances import AFTERGLOW, CAUSES, COPY, NEIGHBOUR, TOO_BRIGHT, Cause
from faintpath.quality import (
    UNKNOWN,
    codes,
    disturbed,
    explained,
    refusal,
    too_bright,
    why_middle,
    why_too_bright,
)
from faintpath.spectrum import Spectrum


def touch(seen: Measurements, chosen: slice, cause: Cause, share: float = 0.3) -> Measurements:
    """Return measurements in which a cause has touched some images."""
    causes = seen.causes.copy()
    causes[chosen, CAUSES.index(cause)] = share
    return replace(seen, causes=causes)


def overfull(seen: Measurements, times: float) -> Measurements:
    """Return measurements of an object that fills its pixels this many times by half."""
    full = np.full(len(seen), times)
    blind = np.isinf(full)
    light = np.where(blind, np.nan, seen.light)
    seen = replace(seen, full=full, light=light, seen=np.where(blind, 0, 0.4))
    seen = replace(seen, least=np.where(blind, 123_456, 0))
    return touch(seen, slice(None), TOO_BRIGHT, 1)


@pytest.mark.parametrize("more", [0.0, 0.1])
def test_whether_a_cause_changes_the_light(more: float):
    good = measured(images=80)
    third = slice(None, None, 3)
    light = good.light.copy()
    light[third] *= 1 + more
    seen = touch(replace(good, light=light), third, AFTERGLOW)

    (found,) = disturbed(seen, Spectrum(seen))

    assert (found.cause, found.images, found.left_out) == (AFTERGLOW.name, 160, 0)
    assert found.difference == pytest.approx(more, abs=3 * found.error)
    assert 0.0005 < found.error < 0.01
    assert found.clear == (more > 0)
    text = "\n".join(explained([found], len(seen)))
    if more:
        assert f"clearly different in the images with this cause: {AFTERGLOW.name}." in text
        assert re.search(r"160 +0  \+\d+\.\d% ± \d\.\d%", text)
    else:
        assert "Nothing of this changes the light clearly." in text


def test_a_change_of_the_object_is_not_blamed_on_full_pixels():
    good = measured(images=80)
    light = good.light.copy()
    light[::3] *= 1.3
    seen = touch(replace(good, light=light), slice(None, None, 3), TOO_BRIGHT, 1)

    (found,) = disturbed(seen, Spectrum(seen))

    assert found.images == 160
    assert np.isnan(found.difference)
    assert not found.clear


def test_images_that_are_left_out_have_a_reason():
    good = measured(images=40)
    share = good.seen.copy()
    share[:5] = 0.2
    light = good.light.copy()
    light[100] *= 3
    seen = touch(replace(good, seen=share, light=light), slice(0, 4), NEIGHBOUR)
    seen = touch(seen, slice(0, 30), COPY, 0.1)

    found = {one.cause: one for one in disturbed(seen, Spectrum(seen))}

    # The largest share is the reason. All others are only named.
    assert list(found) == [COPY.name, NEIGHBOUR.name, UNKNOWN]
    assert (found[COPY.name].images, found[COPY.name].left_out) == (30, 1)
    assert (found[NEIGHBOUR.name].images, found[NEIGHBOUR.name].left_out) == (4, 4)
    assert (found[UNKNOWN].images, found[UNKNOWN].left_out) == (1, 1)
    assert np.isnan(found[NEIGHBOUR.name].difference)
    text = explained(list(found.values()), len(seen))
    assert text[0] == "What disturbed the images (6 of 240 are left out)"
    assert text[3].endswith("  –")


def test_nothing_is_disturbed():
    seen = measured(images=20)

    assert disturbed(seen, Spectrum(seen)) == []
    assert explained([], 120) == ["Nothing disturbed the 120 images at this place."]


def test_an_object_that_is_too_bright_everywhere():
    seen = overfull(measured(images=20, detectors=(1, 2)), np.inf)

    text = refusal("Test star", seen)

    assert text.startswith("Test star cannot be measured: no image shows it well.")
    assert "D1        0.75 to 1.10 µm      20  too bright, at least 120,000" in text
    assert "D2        1.11 to 1.63 µm      20  too bright, at least 120,000" in text
    assert "D3" not in text
    assert "Test star fills its middle pixels more than 6 times during one exposure." in text
    assert re.search(f"{TOO_BRIGHT.name} +40 +40  –", text)
    assert why_middle(seen) is None


def test_an_object_that_is_too_bright_for_some_images():
    seen = measured(images=20, detectors=(1,))
    part = overfull(seen, np.inf)[np.arange(5)]

    assert too_bright(seen, 1) is None
    assert too_bright(Measurements.joined([part, seen[np.arange(5, 20)]]), 1) is None


def test_only_the_middle_of_a_bright_object_is_right():
    one = why_middle(overfull(measured(images=10, detectors=(2,)), 5))
    six = why_middle(overfull(measured(images=10), 5))

    assert one is not None
    assert "In 10 images, only the pixels that stopped in time are used" in one
    assert one.endswith("has an error of 9 %.")
    assert six is not None
    assert six.endswith("has an error of 6 to 9 %.")
    assert why_middle(measured(images=10)) is None


def test_the_sentence_names_the_detectors():
    assert why_too_bright("Vega", [1, 3]).startswith("in detectors 1 and 3, Vega fills its middle")


def test_causes_as_codes():
    shares = np.zeros((2, len(CAUSES)))
    shares[0, CAUSES.index(TOO_BRIGHT)] = 1
    shares[0, CAUSES.index(AFTERGLOW)] = 0.5
    shares[1, CAUSES.index(COPY)] = 0.001

    assert codes(shares) == [f"{TOO_BRIGHT.code} {AFTERGLOW.code}", ""]
