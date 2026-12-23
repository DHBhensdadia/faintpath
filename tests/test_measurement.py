from dataclasses import replace

import pytest

from faintpath.measurement import Measurement, Origin, Recipe

DEPTH = Measurement(
    value=19.8,
    lower=0.03,
    upper=0.03,
    unit="mag",
    origin=Origin.MEASURED,
    recipe="0123456789ab",
)


@pytest.mark.parametrize("missing", ["value", "lower", "upper", "unit", "origin", "recipe"])
def test_nothing_can_be_left_out(missing: str):
    parts = {
        name: getattr(DEPTH, name)
        for name in ("value", "lower", "upper", "unit", "origin", "recipe")
    }
    del parts[missing]

    with pytest.raises(TypeError, match=missing):
        Measurement(**parts)


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ({"value": float("nan")}, "needs a value"),
        ({"lower": -0.1}, "uncertainty"),
        ({"upper": float("nan")}, "uncertainty"),
        ({"lower": 0, "upper": 0}, "without any uncertainty"),
        ({"lower": 0, "upper": 0, "origin": "measured"}, "without any uncertainty"),
        ({"unit": "brightnesses"}, "not a valid unit"),
        ({"origin": "guessed"}, "not a valid Origin"),
        ({"recipe": " "}, "recipe"),
    ],
)
def test_misleading_numbers_are_refused(change: dict, reason: str):
    with pytest.raises(ValueError, match=reason):
        replace(DEPTH, **change)


@pytest.mark.parametrize(
    ("value", "lower", "upper", "text"),
    [
        (19.8, 0.03, 0.03, "19.80 ± 0.03 mag"),
        (19.8, 0.013, 0.013, "19.800 ± 0.013 mag"),
        (19.812, 0.06, 0.09, "19.81 (+0.09 −0.06) mag"),
        (19.8, float("inf"), 0.2, "19.8 (+0.2 −inf) mag"),
        (250.0, 30, 30, "250 ± 30 mag"),
    ],
)
def test_text_shows_only_meaningful_digits(value: float, lower: float, upper: float, text: str):
    assert str(replace(DEPTH, value=value, lower=lower, upper=upper)) == text


def test_same_recipe_has_the_same_code():
    first = Recipe.now("bench", {"planets": 10, "empty": 5}, {"a.fits": "1"})
    again = Recipe.now("bench", {"empty": 5, "planets": 10}, {"a.fits": "1"})
    other_data = Recipe.now("bench", {"planets": 10, "empty": 5}, {"a.fits": "2"})

    assert first.code == again.code
    assert first.code != other_data.code
