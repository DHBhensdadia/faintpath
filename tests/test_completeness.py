import numpy as np
import pytest

from faintpath.completeness import Curve, fit_curve, resample

TRUE = Curve(middle=19.4, noise=0.18, scatter=0.15, highest=0.92, chance=0.03)


def objects(count: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    magnitude = rng.uniform(17, 21.5, count)
    found = rng.random(count) < TRUE.share(magnitude)
    return magnitude, found | (rng.random(count) < TRUE.chance)


def test_known_curve_is_recovered():
    curve = fit_curve(*objects(20_000, seed=1))

    assert curve.middle == pytest.approx(TRUE.middle, abs=0.03)
    assert curve.magnitude(0.8) == pytest.approx(TRUE.magnitude(0.8), abs=0.03)
    assert curve.highest == pytest.approx(TRUE.highest, abs=0.01)
    assert curve.chance == pytest.approx(TRUE.chance, abs=0.01)


def test_start_near_the_answer_gives_the_same_curve():
    magnitude, found = objects(1500, seed=2)

    curve = fit_curve(magnitude, found)
    faster = fit_curve(magnitude, found, start=curve)

    assert faster.middle == pytest.approx(curve.middle, abs=0.005)


@pytest.mark.parametrize("share", [0.46, 0.5, 0.8, 0.91])
def test_magnitude_belongs_to_the_share_that_is_really_found(share: float):
    assert TRUE.share(TRUE.magnitude(share)) == pytest.approx(share)


def test_share_that_is_never_reached_has_no_magnitude():
    assert TRUE.magnitude(0.5) < TRUE.middle
    assert np.isnan(TRUE.magnitude(0.95))


def test_all_found_is_no_curve():
    with pytest.raises(ValueError, match="missed"):
        fit_curve(np.array([18.0, 19.0]), np.array([True, True]))


def test_resampling_draws_whole_trials_and_repeats_exactly():
    first = resample(lambda chosen: chosen.tolist(), count=7, repeats=3, seed=4)

    assert first == resample(lambda chosen: chosen.tolist(), count=7, repeats=3, seed=4)
    assert all(len(chosen) == 7 and max(chosen) < 7 for chosen in first)
