import numpy as np
import pytest

from faintpath.visits import days, visits


def test_a_long_break_begins_a_new_visit():
    times = [100, 101, 125, 290, 291, 500]

    parts = [part.tolist() for part in visits(times)]

    assert parts == [[0, 1, 2], [3, 4], [5]]
    assert len(visits([100, 101, 135])) == 2
    assert len(visits([100, 101, 130])) == 1
    assert visits([]) == []


def test_a_place_that_is_always_seen_is_cut_into_parts():
    times = np.arange(0, 100, 0.5)

    parts = visits(times, longest=40)

    assert len(parts) == 3
    assert np.concatenate(parts).tolist() == list(range(200))
    assert max(np.ptp(times[part]) for part in parts) <= 40
    assert [len(part) for part in parts] == pytest.approx([67, 67, 67], abs=1)
    assert len(visits([5, 5], longest=40)) == 1


def test_days_are_readable():
    assert days(60000.2, 60012.9) == "2023-02-25 to 2023-03-09"
