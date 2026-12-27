from pathlib import Path

import pytest

from faintpath import pace
from faintpath.pace import USUAL, Progress, in_words, megabytes, predicted, remember


def test_predictions_follow_this_computer():
    assert predicted("loading", 100) == 100 * USUAL["loading"]
    for _ in range(3):
        remember("loading", 50, 100)  # two seconds for each megabyte
    assert predicted("loading", 10) == 20
    assert predicted("search", 10) == 10 * USUAL["search"], "each step has its own pace"

    for _ in range(pace.KEPT):
        remember("loading", 50, 50)
    assert predicted("loading", 10) == 10, "old runs are forgotten"


def test_one_strange_run_does_not_count():
    for seconds in (10, 10, 10, 9000):
        remember("search", 10, seconds)
    assert predicted("search", 1) == 1


def test_larger_fields_and_more_images_take_longer():
    assert megabytes(100, 0) < megabytes(100, 600) < megabytes(200, 600) < 2 * megabytes(100, 600)


def test_the_time_that_is_left(paces: Path, monkeypatch: pytest.MonkeyPatch):
    clock, said = [100.0], []
    monkeypatch.setattr(pace.time, "monotonic", lambda: clock[0])
    progress = Progress(200, 480, lambda text, **_: said.append(text))
    assert said == ["Loading 200 images. This takes about 1 min."]  # 420 MB with 5 MB in a second
    assert progress.left(0) < progress.expected

    # In truth the line is ten times slower. After 40 images and the halves of 32 others:
    clock[0] += 10 * predicted("loading", megabytes(56, 480))
    rest = 10 * predicted("loading", megabytes(200, 480) - megabytes(56, 480))
    assert 0.75 * rest < progress.left(40) < rest
    progress(40)
    assert "40 of 200, " in said[-1]
    assert not paces.exists(), "only finished runs are remembered"
    clock[0] = 100.0 + 10 * progress.expected
    progress(200)
    assert "left" not in said[-2]
    assert paces.exists()


def test_nothing_is_not_remembered(paces: Path):
    remember("loading", 0, 5)
    remember("loading", 5, 0)
    assert not paces.exists()


@pytest.mark.parametrize("text", ["", "[]", '{"loading": 5}', '{"loading": ["x"]}', "{"])
def test_a_damaged_file_does_no_harm(paces: Path, text: str):
    paces.write_text(text)
    assert predicted("loading", 1) == USUAL["loading"]
    remember("loading", 1, 7)
    remember("loading", 1, 7)
    assert predicted("loading", 1) == 7


def test_a_place_that_cannot_be_written_does_no_harm(paces: Path, monkeypatch: pytest.MonkeyPatch):
    paces.write_text("")
    monkeypatch.setattr(pace, "_path", lambda: paces / "pace.json")
    remember("loading", 1, 7)
    assert predicted("loading", 1) == USUAL["loading"]


def test_durations_in_words():
    assert [in_words(s) for s in (0.4, 12, 49, 70, 200, 1500)] == [
        *("5 s", "15 s", "50 s", "1 min", "3 min", "25 min")
    ]
