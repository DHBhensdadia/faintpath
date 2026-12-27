import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from faintpath import storage


@pytest.fixture
def full(kept: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Path]:
    """Store pieces of three fields and the stars of two cells, 100 bytes each."""
    monkeypatch.setattr(storage, "FREE", 0)
    places = {
        "old": "pieces/old",
        "stars": "gaia/DR4/20/8-1.npz",
        "middle": "pieces/middle",
        "other stars": "gaia/DR3/18/8-2.npz",
        "new": "pieces/new",
    }
    found = {}
    for k, (name, place) in enumerate(places.items()):
        path = kept / place
        files = [path] if path.suffix else [path / "a.npz", path / "b.npz"]
        for file in files:
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_bytes(b"x" * (100 // len(files)))
        os.utime(path, (1000 + k, 1000 + k))
        found[name] = path
    for other in ("results/faintpath-1.zip", "calibration/1.fits", "orion/1.npz", "pace.json"):
        path = kept / other
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(b"x" * 1000)
        os.utime(path, (1, 1))
        found[other] = path
    return found


def left(full: dict[str, Path]) -> set[str]:
    return {name for name, path in full.items() if path.exists()}


def test_the_longest_unused_goes_first(full: dict[str, Path], monkeypatch: pytest.MonkeyPatch):
    everything = left(full)
    assert storage.clean() == 0
    assert left(full) == everything
    monkeypatch.setattr(storage, "LIMIT", 300)
    storage.used(full["stars"])

    assert storage.clean() == 200

    assert everything - left(full) == {"old", "middle"}


def test_less_is_kept_on_a_full_disk(full: dict[str, Path], monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(storage, "FREE", 1000)
    monkeypatch.setattr("faintpath.storage.shutil.disk_usage", lambda _: SimpleNamespace(free=750))

    assert storage.clean() == 300  # 500 are stored, and 750 + 250 are free afterwards

    assert {"new", "other stars", "results/faintpath-1.zip"} <= left(full)
    assert not {"old", "stars", "middle"} & left(full)


def test_nothing_else_is_ever_deleted(full: dict[str, Path], monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(storage, "LIMIT", 0)

    storage.clean()

    assert left(full) == {
        "results/faintpath-1.zip",
        "calibration/1.fits",
        "orion/1.npz",
        "pace.json",
    }


def test_a_link_is_removed_and_not_what_it_points_to(
    full: dict[str, Path], kept: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    mine = tmp_path / "mine"
    mine.mkdir()
    (mine / "precious").write_bytes(b"x" * 100)
    (kept / "pieces" / "link").symlink_to(mine)
    monkeypatch.setattr(storage, "LIMIT", 0)

    storage.clean()

    assert (mine / "precious").exists()
    assert not full["old"].exists()


def test_an_empty_folder_is_no_problem(kept: Path):
    assert storage.clean() == 0
    storage.used(kept / "missing")
