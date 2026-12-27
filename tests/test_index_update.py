import os
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits
from conftest import Archive, fingerprint_of
from real_sky_maps import HEADERS, SKY_MAPS, beginning, name_of, sky_map

from faintpath import archive as module
from faintpath import cli, index_update
from faintpath.archive import ArchiveError, ImageEntry
from faintpath.focal_plane import CORNERS, directions
from faintpath.image_index import ImageList, code, list_path
from faintpath.index_update import (
    contents,
    current,
    fetch,
    find_images,
    outline,
    update,
)
from faintpath.square import SquareField

FIRST, SECOND, THIRD = SKY_MAPS
PLACE = SquareField(*sky_map(FIRST, 2).wcs.crval, 0)
"""Only detectors 2 and 5 of the first exposure see it."""


@pytest.fixture
def cloud(archive: Archive, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Archive:
    """Return a cloud copy with 18 images, a calibration file and a withdrawn release."""
    monkeypatch.setenv("FAINTPATH_DATA", str(tmp_path / "data"))
    for name in HEADERS:
        archive.files[f"/cloud/{name}"] = beginning(name)
    archive.files["/cloud/index.html"] = b"<html>"
    archive.files["/cloud/dr1/dark/dark.fits"] = b"dark"
    old = name_of(FIRST, 1).replace("dr1/", "qr2/").replace("_0140_", "_0999_")
    archive.files[f"/cloud/{old}"] = beginning(name_of(FIRST, 1))
    return archive


def same(one: ImageList, other: ImageList) -> None:
    """Fail if two lists do not say the same."""
    assert one.folders == other.folders
    np.testing.assert_array_equal(one.exposures, other.exposures)
    np.testing.assert_array_equal(one.strange, other.strange)


@pytest.mark.parametrize("name", HEADERS)
def test_the_beginning_of_an_image_tells_its_corners_and_time(cloud: Archive, name: str):
    exposure, detector = name.split("level2_")[1].split("_spx")[0].split("D")
    sky = sky_map(exposure, int(detector))

    found = outline(name)

    exact = directions(*sky.all_pix2world(CORNERS[:, 1], CORNERS[:, 0], 0))
    np.testing.assert_allclose(found.corners, exact, atol=1e-11)
    assert found.mjd == pytest.approx(HEADERS[name]["MJD-BEG"], abs=6e-7)
    assert len(cloud.requests) == 1, "one short request is enough"


@pytest.mark.usefixtures("cloud")
def test_a_list_can_be_made_from_nothing():
    found, report = update(None)

    assert (report.new, report.exchanged, report.withdrawn, report.different) == (18, 0, 0, 2)
    assert not report.problems()
    assert found.images == 18
    assert {e.name for e in found.entries(found.find(PLACE))} == {name_of(FIRST, d) for d in (2, 5)}
    again, nothing = update(found)
    assert (nothing.new, nothing.exchanged, nothing.withdrawn) == (0, 0, 0)
    same(again, found)


def test_an_update_finds_new_exchanged_and_withdrawn_images(cloud: Archive):
    later = {f"/cloud/{name_of(THIRD, d)}" for d in range(1, 7)}
    hidden = {path: cloud.files.pop(path) for path in later}
    old, _ = update(None)
    assert old.images == 12

    cloud.files |= hidden
    exchanged = name_of(FIRST, 2)
    moved = beginning(exchanged, CRVAL2=HEADERS[exchanged]["CRVAL2"] + 0.01)
    cloud.files[f"/cloud/{exchanged}"] = moved
    del cloud.files[f"/cloud/{name_of(SECOND, 5)}"]
    cloud.requests.clear()
    found, report = update(old)

    assert (report.new, report.exchanged, report.withdrawn) == (6, 1, 1)
    read = [path for path in cloud.requests if path.endswith(".fits")]
    assert len(read) == 6 + 6 + 5, "exposures without a change are not read again"
    same(found, update(None)[0])
    assert found.differences([(exchanged, fingerprint_of(beginning(exchanged)))]).exchanged


def test_all_images_of_an_exposure_can_disappear(cloud: Archive):
    old, _ = update(None)
    for detector in range(1, 7):
        del cloud.files[f"/cloud/{name_of(SECOND, detector)}"]

    with pytest.raises(ArchiveError, match="only 12 of 18"):
        update(old)
    found, report = update(old, allow_loss=True)

    assert (report.withdrawn, found.images, len(found)) == (6, 12, 2)
    same(found, update(None)[0])


def test_the_newest_version_of_an_image_counts(cloud: Archive):
    name = name_of(FIRST, 2)
    version = name.split("/")[3]
    kind, *numbers = version.split("-")
    newer = name.replace(version, f"{kind}-{numbers[0]}-2027-001")
    older = name.replace(version, f"{kind}-{numbers[0]}-2025-001")
    retry = name.replace(version, f"{kind}_retry-{'-'.join(numbers)}")
    for other in (older, retry):
        cloud.files[f"/cloud/{other}"] = beginning(name)
    listed, _ = update(None)
    assert listed.entries(listed.find(PLACE))[0].name == retry

    cloud.files[f"/cloud/{newer}"] = beginning(name)
    found, report = update(listed)

    assert (report.new, report.exchanged) == (0, 1)
    assert found.entries(found.find(PLACE))[0].name == newer
    assert found.differences([(name, "")]).replaced == [name]


@pytest.mark.parametrize(
    "change",
    [
        {"CTYPE1": "RA---TAN"},
        {"CRVAL1": "?"},
        {"CRVAL2": "nan"},
        {"LONPOLE": 90.0},
        {"XTENSION": "BINTABLE"},
    ],
)
def test_an_image_that_cannot_be_understood_is_left_out_and_reported(
    cloud: Archive, change: dict[str, object]
):
    name = name_of(FIRST, 2)
    cloud.files[f"/cloud/{name}"] = beginning(name, **change)

    found, report = update(None)

    assert found.images == 17
    assert list(report.unreadable) == [name]
    assert name in report.problems()[0]


def test_an_image_that_could_not_be_read_is_tried_again(cloud: Archive):
    cloud.fault = lambda path, _: "404" if f"{FIRST}D" in path else ""
    old, report = update(None)
    assert (old.images, len(old), len(report.unreadable)) == (12, 2, 6)

    cloud.fault = lambda *_: ""
    found, report = update(old)

    assert (found.images, report.new, len(report.unreadable)) == (18, 6, 0)
    same(found, update(None)[0])


def test_unknown_files_and_new_releases_are_reported(cloud: Archive):
    name = name_of(FIRST, 1)
    cloud.files[f"/cloud/{name}.txt"] = b"what is this?"
    cloud.files[f"/cloud/qr4/level2/{name.split('level2/')[1]}"] = beginning(name)

    found, report = update(None)

    assert found.images == 18
    assert report.problems() == [
        f"file with an unknown name: {name}.txt",
        "there is a new data release: qr4",
    ]


def test_many_images_beside_the_map_are_reported():
    report = index_update.Report(new=1000, different=101)
    assert "do not fit to the map" in report.problems()[0]
    assert not index_update.Report(new=1000, different=100).problems()


@pytest.mark.parametrize("fault", ["404", "forgets one"])
def test_an_incomplete_list_of_the_cloud_copy_is_an_error(cloud: Archive, fault: str):
    cloud.fault = lambda path, _: fault if "level2" in path and path.endswith("delimiter=") else ""

    with pytest.raises(ArchiveError, match=r"does not list|not complete"):
        contents(index_update.Report())


def test_an_empty_cloud_copy_is_an_error(cloud: Archive):
    cloud.files = {"/cloud/index.html": b"<html>"}

    with pytest.raises(ArchiveError, match="no images"):
        update(None)


def dated(listed: ImageList, days: float) -> ImageList:
    """Return the same list with a date in the past."""
    date = (datetime.now(UTC) - timedelta(days=days)).isoformat(timespec="seconds")[:19]
    return ImageList(date, listed.folders, listed.exposures, listed.strange)


def publish(cloud: Archive, listed: ImageList, folder: Path) -> None:
    """Put a list where all users fetch it."""
    listed.save(folder / "published.fits.gz")
    cloud.files["/images.fits.gz"] = (folder / "published.fits.gz").read_bytes()


def test_the_list_is_fetched_when_it_is_missing_or_old(cloud: Archive, tmp_path: Path):
    whole, _ = update(None)
    newer = dated(whole, 1)
    publish(cloud, newer, tmp_path)
    cloud.requests.clear()

    assert len(find_images(PLACE)) == 2
    assert len(find_images(PLACE, detectors=[3])) == 0
    assert cloud.requests == ["/images.fits.gz"], "the second question needs no internet"

    dated(whole, 20).save(list_path())
    long_ago = datetime.now(UTC).timestamp() - 2 * 86400
    os.utime(list_path(), (long_ago, long_ago))
    renewed = current()
    assert renewed
    assert renewed.date == newer.date


def test_an_old_list_is_used_if_there_is_no_newer_one(cloud: Archive):
    whole, _ = update(None)
    dated(whole, 20).save(list_path())
    long_ago = datetime.now(UTC).timestamp() - 2 * 86400
    os.utime(list_path(), (long_ago, long_ago))
    cloud.requests.clear()
    said = []

    assert len(find_images(PLACE, say=said.append)) == 2
    assert said[0].startswith(f"The list of images is from {dated(whole, 20).date[:10]}. No newer")
    assert len(find_images(PLACE, say=said.append)) == 2
    assert len(cloud.requests) == 1, "it does not ask again on the same day"


def test_nasas_search_is_asked_if_there_is_no_list(cloud: Archive, monkeypatch: pytest.MonkeyPatch):
    entries = [ImageEntry(60000.0, 1, "from the search")]
    asked = {}
    monkeypatch.setattr(module, "find_images", lambda *a, **k: asked.update(k, field=a) or entries)
    said = []

    assert find_images(PLACE, first=59000, say=said.append) == entries

    assert asked == {
        "field": (PLACE,),
        "detectors": (1, 2, 3, 4, 5, 6),
        "first": 59000,
        "last": None,
    }
    assert "cannot be fetched" in said[0]
    assert "NASA's image search instead" in said[1]
    assert not list(list_path().parent.iterdir()) if list_path().parent.exists() else cloud


def test_a_folder_that_cannot_be_written_stops_nothing(
    cloud: Archive, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    whole, _ = update(None)
    publish(cloud, whole, tmp_path)
    (tmp_path / "data").write_text("a file where the folder should be")
    monkeypatch.setattr(module, "find_images", lambda *_, **__: [])

    assert find_images(PLACE) == []


def test_a_damaged_list_is_replaced(cloud: Archive, tmp_path: Path):
    whole, _ = update(None)
    publish(cloud, dated(whole, 1), tmp_path)
    list_path().parent.mkdir(parents=True)
    list_path().write_bytes(b"damaged")
    said = []

    assert current(said.append)
    assert "cannot be read" in said[0]
    assert ImageList.read(list_path()).images == 18


def test_a_damaged_or_older_published_list_replaces_nothing(cloud: Archive, tmp_path: Path):
    whole, _ = update(None)
    mine = dated(whole, 1)
    mine.save(list_path())

    publish(cloud, dated(whole, 9), tmp_path)
    assert fetch(mine) is mine
    cloud.files["/images.fits.gz"] = b"damaged"
    with pytest.raises(ArchiveError):
        fetch(mine)

    assert ImageList.read(list_path()).date == mine.date
    assert [path.name for path in list_path().parent.iterdir()] == ["images.fits.gz"]


def test_command_shows_and_renews_the_list(
    cloud: Archive, tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    assert cli.main(["index"]) == 1, "there is no list yet"
    assert cli.main(["index", "update"]) == 1
    assert cli.main(["index", "update", "--from-nasa"]) == 0
    assert "18 new images, 0 exchanged, 0 withdrawn." in capsys.readouterr().out

    publish(cloud, dated(ImageList.read(list_path()), -1), tmp_path)
    assert cli.main(["index", "update"]) == 0
    assert cli.main(["index"]) == 0
    shown = capsys.readouterr().out
    assert "18 images of 3 exposures" in shown
    assert "qr3: 6 images, 2026-09-16 to 2026-09-16" in shown

    for k in range(25):
        cloud.files[f"/cloud/{name_of(FIRST, 1)}.{k:02d}"] = b"?"
    assert cli.main(["index", "update", "--from-nasa"]) == 3
    shown = capsys.readouterr().out
    assert "Somebody should look at this" in shown
    assert "and 5 more" in shown

    cloud.fault = lambda *_: "404"
    assert cli.main(["index", "update", "--from-nasa"]) == 1


@pytest.mark.usefixtures("cloud")
def test_command_finds_outdated_results(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    names = [name_of(FIRST, d) for d in (1, 2, 3)]
    versions = [fingerprint_of(beginning(name)) for name in names]
    file = tmp_path / "field.fits"

    def store(names: list[str], versions: list[str] | None, date: str = "2026-01-01") -> None:
        columns = [fits.Column("NAME", "A160", array=names)]
        if versions:
            columns.append(fits.Column("VERSION", "A48", array=versions))
        first = fits.PrimaryHDU(header=fits.Header({"DATE": date}))
        table = fits.BinTableHDU.from_columns(columns, name="LIST")
        fits.HDUList([first, table]).writeto(file, overwrite=True)

    store(names, versions)
    assert cli.main(["index", "check", str(file)]) == 1, "there is no list yet"
    cli.main(["index", "update", "--from-nasa"])
    capsys.readouterr()

    assert cli.main(["index", "check", str(file)]) == 0
    assert "All 3 images are still the same" in capsys.readouterr().out
    store(names, None, date="2100-01-01")
    assert cli.main(["index", "check", str(file)]) == 0
    assert "before this file was stored" in capsys.readouterr().err

    store(names, [versions[0], "older", versions[2]])
    assert cli.main(["index", "check", str(file)]) == 1
    shown = capsys.readouterr().out
    assert f"under the same name:\n  {names[1]}\n" in shown
    assert "1 of 3 images have changed" in shown

    file.write_bytes(b"something else")
    assert cli.main(["index", "check", str(file)]) == 2


def test_codes_of_different_versions_differ():
    assert len({code(str(k)) for k in range(1000)}) == 1000
    assert code('"abc"') == code("abc")
    assert -(2**31) <= code("abc") < 2**31
