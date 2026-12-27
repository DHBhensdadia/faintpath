from collections.abc import Callable
from functools import partial
from pathlib import Path

import numpy as np
import pytest
from artificial_sky import FIELD, PIXEL, TIMES, Sky, moving, name_of, offer, place
from astropy.io import fits
from astropy.wcs import WCS
from conftest import DEC, RA

from faintpath import options, study
from faintpath import sky as module
from faintpath.archive import ArchiveError, ImageEntry
from faintpath.cli import main
from faintpath.fixedsky import SkyPicture

pytestmark = pytest.mark.usefixtures("artificial")

SKY = Sky.random(50, brightest=10)
COMMAND = ["sky", str(RA), str(DEC), "--size", str(FIELD.size / 60)]


@pytest.fixture
def archive(monkeypatch: pytest.MonkeyPatch) -> Callable[..., None]:
    """Return a function that decides which images exist."""
    return partial(offer, monkeypatch, SKY)


def test_stars_disappear(archive, tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    archive(SKY.images())
    picture, file = tmp_path / "sky.png", tmp_path / "sky.fits"

    code = main([*COMMAND, "--visit", "1", "--picture", str(picture), "--save", str(file)])

    text = capsys.readouterr().out
    assert code == 0
    assert "Visit 1 of 2: 2023-02-21 to 2023-02-28, 8 of 22 images" in text
    row = text.splitlines()[3].split()
    assert row[:3] == ["1", "22", "48"]  # two stars are too far outside
    assert 0.93 < float(row[5]) < 1.01
    assert row[7] == "0.00"
    assert 1 < float(row[9]) < 20  # the surroundings of the brightest stars
    assert "A faint planet loses" in text
    assert picture.stat().st_size > 1000
    with fits.open(file) as layers:
        assert [layer.name for layer in layers[1:]] == ["BEFORE", "AFTER", "NOISE", "WEAKER"]
        before, after, noise, weaker = (layer.data for layer in layers[1:])
        assert layers["WEAKER"].header["BUNIT"] == "mag"
        wcs = WCS(layers["BEFORE"].header)
        assert layers["BEFORE"].header["BUNIT"] == "uJy"
    assert np.nanmax(before / noise) > 200
    assert np.nanmax(np.abs(after / noise)) < 5
    np.testing.assert_allclose(weaker, 2.5 * np.log10(noise / np.min(noise)), atol=0.1)
    assert np.median(weaker) == pytest.approx(0.03, abs=0.05)
    # The brightest star inside the field is where the file says it is.
    north, west = (np.abs(offset) / PIXEL for offset in FIELD.offsets(SKY.ra, SKY.dec))
    inside = np.flatnonzero(np.maximum(north, west) < 18)
    row, column = np.unravel_index(np.nanargmax(before), before.shape)
    x, y = wcs.all_world2pix(SKY.ra[inside[0]], SKY.dec[inside[0]], 0)
    assert (x, y) == pytest.approx((column, row), abs=0.8)


def test_the_light_of_a_point_has_the_right_size():
    pieces = moving(Sky.empty().images(), lambda _: place(2, 3), 0.5)
    fixed = module.FixedSky.fit(
        FIELD, pieces, {p.exposure.name for p in pieces[:8]}, SKY.stars()[:0]
    )

    (picture,) = fixed.pictures()

    expected = 0.5 * PIXEL**2 * 23.504  # 1 MJy/sr is 23.504 µJy on a square arcsecond
    assert picture.before[44, 46] == pytest.approx(expected, rel=0.05)


def picture(noise: np.ndarray, quiet: float) -> SkyPicture:
    return SkyPicture(1, noise, noise, noise, quiet)


def test_places_where_the_search_is_weaker():
    good, bad, unseen = 1.0, 10 ** (0.4 * 1.5), np.nan
    first = picture(np.array([[good, bad, bad, unseen]]), quiet=1.0)
    second = picture(np.array([[good, good, unseen, unseen]]), quiet=1.0)

    alone, together = module.weaker([first]), module.weaker([first, second])

    np.testing.assert_allclose(alone, [[0, 1.5, 1.5, np.inf]], atol=1e-9)
    # Half of the light is lost, so the noise is 1.41 times higher. This costs 0.376 mag.
    lost = 1.25 * np.log10(2 / (1 + 10**-1.2))
    np.testing.assert_allclose(together, [[0, lost, 1.5 + 0.376, np.inf]], atol=1e-3)
    assert [module.share(np.arange(1000) < k) for k in (0, 4, 123)] == ["0 %", "0.4 %", "12 %"]


def test_the_noise_without_stars():
    pieces = SKY.images()
    fixed = module.FixedSky.fit(FIELD, pieces, {p.exposure.name for p in pieces[:8]}, SKY.stars())
    empty = Sky.empty()
    pieces = empty.images()
    alone = module.FixedSky.fit(FIELD, pieces, {p.exposure.name for p in pieces[:8]}, empty.stars())

    (stars,), (nothing,) = fixed.pictures(), alone.pictures()

    assert stars.quiet == pytest.approx(nothing.quiet, rel=0.01)
    assert np.median(nothing.noise) == pytest.approx(nothing.quiet, rel=0.03)


def test_a_slow_planet_loses_some_light():
    pieces = SKY.images()
    searched = {p.exposure.name for p in pieces[:8]}
    fixed = module.FixedSky.fit(FIELD, pieces, searched, SKY.stars())

    kept = module.kept_light(fixed, FIELD, [p.exposure for p in pieces[:8]])

    assert len(kept) == module.PLANETS
    assert 0.6 < np.median(kept) < 1
    assert max(kept) < 1.05


def test_the_visit_with_the_most_images_is_chosen(archive, capsys: pytest.CaptureFixture[str]):
    archive(SKY.images(TIMES[:6] + TIMES[8:]))

    assert main(COMMAND) == 0
    assert "Visit 2 of 2" in capsys.readouterr().out


def test_only_as_many_images_as_fit_into_memory(
    archive, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
):
    archive(SKY.images())
    monkeypatch.setattr(study, "MOST_IMAGES", (5, 10))

    assert main([*COMMAND, "--visit", "1"]) == 0

    told = capsys.readouterr()
    assert "8 of 22 images" in told.out
    assert "5 of this visit and 10 others are used" in told.err
    assert told.out.splitlines()[3].split()[1] == "15"


def test_images_are_taken_evenly(monkeypatch: pytest.MonkeyPatch):
    entries = [ImageEntry(float(k), 1 + k % 2, str(k)) for k in range(40)]
    monkeypatch.setattr(study, "MOST_IMAGES", (3, 4))

    used = study.spread(entries, np.arange(10, 20))

    assert used == [0, 1, 10, 11, 14, 15, 18, 19, 20, 21, 28, 29, 38, 39]
    assert study.spread(entries[:6], np.arange(3)) == [0, 1, 2, 3, 4, 5]


def test_groups_have_every_image_once_and_cover_the_whole_visit(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(study, "MOST_IMAGES", (3, 4))
    entries = [ImageEntry(60000 + k, 1 + (k % 4 == 0), str(k)) for k in range(24)]
    visit = np.arange(4, 24)

    groups = study.in_groups(entries, visit)

    assert len(groups) == 5  # 15 images of detector 1, at most 3 in each group
    assert sorted(np.concatenate(groups)) == visit.tolist()
    for group in groups:
        assert [entries[k].detector for k in group].count(1) == 3
        assert np.ptp(group) > 10
    assert len(study.in_groups(entries, visit[:4])) == 1


def test_a_place_that_cannot_be_explained_is_named(
    archive, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
):
    archive(SKY.images())
    monkeypatch.setattr(module, "beyond", lambda _: 12.3)

    assert main(COMMAND) == 0

    text = capsys.readouterr().out
    assert "Detector 1 does not work well here" in text
    assert "12.30 %" in text
    assert "loses" not in text


def test_problems_are_explained(archive, capsys: pytest.CaptureFixture[str], monkeypatch):
    archive([])
    assert main(COMMAND) == 0
    assert "No image shows this place." in capsys.readouterr().out

    archive(SKY.images(TIMES[:8]))
    assert main(COMMAND) == 1
    assert "only known after a second one" in capsys.readouterr().err

    archive(SKY.images(TIMES[6:]))
    assert main([*COMMAND, "--visit", "3"]) == 2
    assert "There are 2 visits." in capsys.readouterr().err

    archive(SKY.images(TIMES[6:10]))
    assert main([*COMMAND, "--visit", "1"]) == 1
    assert "too few images of other visits" in capsys.readouterr().err

    def broken(*_: object, **__: object) -> None:
        raise ArchiveError("the server does not answer")

    monkeypatch.setattr(options, "find_images", broken)
    assert main(COMMAND) == 1
    assert "the server does not answer" in capsys.readouterr().err


def test_missing_images_and_detectors_are_named(archive, capsys: pytest.CaptureFixture[str]):
    lost = name_of(TIMES[12])
    archive(SKY.images(), failed={lost: "no answer"})

    assert main(COMMAND) == 1
    assert f"not loaded: {lost}: no answer" in capsys.readouterr().err


def test_older_stars_are_mentioned(
    archive, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
):
    archive(SKY.images())
    assert main(COMMAND) == 0
    assert "Gaia DR3" not in capsys.readouterr().err

    monkeypatch.setattr(study, "field_stars", lambda *_: (SKY.stars(), {"DR3", "DR4"}))
    assert main(COMMAND) == 0
    assert "some stars are from the older Gaia DR3" in capsys.readouterr().err


def test_large_fields_are_refused(capsys: pytest.CaptureFixture[str]):
    with pytest.raises(SystemExit):
        main(["sky", "10", "10", "--size", "20"])
    assert "20 is not between 1 and 15" in capsys.readouterr().err
