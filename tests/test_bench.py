import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pytest
from artificial_sky import Sky

from faintpath import cli
from faintpath.archive import ArchiveError
from faintpath.baseline import Baseline
from faintpath.bench import command, fields, scores
from faintpath.bench.fields import (
    FIELD_SIZE,
    MARGIN,
    FieldPlan,
    download,
    fetch_field,
    field_names,
    fingerprint,
    load_field,
)
from faintpath.bench.run import Size, Trials, examine, hide, place_of
from faintpath.bench.scores import (
    Answers,
    FieldResult,
    comparison_table,
    difference,
    load,
    save,
    score_table,
    verdict,
)
from faintpath.engine import Candidate, Search
from faintpath.exposure import Exposure
from faintpath.measurement import Measurement, Recipe
from faintpath.reader import read_piece
from faintpath.square import SquareField

type MakePlan = Callable[..., FieldPlan]
SMALL = Size(empty=8, planets=60)


@dataclass(frozen=True)
class EveryThirdLost:
    search: Search

    def __call__(self, searched: Sequence[Exposure]) -> list[Candidate]:
        return self.search([e for k, e in enumerate(searched) if k % 3])


@dataclass(frozen=True)
class Careless:
    """The baseline engine, but it ignores every third image."""

    name: str = "careless"

    def prepare(
        self, field: SquareField, searched: Sequence[Exposure], others: Sequence[Exposure]
    ) -> Search:
        return EveryThirdLost(Baseline().prepare(field, searched, others))


def invented(shift: float = 0.0, noise: float = 0.0, field: str = "a") -> FieldResult:
    """Return the result of an engine whose true depth is 19.5 plus a shift."""
    rng = np.random.default_rng(5)
    magnitude = rng.uniform(17, 21.5, (300, 5))
    signal = 5 * 10 ** (-0.4 * (magnitude - 19.5 - shift)) + rng.normal(0, 0.7, (300, 5))
    signal += noise * np.random.default_rng(6).normal(0, 1, (300, 5))
    empty = 5 - 0.3 + 0.2 * rng.gumbel(size=200)
    answers = Answers(magnitude, np.maximum(signal, 0))
    recipe = Recipe("bench", {"shift": shift}, {}, {})
    both = {"any-orbit": answers, "near-circular": answers}
    return FieldResult("invented", field, empty, both, (), {"Eris": (11.7, 2.3)}, recipe)


@pytest.fixture(autouse=True)
def few_repeats(monkeypatch: pytest.MonkeyPatch):
    """Save time. Tests of the uncertainty itself use the real number."""
    monkeypatch.setattr(scores, "REPEATS", 20)


def depth_of(result: FieldResult) -> Measurement:
    depth = result.depth("any-orbit")
    assert depth is not None
    return depth


def test_every_field_that_comes_with_faintpath_is_complete():
    names, locked = field_names(), field_names(locked=True)

    assert (len(names), len(locked)) == (6, 6)
    assert {FieldPlan.read(n).sky for n in names} == {FieldPlan.read(n).sky for n in locked}
    for plan in map(FieldPlan.read, names + locked):
        assert len(plan.images) > 100
        assert all(len(code) == 16 for code in plan.images.values())


def test_changed_image_is_noticed(plan: MakePlan):
    definition = plan()
    fetch_field(definition)
    name = next(iter(definition.images))

    with pytest.raises(ArchiveError, match=f"1 images .* {name}"):
        fetch_field(replace(definition, images={**definition.images, name: "0" * 16}))


def test_exchanged_image_is_never_scored(plan: MakePlan, tmp_path: Path):
    definition = plan()
    first, second, *_ = sorted((tmp_path / "data" / "artificial").iterdir())
    second.replace(first)
    first.with_name(second.name).write_bytes(first.read_bytes())

    with pytest.raises(ArchiveError, match="not the ones the field was defined with"):
        load_field(definition)


def test_missing_images_are_explained(plan: MakePlan, tmp_path: Path):
    definition = plan()
    next((tmp_path / "data" / "artificial").iterdir()).unlink()

    with pytest.raises(FileNotFoundError, match="faintpath bench fetch"):
        load_field(definition)


def test_download_keeps_only_images_that_show_the_field(
    photos: list[Exposure], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    by_name = {p.name: p for p in photos[:3]}
    monkeypatch.setattr(fields, "read_piece", lambda name, *_, **__: by_name.get(name))
    seen: list[int] = []

    codes = download([*by_name, "test/elsewhere.fits"], 40, 5, tmp_path, seen.append)

    assert list(codes) == list(by_name)
    assert seen == [1, 2, 3, 3]
    assert len(list(tmp_path.iterdir())) == 3
    np.testing.assert_array_equal(
        Exposure.load(tmp_path / "59992.0000D1.npz").image, photos[0].image
    )


def test_known_object_is_hidden(plan: MakePlan, photos: list[Exposure]):
    known = plan().known

    hidden = hide(known, photos[3])

    ra, dec = place_of(known[0], photos[3].mjd)
    row, column = np.rint(photos[3].pixel(np.array([ra]), np.array([dec]))[0]).astype(int)
    assert np.isnan(hidden.image[row, column])
    assert np.isnan(hidden.image).sum() == 49


def test_empty_searches_keep_neighbouring_days_together():
    """Otherwise errors that stay for days would not count, and the alarm level would be too low."""
    days = 60000 + np.arange(20.0)
    images = [Sky.empty().image(0, mjd).exposure for mjd in days.tolist()]
    seen = []

    def search(searched: Sequence[Exposure]) -> list[Candidate]:
        assert all(new.image is old.image for new, old in zip(searched, images, strict=True))
        seen.append([e.mjd for e in searched])
        return [Candidate(5.5, 60000.0, 10.0, 20.0, 100.0), Candidate(4.5, 60000.0, 1.0, 2.0, 90.0)]

    trials = Trials(search, images, [np.zeros(3)] * 20, {})

    assert [trials.empty(seed) for seed in range(10)] == [5.5] * 10
    for mjds in seen:
        np.testing.assert_allclose(np.sort(mjds), days)
        assert np.count_nonzero(np.abs(np.diff(mjds) - 1) > 1e-6) == 3
    assert len({tuple(mjds) for mjds in seen}) > 5


def test_bench_finds_out_how_good_an_engine_is(plan: MakePlan):
    definition = plan()

    result = examine(Baseline(), definition, SMALL, processes=2)
    again = examine(Baseline(), definition, SMALL, processes=1)
    careless = examine(Careless(), definition, SMALL, processes=1)

    signal, away = result.known["a bright world"]
    assert signal > result.level
    assert away < 10
    bright = result.answers["near-circular"].magnitude < 17.5
    assert (result.answers["near-circular"].signal[bright] > result.level).mean() > 0.8
    np.testing.assert_array_equal(again.empty, result.empty)
    np.testing.assert_array_equal(
        again.answers["any-orbit"].signal, result.answers["any-orbit"].signal
    )
    assert again.recipe.code == result.recipe.code != careless.recipe.code
    assert difference(result, again, "any-orbit").value == 0
    both = np.maximum(result.answers["any-orbit"].signal, 1)
    assert np.median(careless.answers["any-orbit"].signal / both) < 1


def test_depth_and_its_uncertainty(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(scores, "REPEATS", 200)
    result = invented()

    depth = depth_of(result)

    truth = 19.5 - 2.5 * np.log10(result.level / 5)
    assert depth.value == pytest.approx(truth, abs=0.1)
    assert 0.01 < depth.upper < 0.06
    assert depth.unit == "mag"


def test_false_candidates_become_a_warning():
    result = replace(invented(), false_candidates=(12.0,))

    assert "1 false candidate above the level" in depth_of(result).warnings


def test_small_change_is_seen_on_the_same_planets(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(scores, "REPEATS", 200)
    old, new = invented(), invented(shift=0.06, noise=0.1)

    change = difference(old, new, "any-orbit")

    assert change.value == pytest.approx(0.06, abs=0.03)
    assert change.upper < depth_of(old).upper
    assert verdict(change) == "better"
    assert verdict(difference(new, old, "any-orbit")) == "worse"


def test_same_answers_are_no_change():
    change = difference(invented(), invented(), "any-orbit")

    assert (change.value, change.lower, change.upper) == (0, 0, 0)
    assert verdict(change) == "same"


def test_engine_that_never_finds_half_has_no_depth_but_can_be_compared():
    good, poor = invented(), invented()
    lost = np.random.default_rng(8).random((300, 5)) < 0.7
    answers = poor.answers["any-orbit"]
    fewer = replace(answers, signal=np.where(lost, 0, answers.signal))
    poor = replace(poor, answers={"any-orbit": fewer, "near-circular": answers})

    assert poor.depth("any-orbit") is None
    assert "| a | never |" in score_table([poor])
    change = difference(good, poor, "any-orbit")
    assert change.unit == "%"
    assert change.value == pytest.approx(-0.7 * good.found("any-orbit").value, abs=3)
    assert verdict(change) == "worse"
    assert verdict(difference(poor, poor, "any-orbit")) == "same"


def test_different_planets_cannot_be_compared():
    with pytest.raises(ValueError, match="same planets"):
        difference(invented(), invented(field="b"), "any-orbit")


def test_results_survive_a_file(tmp_path: Path):
    result = replace(invented(), false_candidates=(12.0,))
    path = tmp_path / "new folder" / "results.json"

    save([result], path)

    stored = load(path)[0]
    assert stored.recipe.code == result.recipe.code
    assert stored.false_candidates == (12.0,)
    assert depth_of(stored).value == pytest.approx(depth_of(result).value, abs=0.01)


def test_tables_show_what_matters():
    old, new = invented(), invented(shift=-0.3)

    table = score_table([replace(old, false_candidates=(12.04,))])
    comparison = comparison_table([old], [new, invented(field="only new")])

    assert table.count("| a | 19.") == 1
    assert "12.0σ" in table
    assert "Eris found with 11.7σ, 2.3″ from its true place" in table
    assert "| worse |" in comparison
    assert "only new" not in comparison


def test_the_comparison_names_clearly_found_planets_that_are_lost():
    old = invented()
    signal = old.answers["any-orbit"].signal.copy()
    brightest = np.unravel_index(signal.argmax(), signal.shape)
    strongest = float(signal[brightest])
    signal[brightest] = 0
    weak = np.argwhere((signal > old.level) & (signal < scores.CLEAR * old.level))[0]
    signal[tuple(weak)] = 0
    any_orbit = replace(old.answers["any-orbit"], signal=signal)
    new = replace(old, answers={**old.answers, "any-orbit": any_orbit})

    clear = 2 * int((old.answers["any-orbit"].signal > scores.CLEAR * old.level).sum())
    comparison = comparison_table([old], [new])

    assert "| same |" in comparison
    lost = f"1 of {clear:,} planets (a 1). The strongest had {strongest:.1f}σ."
    assert f"Clearly found before, lost now: {lost}" in comparison
    assert f"Lost before, clearly found now: none of {clear - 1:,} planets." in comparison
    assert f"Lost before, clearly found now: {lost}" in comparison_table([new], [old])


def test_command_runs_shows_and_compares(
    plan: MakePlan, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
):
    plan()
    monkeypatch.setattr(command, "QUICK", SMALL)
    out = tmp_path / "results.json"

    assert cli.main(["bench", "fetch"]) == 0
    assert cli.main(["bench", "run", "--quick", "--processes", "2", "--out", str(out)]) == 0
    table = capsys.readouterr().out
    assert cli.main(["bench", "show", str(out)]) == 0
    assert capsys.readouterr().out == table
    assert cli.main(["bench", "compare", str(out), str(out)]) == 0
    assert "| same |" in capsys.readouterr().out


def test_unknown_engine_is_explained(capsys: pytest.CaptureFixture):
    assert cli.main(["bench", "run", "--engine", "perfect"]) == 2
    assert "There are: baseline" in capsys.readouterr().err


@pytest.mark.parametrize(
    "arguments",
    [
        ["secret"],
        ["secret", "--locked", " "],
        ["secret", "open", "--locked", "a good reason"],
        ["open", "--locked", "a good reason"],
        ["secret", "--locked", "a good reason"],
    ],
    ids=["no reason", "empty reason", "mixed", "open field", "result would be lost"],
)
def test_locked_fields_stay_locked(
    arguments: list[str], plan: MakePlan, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    plan("open")
    plan("secret", locked=True)
    monkeypatch.setattr(command, "examine", lambda *_, **__: pytest.fail("a field was used"))
    out = [] if arguments[-1] == "a good reason" and arguments[0] == "secret" else ["--out", "x"]
    monkeypatch.chdir(tmp_path)

    assert cli.main(["bench", "run", *arguments, *out]) == 2
    assert not (tmp_path / command.USES).exists()


def test_every_use_of_locked_fields_is_written_down_first(
    plan: MakePlan, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    plan("secret", locked=True)
    log = tmp_path / command.USES

    def interrupted(*_, **__):
        assert "| baseline | Release 0.1 |" in log.read_text()
        raise KeyboardInterrupt

    monkeypatch.setattr(command, "examine", interrupted)
    arguments = ["bench", "run", "--locked", "Release\n0.1", "--out", str(tmp_path / "r.json")]

    for _ in range(2):
        with pytest.raises(KeyboardInterrupt):
            cli.main(arguments)
    assert log.read_text().count("Release 0.1") == 2


def test_definition_survives_a_file(plan: MakePlan):
    definition = plan()

    assert FieldPlan.read("artificial") == definition
    assert json.loads(definition.to_json())["known"][0]["name"] == "a bright world"


@pytest.mark.network
def test_real_image_is_the_one_the_scores_belong_to():
    plan = FieldPlan.read("few-stars-near")
    name, code = next(iter(plan.images.items()))

    piece = read_piece(
        name,
        SquareField(plan.ra, plan.dec, FIELD_SIZE),
        extra_rows=MARGIN["rows"],
        extra_columns=MARGIN["columns"],
    )

    assert piece is not None
    assert fingerprint(piece) == code
