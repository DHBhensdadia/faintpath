import re

import numpy as np
import pytest

from faintpath import target as module
from faintpath.archive import ArchiveError
from faintpath.names import Known
from faintpath.positions import PositionError
from faintpath.stars import Stars
from faintpath.target import Target, TargetError, find_target
from faintpath.worlds import UnknownWorldError, World

NOW = 61401.0
"""27 December 2026."""


def barnard() -> Stars:
    """Return Barnard's Star as Gaia gives it."""
    values = 269.448502525, 4.739420051, -801.551, 10362.394, 546.976, -110.1, 8.19, 9.75, 6.95
    number = np.array([4472832130942575872])
    return Stars(number, *(np.array([v]) for v in values), np.array([2016.0]))


def world(name: str, *_: object) -> World:
    """Return a world 50 AU away that moves slowly."""
    days = np.arange(60780.0, 61480.0)
    place = np.stack([50 + 0 * days, 0.003 * (days - days[0]), 0 * days], axis=1)
    error = np.tile([1e-6, 1e-4], (len(days), 1))
    return World(name, days, place, np.tile([0, 0.003, 0], (len(days), 1)), error)


class Asked:
    """Stands in for all services."""

    def __init__(self) -> None:
        self.worlds: list[str] = []
        self.jpl: dict[str, tuple[str, str]] = {}
        self.others: list[Known] = []
        self.problems: list[str] = []

    def known_world(self, name: str, *_: object) -> World:
        self.worlds.append(name)
        return world(name)

    def identify(self, name: str) -> tuple[str, str]:
        if name == "silent":
            raise ArchiveError("no answer")
        if name == "two":
            raise UnknownWorldError("two can be several", ["2019 AB", "2020 CD"])
        if name not in self.jpl:
            raise UnknownWorldError("nothing")
        return self.jpl[name]


@pytest.fixture(autouse=True)
def asked(monkeypatch: pytest.MonkeyPatch) -> Asked:
    here = Asked()
    monkeypatch.setattr(module, "known_world", here.known_world)
    monkeypatch.setattr(module, "identify", here.identify)
    monkeypatch.setattr(module, "look_up", lambda _: (here.others, here.problems))
    monkeypatch.setattr(module, "today", lambda: NOW)
    return here


def place(target: Target, mjd: float = NOW) -> tuple[float, float]:
    ra, dec = target.places(mjd)
    return float(ra[0]), float(dec[0])


def test_a_position_stays_exactly_as_it_was_typed():
    found = find_target("27.35 -0.157")
    assert place(found) == (27.35, -0.157)
    assert not found.moves
    assert found.hints == ()
    assert found.kind == "position"
    np.testing.assert_array_equal(found.places(np.array([NOW, NOW + 9]))[1], [-0.157, -0.157])


def test_a_mistake_in_a_position_is_not_taken_for_a_name():
    with pytest.raises(PositionError):
        find_target("12h 30m +95d")


@pytest.mark.parametrize("name", ["WISE 0855", "WISE 0855-0714", "wisea j085510.74-071442.5"])
def test_the_coldest_dwarf_is_where_it_is_today(name: str, asked: Asked):
    found = find_target(name)

    assert found.kind == "cold dwarf"
    assert not asked.worlds
    years = (NOW - 57170) / 365.25  # from its place in the infrared catalogue CatWISE2020
    north = -7.2441961 + 0.6732 * years / 3600
    east = 133.7839831 - 8.1237 * years / 3600 / np.cos(np.radians(7.2442))
    assert place(found) == pytest.approx((east, north), abs=0.6 / 3600)  # its parallax is 0.44″
    assert 0.01 < found.uncertainty(NOW)[0] < 0.1


def test_the_parallax_moves_a_near_star():
    found = find_target("WISE 0855")
    days = np.arange(0, 365.25, 5)
    ra, _ = found.places(NOW + days)
    turn = 2 * np.pi * days / 365.25
    parts = np.column_stack([np.ones(len(days)), days, np.cos(turn), np.sin(turn)])
    east = (ra - ra[0]) * 3600 * np.cos(np.radians(7.24))
    circle = np.linalg.lstsq(parts, east)[0][2:]
    assert 0.40 < np.hypot(*circle) < 0.45  # its parallax is 0.439″


def test_old_coordinates_of_a_fast_star_are_recognised():
    """NASA's text for this challenge has the place of WISE 0855-0714 from 2010."""
    found = find_target("08h55m10.831s -7d14m42.53s")

    assert found.kind == "position", "what was typed counts"
    (hint,) = found.hints
    assert re.match(r"WISE 0855-0714 was here in 201[01]\. Today it is 13\d″ away", hint)

    today = find_target("133.75775 -7.24208")
    assert today.hints[0].startswith("WISE 0855-0714 is here. It moves 8.2″ a year.")
    later = find_target("133.7500 -7.24205")
    assert "will be here in 20" in later.hints[0]
    assert find_target("133.70 -7.24").hints == ()


def test_a_world_has_its_path_and_its_distance(asked: Asked):
    found = find_target("Eris")

    assert asked.worlds == ["136199"]
    assert (found.name, found.kind, found.source) == ("136199 Eris", "minor planet", "JPL")
    assert found.moves
    distance = found.distances(NOW)
    assert distance is not None
    assert 48 < distance[0] < 52
    # The distance is known 100 times less well. From the Earth, up to a fiftieth of it is seen.
    across = 3 * 1e-6 / 50 * 206265
    assert across < found.uncertainty(NOW)[0] < 2.3 * across
    assert find_target("neptune").kind == "planet"
    assert find_target("27.35 -0.157").distances(NOW) is None


def test_names_with_several_meanings_are_listed():
    with pytest.raises(TargetError) as told:
        find_target("Halley")
    lines = str(told.value).splitlines()
    assert lines[0] == "Halley can be several objects. Type one of these:"
    assert [line.split()[0] for line in lines[1:]] == ["1P", "2688"]

    assert find_target("comet Halley").name == "1P Halley"
    assert find_target("asteroid Halley").name == "2688 Halley"
    assert find_target("star Mira").kind == "star"


def test_everything_in_a_list_of_meanings_can_be_typed():
    with pytest.raises(TargetError) as told:
        find_target("2M0415")
    for line in str(told.value).splitlines()[1:]:
        assert find_target(line[2:30].strip()).kind == "cold dwarf"


def test_a_part_of_a_double_star_leads_to_the_whole_system():
    found = find_target("Luhman 16B")
    assert "This is the whole system" in found.hints[0]
    assert place(found) == pytest.approx((162.2945, -53.3170), abs=1e-3)


def test_a_companion_is_not_a_planet():
    """Ross 458 C is a cold dwarf far away from its star, and a planet would be Ross 458 c."""
    assert find_target("Ross 458 C").kind == "cold dwarf"
    assert find_target("Luhman 16 b").kind == "planet of another star"
    assert find_target("WASP-18B").name == "WASP-18"


def test_a_planet_moves_with_its_star():
    planet, star = find_target("proxima cen b"), find_target("Proxima Centauri")
    assert place(planet) == pytest.approx(place(star), abs=1e-6)
    assert planet.speed > 3800
    old = find_target("217.4289 -62.6795")
    assert len(old.hints) == 1, "only the star is named"
    assert old.hints[0].startswith("Proxima Centauri was here in 2000.")


@pytest.mark.parametrize("name", ["Nobody 77 b", "Nobody 77 B", "Nobody 77Ab"])
def test_a_part_of_a_star_that_only_a_service_knows(name: str, monkeypatch: pytest.MonkeyPatch):
    star = Known(("Nobody 77",), "star", 10.0, 20.0, 5.0, 5.0, 0.0, 0.0, "Wikidata")
    monkeypatch.setattr(module, "look_up", lambda n: ([star] if n == "Nobody 77" else [], []))
    found = find_target(name)
    assert found.name == "Nobody 77"
    assert "This is the whole system Nobody 77." in found.hints[0]
    with pytest.raises(TargetError, match="No list knows Somebody 78 b"):
        find_target("Somebody 78 b")


def test_the_name_that_was_typed_comes_back():
    found = find_target("gj 699")
    assert (found.name, found.also) == ("GJ 699", "Barnard's Star")
    assert find_target("Barnard's star").also == ""


@pytest.mark.parametrize(
    ("typed", "official"),
    [
        ("(136199) Eris", "136199 Eris"),
        ("(136199)", "136199 Eris"),
        ("(307261) 2002 MS4", "307261 Mani"),
        ("(139359) 2001 ME1", "139359 2001 ME1"),
        ("81P/Wild 2", "81P Wild 2"),
        ("29P/Schwassmann–Wachmann 1", "29P Schwassmann-Wachmann 1"),
        ("133P/Elst-Pizarro", "7968 Elst-Pizarro"),
        ("(60558) 174P/Echeclus", "60558 Echeclus"),
        ("D/2021 A1 (Leonard)", "C/2021 A1 Leonard"),
    ],
)
def test_numbers_of_worlds(asked: Asked, typed: str, official: str):
    asked.jpl = {
        "136199": ("136199 Eris", "DES=20136199;"),
        "307261": ("307261 Mani", "DES=20307261;"),
        "2002 MS4": ("307261 Mani", "DES=20307261;"),
        "139359": ("139359 (2001 ME1)", "DES=20139359;"),
        "81P": ("Wild 2", "DES=1000107;CAP;NOFRAG"),
        "29P": ("Schwassmann-Wachmann 1", "DES=1000079;CAP;NOFRAG"),
        "133P": ("7968 Elst-Pizarro", "DES=20007968;"),
        "60558": ("60558 Echeclus", "DES=20060558;"),
    }
    assert find_target(typed).name == official


def test_a_number_and_a_name_that_do_not_fit(asked: Asked):
    asked.jpl = {
        "136108": ("136108 Haumea", "DES=20136108;"),
        "Eris": ("136199 Eris", "DES=20136199;"),
        "1P": ("Halley", "DES=1000036;CAP;NOFRAG"),
    }
    with pytest.raises(TargetError, match=r"The number says 136108 Haumea, and the name Eris\."):
        find_target("(136108) Eris")
    with pytest.raises(TargetError, match="The number says 1P Halley, and the name Encke"):
        find_target("1P/Encke")
    with pytest.raises(TargetError, match="JPL knows no body with the number 99999999"):
        find_target("(99999999) Eris")


def test_the_same_star_in_another_list_of_the_same_survey():
    assert find_target("WISEP J173835.52+273258.9").name == "WISEPA J173835.53+273258.9"
    assert find_target("CWISE J085510.80-071442.4").name == "WISE 0855-0714"


def test_a_name_that_tells_only_roughly_where_it_is():
    with pytest.raises(TargetError, match=r"it is near 13h 32m \+50° 57′\."):
        find_target("LAMOST J1332+5057")


def test_worlds_are_not_among_the_fixed_objects():
    assert [find_target(name).source for name in ("Haumea", "Arrokoth")] == ["JPL", "JPL"]


def test_similar_names_are_suggested_but_never_taken(asked: Asked):
    with pytest.raises(TargetError, match=r"Did you mean 136199 Eris"):
        find_target("Erris")
    assert not asked.worlds
    with pytest.raises(TargetError, match="A position always works"):
        find_target("xqzzv 77")


def test_worlds_that_are_not_in_the_book(asked: Asked):
    asked.jpl = {
        "2003 UB313": ("136199 Eris", "DES=20136199;"),
        "2018 VG18": ("2018 VG18", "DES=3836001;"),
        "C/2030 A1": ("Somebody", "DES=1009999;CAP;NOFRAG"),
    }
    assert find_target("2003 UB313").name == "136199 Eris"
    assert find_target("2018 VG18").name == "2018 VG18"
    comet = find_target("C/2030 A1")
    assert (comet.name, comet.kind) == ("C/2030 A1 Somebody", "comet")
    assert asked.worlds == ["136199", "2018 VG18", "C/2030 A1"]
    with pytest.raises(TargetError, match="2019 AB, 2020 CD"):
        find_target("two")


OTHER = Known(("HD 1", "HD 1"), "star", 1.0, 2.0, 5.0, 6.0, 7.0, 0.0, "Wikidata")


def test_objects_that_only_a_service_knows(asked: Asked):
    asked.others = [OTHER]
    found = find_target("HDX 1")
    assert (found.name, found.source, found.hints) == ("HD 1", "Wikidata", ())
    assert np.isnan(found.uncertainty(NOW)[0]), "Wikidata does not tell it"

    asked.jpl = {"HDX 1": ("HDX 1", "DES=1;")}
    with pytest.raises(TargetError, match="can be several objects"):
        find_target("HDX 1")


def test_a_fast_star_without_a_year_gets_a_warning(asked: Asked):
    asked.others = [Known(("X 1",), "star", 1.0, 2.0, 900.0, 0.0, 0.0, 0.0, "Wikidata")]
    assert "does not tell the year" in find_target("X 1a").hints[0]


def test_a_name_that_contains_a_position(asked: Asked):
    asked.problems = ["ned: no answer"]
    found = find_target("SDSS J010504.61+140645.7")
    assert place(found) == pytest.approx((16.26921, 14.11269), abs=1e-4)
    assert "its name says where it is" in found.hints[0]
    assert "ned: no answer" in found.hints[0]


def test_silent_services_are_named(asked: Asked):
    asked.problems = ["wikidata: no answer"]
    with pytest.raises(TargetError, match="did not answer: JPL: no answer; wikidata: no answer"):
        find_target("silent")


def test_a_star_by_its_number_in_gaia(monkeypatch: pytest.MonkeyPatch):
    known = {4472832130942575872: barnard()}
    monkeypatch.setattr(module, "star", lambda number, _: known.get(number))
    found = find_target("Gaia DR3 4472832130942575872")
    assert place(found) == pytest.approx(place(find_target("Barnard's star")), abs=1e-6)
    assert found.source == "Gaia DR3"
    with pytest.raises(TargetError, match="Gaia DR4 has no star"):
        find_target("gaia dr4 1234567890123")


@pytest.mark.parametrize(
    ("name", "reason"),
    [("Planet Nine", "Nobody knows where"), ("Moon", "never looks"), ("Venus", "never looks")],
)
def test_places_that_cannot_exist(name: str, reason: str):
    with pytest.raises(TargetError, match=reason):
        find_target(name)
