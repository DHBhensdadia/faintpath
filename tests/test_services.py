import json
import re

import pytest

from faintpath import services
from faintpath.archive import ArchiveError
from faintpath.services import (
    from_ned,
    from_the_exoplanet_archive,
    from_wikidata,
    look_up,
    ways_to_write,
)

STAR = "http://www.wikidata.org/entity/Q1"


def table(*lines: dict[str, str]) -> bytes:
    """Return an answer of Wikidata."""
    bindings = [{key: {"value": value} for key, value in line.items()} for line in lines]
    return json.dumps({"results": {"bindings": bindings}}).encode()


class Services:
    """Stands in for Wikidata, the Exoplanet Archive and NED."""

    def __init__(self) -> None:
        self.names = table({"s": STAR})
        self.values = table()
        self.ned = json.dumps({"ResultCode": 2}).encode()
        self.planets = self.signals = b"[]"
        self.status = 200
        self.asked: list[str] = []

    def ask(self, url: str, *, fields: dict[str, str], **_: object) -> tuple[int, dict, bytes]:
        self.asked.append(fields.get("query") or fields["name"])
        if url == services.NED:
            return self.status, {}, self.ned
        if url == services.EXOPLANETS:
            return self.status, {}, self.signals if "FROM toi" in self.asked[-1] else self.planets
        return self.status, {}, self.values if "?parallax" in self.asked[-1] else self.names


@pytest.fixture
def there(monkeypatch: pytest.MonkeyPatch) -> Services:
    here = Services()
    monkeypatch.setattr(services, "ask", here.ask)
    return here


SLOW = {"s": STAR, "ra": "330.79", "dec": "18.88", "east": "29.8", "north": "-18.0", "kind": "star"}


def test_a_star_of_wikidata(there: Services):
    there.values = table(SLOW | {"name": "HD 209458"}, SLOW | {"kind": "infrared source"})

    (found,) = from_wikidata("hd209458")

    assert found.names == ("HD 209458", "hd209458")
    assert (found.ra, found.dec, found.motion_east, found.parallax) == (330.79, 18.88, 29.8, 0)
    assert (found.kind, found.source) == ("star", "Wikidata")
    assert '"HD 209458"' in there.asked[0], "it is written like this in catalogues"


def test_no_name_can_change_a_question(there: Services):
    from_wikidata('X" } ?s ?p ?o . { "')
    question = there.asked[0].replace('\\"', "")
    assert "?p" not in "".join(question.split('"')[::2]), (
        "all of it stays inside the quotation marks"
    )

    from_the_exoplanet_archive("X' OR 1=1 --")
    assert all("OR1=1" not in "".join(q.split("'")[::2]).upper() for q in there.asked[1:])
    assert len(there.asked) > 1


def test_a_fast_star_gets_the_values_of_gaia(there: Services, monkeypatch: pytest.MonkeyPatch):
    from test_target import barnard

    fast = SLOW | {"ra": "269.44", "dec": "4.73", "east": "-800", "north": "10360"}
    there.values = table(fast | {"code": "Gaia DR3 4472832130942575872"})
    asked = []
    monkeypatch.setattr(services, "star", lambda number: asked.append(number) or barnard())

    (found,) = from_wikidata("Barnards Stern")

    assert asked == [4472832130942575872]
    assert found.source == "Gaia DR3"
    assert (found.ra, found.dec) == pytest.approx((269.452076, 4.693365), abs=1e-5)


def test_galaxies_from_ned(there: Services):
    place = {"RA": 229.31, "Dec": 21.5855}
    galaxy = {"Name": "PRC D-51", "Position": place, "ObjType": {"Value": "G"}}
    there.ned = json.dumps({"ResultCode": 3, "Preferred": galaxy}).encode()

    (found,) = from_ned("Hoag's Object")

    assert (found.names, found.kind) == (("Hoag's Object", "PRC D-51"), "galaxy")
    assert (found.ra, found.dec, found.source) == (229.31, 21.5855, "NED")


PLANET = {
    "pl_name": "TOI-5628 A b",
    "hostname": "TOI-5628 A",
    "gaia_dr3_id": "Gaia DR3 4472832130942575872",
}


@pytest.mark.parametrize(
    ("typed", "name", "kind"),
    [
        ("TOI-5628Ab", "TOI-5628 A b", "planet of another star"),
        ("toi-5628 a", "toi-5628 a", "star"),
        ("TIC 219860288", "TIC 219860288", "star"),
    ],
)
def test_planets_and_their_stars(
    there: Services, monkeypatch: pytest.MonkeyPatch, typed: str, name: str, kind: str
):
    from test_target import barnard

    there.planets = json.dumps([PLANET]).encode()
    monkeypatch.setattr(services, "star", lambda _: barnard())

    (found,) = from_the_exoplanet_archive(typed)

    assert (found.names, found.kind) == ((name, "TOI-5628 A"), kind)
    assert (found.source, found.ra) == ("Gaia DR3", pytest.approx(269.452076, abs=1e-5))
    wanted = re.sub(r"\s", "", typed).lower()
    assert f"lower(replace(pl_name,' ',''))='{wanted}'" in there.asked[0]


def test_a_star_where_tess_may_have_seen_a_planet(there: Services):
    signal = {"toipfx": "210", "tid": 141608198, "ra": 88.96184, "dec": -73.985288}
    motion = {"st_pmra": 80.456, "st_pmdec": -1391.53, "st_pmraerr1": 0.3, "st_pmdecerr1": None}
    there.signals = json.dumps([signal | motion]).encode()
    for name in ("TOI-210", "toi 210.01", "TIC 141608198"):
        (found,) = from_the_exoplanet_archive(name)
        assert (found.names, found.source) == (("TOI-210", "TIC 141608198"), "the TESS catalogue")
        # Its place is for the year 2015.5, and an object has the one of 2000.
        assert found.dec == pytest.approx(-73.985288 + 15.5 * 1.39153 / 3600, abs=1e-6)
        assert found.error == pytest.approx(0.3)
    assert "tid=141608198" in there.asked[-1]
    there.signals = b"[]"
    assert from_the_exoplanet_archive("TOI-99999") == []


def test_nothing_strange_reaches_the_exoplanet_archive(there: Services):
    from_the_exoplanet_archive("x' OR 1=1 --\"")
    assert "='xor11--'" in there.asked[0]


def test_a_name_that_nobody_knows(there: Services):
    there.names = table()
    assert look_up("Nothing 77") == ([], [])


def test_the_first_answer_is_enough(monkeypatch: pytest.MonkeyPatch):
    import threading

    end = threading.Event()
    first = lambda _: ["found"]
    monkeypatch.setattr(services, "SERVICES", (first, lambda _: end.wait(60)))
    assert look_up("x") == (["found"], [])
    assert not end.is_set()
    end.set()


def test_services_that_do_not_answer_are_named(there: Services):
    there.status = 503
    found, problems = look_up("HD 209458")
    assert found == []
    assert [problem.partition(":")[0] for problem in problems] == [
        *("the exoplanet archive", "wikidata", "ned")
    ]


@pytest.mark.parametrize("answer", [b"<html>", b"{}", b"[]"])
def test_damaged_answers_are_errors(there: Services, answer: bytes):
    there.names = there.ned = answer
    there.planets = answer if answer != b"[]" else b"{}"
    with pytest.raises(ArchiveError):
        from_wikidata("x")
    with pytest.raises(ArchiveError):
        from_ned("x")
    with pytest.raises(ArchiveError):
        from_the_exoplanet_archive("x")


def test_quotation_marks_cannot_change_the_question(there: Services):
    there.names = table()
    from_wikidata('x" } DROP {"')
    assert '"x\\" } DROP {\\""' in there.asked[0]


def test_ways_to_write():
    assert ways_to_write("hd48915") == ["hd48915", "hd 48915", "HD 48915", "Hd48915"]
    assert ways_to_write("hoag's  object")[-1] == "Hoag's object"
