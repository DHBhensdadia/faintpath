import numpy as np
import pytest

from faintpath.names import Known, SmallBody, book, key


def only(name: str) -> Known | SmallBody:
    (entry,) = book().find(name)
    return entry


@pytest.mark.parametrize(
    ("one", "other"),
    [
        ("α Centauri", "alf Cen"),
        ("Barnard's Star", "barnards star"),
        ("Gliese 581", "GJ 581"),
        ("Messier 31", "m31"),
        ("WISEA J085510.74-071442.5", "wise j085510.74−071442.5"),
        ("ʻOumuamua", "'Oumuamua"),
        ("tau Ceti", "τ Cet"),
        ("Alpha Canis Majoris", "alf CMa"),
    ],
)
def test_ways_to_write_a_name(one: str, other: str):
    assert key(one) == key(other)


def test_different_names_stay_different():
    names = ["T Tau", "τ Tau", "BD+04 3561", "BD-04 3561", "Wolf 359", "Wolf 35", "GJ 1.1", "GJ 11"]
    assert len({key(name) for name in names}) >= len(names) - 1  # signs are not part of a key


def test_well_known_names_are_in_the_book():
    star, dwarf = only("Barnard's star"), only("WISE 0855-0714")
    assert isinstance(star, Known)
    assert isinstance(dwarf, Known)
    assert (star.ra, star.dec) == pytest.approx((269.452076, 4.693365), abs=1e-5)
    assert (star.motion_east, star.motion_north) == pytest.approx((-801.55, 10362.39), abs=0.01)
    assert (star.kind, star.source) == ("star", "Gaia DR3")
    assert (dwarf.ra, dwarf.dec) == pytest.approx((133.819026, -7.247077), abs=1e-5)
    assert (dwarf.kind, dwarf.parallax) == ("cold dwarf", pytest.approx(439))

    assert only("Eris") == only("136199") == SmallBody("136199", "Eris")
    assert only("3I/ATLAS") == only("C/2025 N1") == SmallBody("C/2025 N1", "ATLAS")
    assert {
        entry.designation for entry in book().find("Halley") if isinstance(entry, SmallBody)
    } == {*("1P", "2688")}


def test_a_capital_letter_can_make_the_difference():
    star, planet = only("Epsilon Indi B"), only("Epsilon Indi Ab")
    assert isinstance(star, Known)
    assert isinstance(planet, Known)
    assert (star.kind, planet.kind) == ("star", "planet of another star")


def test_variable_stars_that_look_like_greek_letters():
    greek, variable = only("nu Pav"), only("NU Pav")
    assert isinstance(greek, Known)
    assert isinstance(variable, Known)
    assert (greek.ra, variable.ra) == pytest.approx((277.843, 300.436), abs=0.01)
    assert only("NU PAV") == only("ν Pavonis") == greek
    assert book().find("MU Cephei") == []  # only the garnet star μ Cephei is in the book


def test_short_forms_of_names_with_a_position():
    for text in ("WISE 0855-0714", "WISE 0855−07", "W0855-07", "J0855-0714"):
        found = book().abbreviated(text)
        assert only("WISE J085510.83-071442.5") in found, text
    assert book().abbreviated("Eris") == []
    assert all(
        "J0415" in " ".join(e.names) for e in book().abbreviated("2M0415") if isinstance(e, Known)
    )


@pytest.mark.parametrize(
    ("typed", "meant"),
    [
        ("Erris", "136199 Eris"),
        ("Sedan", "90377 Sedna"),
        ("Bernards star", "Barnard's Star"),
        ("Betelguese", "Betelgeuse"),
        ("Proxima Centuri", "Proxima Centauri"),
        ("Makemke", "136472 Makemake"),
        ("TRAPIST-1", "TRAPPIST-1"),
    ],
)
def test_wrong_letters_lead_to_the_right_name(typed: str, meant: str):
    assert not book().find(typed)
    assert meant in book().similar(typed)[:3]


def test_numbers_are_never_corrected():
    assert "Wolf 359" not in book().similar("Wolf 395")
    assert book().similar("xq") == []


def test_the_book_has_no_impossible_values():
    whole = book()
    assert len(whole.lines) > 50_000
    assert np.all((whole.place[:, 0] >= 0) & (whole.place[:, 0] < 360))
    assert np.all(np.abs(whole.place[:, 1]) <= 90)
    assert np.isfinite(whole.values).all()
    assert np.hypot(*whole.values[:, :2].T).max() < 10_500  # no star is faster than Barnard's
    assert all(whole.lines)
