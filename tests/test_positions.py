import pytest
from astropy.coordinates import FK4, SkyCoord

from faintpath.positions import PositionError, read_position

OLD = FK4(equinox="B1950", obstime="B1950")
BARNARD = 269.452083, 4.693391


@pytest.mark.parametrize(
    "text",
    [
        "17 57 48.50 +04 41 36.2",
        "17:57:48.50 +04:41:36.2",
        "17h57m48.50s +04d41m36.2s",
        "17h 57m 48.50s, +4° 41′ 36.2″",
        "17ʰ57ᵐ48.50ˢ +04º41’36.2”",
        "RA(J2000) = 17h57m48.50s, Dec(J2000) = +04d41'36.2\"",
        "R.A. 17 57 48.50 Dec. 04 41 36.2",
        "α = 17:57:48.50, δ = 4:41:36.2 (ICRS)",
        "269.452083 4.693391",
        "269.452083, +4.693391",
        "ra=269.452083 dec=4.693391",
        "17.9634722h 4.693391d",
        "J175748.50+044136.2",
        r"$17^{\rm h}57^{\rm m}48\fs50$, $+04^\circ41\arcmin36\farcs2$",
        "17 57 48.50 | 4 41 36.2",
        "RA = 17:57:48.50 and Dec = +04:41:36.2",
        "RA(hh mm ss.s) = 17h57m48.50s, Dec(dd mm ss.s) = +04:41:36.2",
    ],
)
def test_all_common_ways_of_writing(text: str):
    position = read_position(text)
    assert position is not None
    assert (position.ra, position.dec) == pytest.approx(BARNARD, abs=1e-4)


@pytest.mark.parametrize(
    ("text", "place"),
    [
        ("17 55 23.0 +04 33 18 (B1950)", SkyCoord("17h55m23.0s +04d33m18s", frame=OLD)),
        ("B1950 17h55m23.0s +04d33m18s", SkyCoord("17h55m23.0s +04d33m18s", frame=OLD)),
        ("l = 31.0087 b = 14.0626", SkyCoord(31.0087, 14.0626, unit="deg", frame="galactic")),
        ("galactic 206.5 -16.3", SkyCoord(206.5, -16.3, unit="deg", frame="galactic")),
        ("ecliptic 269.3 28.1", SkyCoord(269.3, 28.1, unit="deg", frame="barycentricmeanecliptic")),
        ("5h 34m 31.9s, −0° 30′ 5″", SkyCoord("5h34m31.9s -0d30m5s")),
        ("-10.5 -0.25", SkyCoord(349.5, -0.25, unit="deg")),
    ],
)
def test_other_systems_and_signs(text: str, place: SkyCoord):
    position = read_position(text)
    assert position is not None
    assert SkyCoord(position.ra, position.dec, unit="deg").separation(place.icrs).arcsec < 0.1


def test_a_small_negative_declination_keeps_its_sign():
    for text in ("01 49 24 -00 09 25", "1h49m24s -0d9m25s", "014924-000925"):
        position = read_position(text)
        assert position is not None
        assert position.dec == pytest.approx(-0.15694, abs=1e-4)


def test_how_exact_a_position_was_written():
    rough, exact = read_position("12 30 +45 10"), read_position("12 30 00.00 +45 10 00.0")
    assert rough is not None
    assert exact is not None
    assert rough.step == pytest.approx(900 * 0.705, rel=0.01)  # a minute of time
    assert exact.step < 0.2
    assert exact.meaning == "right ascension 12h 30m 00.00s, declination 45° 10′ 00.0″ (J2000)"


@pytest.mark.parametrize(
    "text",
    ["Eris", "M 31", "136199", "2003 UB313x", "WISE 0855-0714", "3I/ATLAS", "2M0415", "", "61 Cyg"],
)
def test_names_are_not_positions(text: str):
    assert read_position(text) is None


@pytest.mark.parametrize(
    ("text", "reason"),
    [
        ("12h 30m 00s +95d", "not between -90° and 90°"),
        ("400 10", "more than a full circle"),
        ("Dec +45 RA 12h", "right ascension first"),
        ("12h 75m 00s +45d", "more than 60 minutes"),
        ("-12h 30m 10s +45d 10m 10s", "sign"),
        ("12h -30m 10s +45d -10m 10s", "sign in the middle"),
        ("12 30 10 45 10", "where the second angle begins"),
        ("12h 30.5m 10s +45d", "only the last number"),
        ("12d 30h +45", "units do not go"),
        ("12h30m +45h", "more than a day"),
    ],
)
def test_mistakes_are_refused_with_a_reason(text: str, reason: str):
    with pytest.raises(PositionError, match=reason):
        read_position(text)
