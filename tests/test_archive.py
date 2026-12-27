import ssl
from pathlib import Path

import pytest
import urllib3
from conftest import Archive

from faintpath import archive as module
from faintpath.archive import ArchiveError, RemoteFile, ask, download, find_images
from faintpath.square import SquareField

PATH = "https://irsa.ipac.caltech.edu/ibe/data/spherex/dr1/level2_2025W41_1A_0144_1D{}_spx.fits"


class Search:
    """Stands in for NASA's image search and remembers the questions."""

    def __init__(self, *lines: str, status: int = 200, head: str = "t_min,access_url"):
        self.answer = "\n".join([head, *lines])
        self.status = status
        self.questions: list[dict[str, str]] = []

    def request(self, _method: str, _url: str, fields: dict[str, str], **_: object):
        self.questions.append(fields)
        return urllib3.HTTPResponse(self.answer.encode(), status=self.status)


def test_images_of_all_collections_are_listed_once_and_in_order(monkeypatch: pytest.MonkeyPatch):
    search = Search(f"60002.5,{PATH.format(4)}", f"60001.5,{PATH.format(1)}")
    monkeypatch.setattr(module, "_http", search)

    images = find_images(SquareField(370.0, -5.0, 0))

    assert [(i.mjd, i.detector) for i in images] == [(60001.5, 1), (60002.5, 4)]
    assert images[0].name == "dr1/level2_2025W41_1A_0144_1D1_spx.fits"
    assert {q["COLLECTION"] for q in search.questions} == set(module.COLLECTIONS)
    assert {q["POS"] for q in search.questions} == {"circle 10.000000 -5.000000 0.001"}
    assert all("TIME" not in q for q in search.questions)


def test_images_can_be_chosen_by_time_and_detector(monkeypatch: pytest.MonkeyPatch):
    search = Search(f"60002.5,{PATH.format(4)}", f"60001.5,{PATH.format(1)}")
    monkeypatch.setattr(module, "_http", search)

    images = find_images(SquareField(10, 0, 0), detectors=[4], first=60000)

    assert [i.detector for i in images] == [4]
    assert {q["TIME"] for q in search.questions} == {"60000 +Inf"}


def test_a_large_field_is_searched_at_many_points(monkeypatch: pytest.MonkeyPatch):
    search = Search()
    monkeypatch.setattr(module, "_http", search)

    find_images(SquareField(10, 0, 3600))

    assert len({q["POS"] for q in search.questions}) == 25


@pytest.mark.parametrize(
    "search",
    [
        Search(status=500),
        Search(head="<html>out of order"),
        Search("60001.5,https://elsewhere.org/picture.png"),
    ],
)
def test_a_strange_answer_of_the_search_is_an_error(
    search: Search, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(module, "_http", search)

    with pytest.raises(ArchiveError):
        find_images(SquareField(10, 0, 0))


@pytest.mark.parametrize("fault", ["drop", "half", "500", "503", "429"])
def test_a_short_failure_is_repaired_by_asking_again(archive: Archive, fault: str):
    archive.files["/file"] = bytes(range(100))
    archive.fault = lambda _, number: fault if number <= 3 else ""

    assert RemoteFile(f"{archive.address}/file").read(10, 5) == bytes([10, 11, 12, 13, 14])
    assert len(archive.requests) == 4


def test_a_busy_server_is_asked_more_often_than_a_silent_one(
    archive: Archive, monkeypatch: pytest.MonkeyPatch
):
    pauses = []
    monkeypatch.setattr("urllib3.util.retry.time.sleep", pauses.append)
    archive.files["/file"] = b"stars"
    archive.fault = lambda _, number: "503" if number <= 9 else ""

    assert ask(f"{archive.address}/file", repeat=2, refused=9)[2] == b"stars"
    assert len(archive.requests) == 10
    assert max(pauses) <= 5
    assert 20 < sum(pauses) < 40

    archive.requests.clear()
    archive.fault = lambda *_: "drop"
    with pytest.raises(ArchiveError, match="no connection"):
        ask(f"{archive.address}/file", repeat=2, refused=9)
    assert len(archive.requests) == 3


@pytest.mark.parametrize(
    ("fault", "message"),
    [
        ("drop", "no connection"),
        ("half", "no connection"),
        ("503", "status 503"),
        ("404", "status 404"),
        ("complete", "status 200"),
        ("other part", "another part"),
    ],
)
def test_a_lasting_failure_is_an_error(archive: Archive, fault: str, message: str):
    archive.files["/file"] = bytes(range(100))
    archive.fault = lambda *_: fault

    with pytest.raises(ArchiveError, match=message):
        RemoteFile(f"{archive.address}/file").read(10, 5)


def test_an_exchanged_file_is_noticed(archive: Archive):
    archive.files["/file"] = bytes(100)
    file = RemoteFile(f"{archive.address}/file")
    file.read(0, 10)
    archive.files["/file"] = bytes(99)

    with pytest.raises(ArchiveError, match="exchanged"):
        file.read(20, 10)


def test_an_exchanged_file_is_noticed_even_if_the_server_does_not_tell(archive: Archive):
    archive.files["/file"] = bytes(100)
    file = RemoteFile(f"{archive.address}/file")
    file.read(0, 10)
    archive.fault = lambda *_: "silently exchanged"

    with pytest.raises(ArchiveError, match="exchanged"):
        file.read(20, 10)


def test_a_part_beyond_the_end_is_an_error(archive: Archive):
    archive.files["/file"] = bytes(100)

    with pytest.raises(ArchiveError, match="ends too early"):
        RemoteFile(f"{archive.address}/file").read(90, 20)


def test_download_uses_the_next_address_if_one_fails(archive: Archive, tmp_path: Path):
    archive.files["/second"] = b"content"
    target = tmp_path / "folder" / "file"

    download([f"{archive.address}/first", f"{archive.address}/second"], target)

    assert target.read_bytes() == b"content"
    assert list(target.parent.iterdir()) == [target]


def test_download_leaves_nothing_behind_if_everything_fails(archive: Archive, tmp_path: Path):
    archive.fault = lambda path, _: "404" if path == "/first" else "half"
    archive.files["/second"] = b"content"

    with pytest.raises(ArchiveError, match=r"404.*; no connection"):
        download([f"{archive.address}/first", f"{archive.address}/second"], tmp_path / "file")

    assert not list(tmp_path.iterdir())


def test_servers_are_trusted_without_a_list_on_the_computer(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    (tmp_path / "empty.pem").touch()
    monkeypatch.setenv("SSL_CERT_FILE", str(tmp_path / "empty.pem"))
    monkeypatch.setenv("SSL_CERT_DIR", str(tmp_path))

    context = module._trusted_servers()

    assert context.verify_mode == ssl.CERT_REQUIRED
    assert context.check_hostname
    names = {part[0] for one in context.get_ca_certs() for part in one["subject"]}
    assert ("commonName", "SSL.com TLS RSA Root CA 2022") in names, "signs NASA's archive"


@pytest.mark.network
def test_the_real_search_knows_the_poles_of_the_ecliptic():
    day = find_images(SquareField(270, 66.56, 0), first=61072, last=61073)

    assert len(day) > 50
    assert all(61071.9 < image.mjd < 61073 for image in day)
