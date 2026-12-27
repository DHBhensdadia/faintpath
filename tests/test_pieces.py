from collections.abc import Callable, Sequence
from dataclasses import fields, replace
from pathlib import Path

import numpy as np
import pytest
from artificial_sky import FIELD, TIMES, Sky

from faintpath import pieces as module
from faintpath.field import FieldImages, Piece
from faintpath.image_index import code
from faintpath.pieces import load_pieces
from faintpath.square import SquareField

PIECES = [
    replace(piece, exposure=replace(piece.exposure, version=f'"version {k}"'))
    for k, piece in enumerate(Sky.random(5).images(TIMES[:4]))
]
NAMES = [piece.exposure.name for piece in PIECES]
IMAGES = [(piece.exposure.name, code(piece.exposure.version)) for piece in PIECES]


class Server:
    """Counts what is loaded."""

    def __init__(self) -> None:
        self.asked: list[list[str]] = []
        self.pieces = {piece.exposure.name: piece for piece in PIECES[:3]}
        self.failed: dict[str, str] = {}
        self.unusable = {NAMES[3]: "does not show the field"}

    def __call__(
        self, names: Sequence[str], field: SquareField, report: Callable[[int], None]
    ) -> FieldImages:
        report(len(names))
        self.asked.append(list(names))
        return FieldImages(
            field,
            [self.pieces[name] for name in names if name in self.pieces],
            {name: why for name, why in self.failed.items() if name in names},
            {name: why for name, why in self.unusable.items() if name in names},
        )


@pytest.fixture
def server(monkeypatch: pytest.MonkeyPatch) -> Server:
    found = Server()
    monkeypatch.setattr(module, "load_field", found)
    return found


def quiet(*_: object, **__: object) -> None:
    pass


def assert_same(one: Piece, two: Piece) -> None:
    """Compare every value, and also its kind."""
    np.testing.assert_array_equal(one.glow, two.glow, strict=True)
    assert one.unevenness == two.unevenness
    for value in fields(one.exposure):
        first, second = (getattr(piece.exposure, value.name) for piece in (one, two))
        assert type(first) is type(second), value.name
        np.testing.assert_array_equal(first, second, value.name)


def test_a_second_look_loads_nothing_and_is_the_same(server: Server):
    told = []
    first = load_pieces(IMAGES, FIELD, quiet)

    second = load_pieces(IMAGES, FIELD, lambda text, **_: told.append(text))

    assert server.asked == [NAMES]
    assert told == ["4 of 4 images are stored on this computer."]
    assert len(first.pieces) == len(second.pieces) == 3
    for one, two in zip(first.pieces, second.pieces, strict=True):
        assert_same(one, two)
    assert first.unusable == second.unusable == server.unusable


def test_the_order_does_not_depend_on_what_was_stored(server: Server):
    load_pieces([IMAGES[1]], FIELD, quiet)

    found = load_pieces(IMAGES, FIELD, quiet)

    assert server.asked == [[NAMES[1]], [NAMES[0], NAMES[2], NAMES[3]]]
    assert [piece.exposure.name for piece in found.pieces] == NAMES[:3]


def test_an_exchanged_image_is_loaded_again(server: Server):
    load_pieces(IMAGES, FIELD, quiet)

    load_pieces([(NAMES[0], code("another")), *IMAGES[1:]], FIELD, quiet)

    assert server.asked[1:] == [[NAMES[0]]]


def test_a_newer_image_than_in_the_list_is_stored_as_what_it_is(server: Server):
    listed = [(NAMES[0], code("as the list says"))]
    load_pieces(listed, FIELD, quiet)

    load_pieces([IMAGES[0]], FIELD, quiet)
    assert len(server.asked) == 1

    load_pieces(listed, FIELD, quiet)
    assert len(server.asked) == 2


def test_images_without_a_known_content_are_always_loaded(server: Server):
    unknown = [(name, None) for name in NAMES]

    load_pieces(unknown, FIELD, quiet)
    load_pieces(unknown, FIELD, quiet)

    assert server.asked == [NAMES, NAMES]


@pytest.mark.parametrize("what", ["field", "size", "software"])
def test_pieces_only_fit_to_the_same_field_and_software(
    what: str, server: Server, monkeypatch: pytest.MonkeyPatch
):
    load_pieces(IMAGES, FIELD, quiet)
    field = FIELD
    if what == "software":
        monkeypatch.setattr(module, "software_versions", lambda: {"source": "other"})
    elif what == "size":
        field = replace(FIELD, size=FIELD.size + 1)
    else:
        field = replace(FIELD, ra=FIELD.ra + 1e-9)

    load_pieces(IMAGES, field, quiet)

    assert server.asked == [NAMES, NAMES]


@pytest.mark.parametrize("share", [0, 0.3, 0.9, 0.999])
def test_a_damaged_file_is_loaded_again(share: float, server: Server, kept: Path):
    load_pieces(IMAGES, FIELD, quiet)
    files = sorted(kept.glob("pieces/*/*.npz"))
    assert len(files) == 4
    for file in files:
        data = file.read_bytes()
        file.write_bytes(data[: int(share * len(data))])

    found = load_pieces(IMAGES, FIELD, quiet)
    assert server.asked == [NAMES, NAMES]
    assert_same(found.pieces[0], PIECES[0])

    load_pieces(IMAGES, FIELD, quiet)  # and stored again
    assert len(server.asked) == 2


def test_images_that_fail_are_asked_for_again(server: Server):
    server.failed = {NAMES[2]: "no answer"}
    lost = server.pieces.pop(NAMES[2])
    assert load_pieces(IMAGES, FIELD, quiet).failed == server.failed

    server.failed, server.pieces[NAMES[2]] = {}, lost
    found = load_pieces(IMAGES, FIELD, quiet)

    assert not found.failed
    assert server.asked[1:] == [[NAMES[2]]]


def test_a_full_disk_does_not_stop_a_search(
    server: Server, kept: Path, monkeypatch: pytest.MonkeyPatch
):
    def full(*_: object, **__: object) -> None:
        raise OSError(28, "No space left on device")

    monkeypatch.setattr("faintpath.pieces.np.savez_compressed", full)
    told = []

    found = load_pieces(IMAGES, FIELD, lambda text, **_: told.append(text))

    assert len(found.pieces) == 3
    assert server.asked == [NAMES]
    assert "The images cannot be kept on this computer: [Errno 28] No space left" in told[-1]
    assert not list(kept.glob("pieces/*/*"))
