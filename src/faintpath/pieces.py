"""Pieces of images that stay on this computer, so that a second look at a place loads nothing.

Loading takes longer than a search. A piece needs only a tenth of what is loaded for it, and after
reading it back every value is the same. It is only used again if NASA has not exchanged the image,
for the same field, and by the same software.
"""

import json
import zipfile
import zlib
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import astuple, fields
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

import numpy as np

from faintpath.archive import data_folder
from faintpath.environment import software_versions
from faintpath.exposure import Exposure
from faintpath.field import FieldImages, Piece, load_field
from faintpath.image_index import code
from faintpath.pace import Progress
from faintpath.square import SquareField
from faintpath.storage import clean, used

WORKERS = 8
"""Pieces that are read or written at the same time."""
DAMAGED = (OSError, ValueError, KeyError, TypeError, EOFError, zipfile.BadZipFile, zlib.error)
"""What a file can lead to that was not written completely."""

type Stored = Piece | str
"""A piece, or the reason why an image cannot be used for this field."""


def load_pieces(
    images: Sequence[tuple[str, int | None]], field: SquareField, say: Callable[..., None]
) -> FieldImages:
    """Return the pieces of many images as `load_field` does. What is stored is not loaded again.

    Parameters
    ----------
    images
        Name of each image and the code of its content. If the code is not known, the image is
        always loaded.
    field
        The area of the sky.
    say
        Function that tells the user something.
    """
    folder = _folder(field)
    known = {name: number for name, number in images if number is not None}
    with ThreadPoolExecutor(WORKERS) as pool:
        stored = pool.map(lambda name: _read(folder, name, known[name]), known)
        found = {name: piece for name, piece in zip(known, stored, strict=True) if piece}
        missing = [name for name, _ in images if name not in found]
        failed = {}
        if found:
            used(folder)
            say(f"{len(found)} of {len(images)} images are stored on this computer.")
        if missing:
            loaded = load_field(missing, field, Progress(len(missing), field.size, say))
            failed = loaded.failed
            new: dict[str, Stored] = {piece.exposure.name: piece for piece in loaded.pieces}
            new |= loaded.unusable
            found |= new
            try:
                list(pool.map(lambda name: _write(folder, name, known.get(name), new[name]), new))
            except OSError as problem:
                say(f"The images cannot be kept on this computer: {problem}")
    clean()
    inside = {name: found[name] for name, _ in images if name in found}
    return FieldImages(
        field,
        [piece for piece in inside.values() if isinstance(piece, Piece)],
        failed,
        {name: reason for name, reason in inside.items() if isinstance(reason, str)},
    )


def _folder(field: SquareField) -> Path:
    """Return the folder for a field and the software that is running."""
    text = json.dumps([astuple(field), software_versions()], sort_keys=True)
    return data_folder() / "pieces" / sha256(text.encode()).hexdigest()[:16]


def _file(folder: Path, name: str, number: int) -> Path:
    return folder / f"{sha256(f'{name} {number}'.encode()).hexdigest()[:16]}.npz"


def _read(folder: Path, name: str, number: int) -> Stored | None:
    try:
        path = _file(folder, name, number)
        with path.open("rb") as opened, np.load(opened, allow_pickle=False) as file:
            values = {key: file[key] for key in file.files}
        if values["name"].item() != name:
            return None
        if "reason" in values:
            return str(values["reason"])
        glow, uneven = values.pop("glow"), float(values.pop("unevenness"))
        exposure = Exposure(**{k: v.item() if v.ndim == 0 else v for k, v in values.items()})
        return Piece(exposure, glow, uneven)
    except DAMAGED:
        return None


def _write(folder: Path, name: str, number: int | None, found: Stored) -> None:
    if isinstance(found, Piece):
        exposure = found.exposure
        # The list of images can be some days old. The server tells which content we really have.
        number = code(exposure.version) if exposure.version else number
        values: dict[str, Any] = {f.name: getattr(exposure, f.name) for f in fields(exposure)}
        values |= {"glow": found.glow, "unevenness": found.unevenness}
    else:
        values = {"name": name, "reason": found}
    if number is None:
        return
    folder.mkdir(parents=True, exist_ok=True)
    path = _file(folder, name, number)
    with NamedTemporaryFile(dir=folder, delete=False) as unfinished:
        try:
            np.savez_compressed(unfinished, allow_pickle=False, **values)
        except OSError:
            Path(unfinished.name).unlink()
            raise
    Path(unfinished.name).replace(path)
