"""Give one large object to many processes without copying it for each of them.

A prepared engine can hold some gigabytes of arrays. They are written to a file once. Every
process maps the file into its memory, so the arrays exist only once in the computer.
"""

import mmap
import pickle
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

ALIGNED = 64
"""Arrays begin at multiples of this many bytes, as numpy likes it."""


@contextmanager
def shared(thing: object) -> Generator[Path]:
    """Store an object as long as the block runs, and return the folder for `load`."""
    with TemporaryDirectory(prefix="faintpath-") as name:
        folder = Path(name)
        arrays: list[pickle.PickleBuffer] = []
        rest = pickle.dumps(thing, protocol=5, buffer_callback=arrays.append)
        places = []
        with (folder / "arrays").open("wb") as file:
            for array in arrays:
                content = array.raw()
                places.append((file.tell(), content.nbytes))
                file.write(content)
                file.write(bytes(-file.tell() % ALIGNED))
            file.write(bytes(1))  # an empty file cannot be mapped
        (folder / "rest").write_bytes(pickle.dumps((rest, places)))
        yield folder


def load(folder: Path) -> Any:
    """Return the stored object. Its arrays can only be read."""
    rest, places = pickle.loads((folder / "rest").read_bytes())  # noqa: S301
    with (folder / "arrays").open("rb") as file:
        everything = memoryview(mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ))
    return pickle.loads(rest, buffers=[everything[a : a + size] for a, size in places])  # noqa: S301
