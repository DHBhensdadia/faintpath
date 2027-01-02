"""Keep what can be loaded again below a limit, so that it does not fill the disk of the user."""

import os
import shutil
from contextlib import suppress
from pathlib import Path

from faintpath.archive import data_folder

LIMIT = 1_000_000_000
"""Bytes for pieces of images and stars. A field of 8 arcminutes with 230 images has about 60 million."""
FREE = 3_000_000_000
"""Bytes of the disk that stay free. If there is less, stored things are deleted earlier."""
KINDS = "pieces/*", "ztf/*", "gaia/*/*/*.npz"
"""What is deleted together: all images of one field, or the stars of one cell of the sky."""


def used(path: Path) -> None:
    """Remember that something stored was used just now."""
    with suppress(OSError):
        os.utime(path)


def clean() -> int:
    """Delete what was not used for the longest time, until the rest is below the limit.

    Returns how many bytes were deleted. Results are never touched.
    """
    folder = data_folder()
    stored = []
    for kind in KINDS:
        for path in folder.glob(kind):
            with suppress(OSError):  # another program may delete it at the same moment
                stored.append((path.lstat().st_mtime, _size(path), path))
    total = before = sum(size for _, size, _ in stored)
    room = min(LIMIT, total + shutil.disk_usage(folder).free - FREE) if stored else 0
    for _, size, path in sorted(stored):
        if total <= room:
            break
        with suppress(OSError):
            if path.is_dir() and not path.is_symlink():
                shutil.rmtree(path)
            else:
                path.unlink()
            total -= size
    return before - total


def _size(path: Path) -> int:
    if not path.is_dir() or path.is_symlink():
        return path.lstat().st_size
    return sum(file.lstat().st_size for file in path.iterdir())
