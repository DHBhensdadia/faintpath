"""The software a result was made with, and the computer."""

import hashlib
import json
import os
import platform
import re
from functools import cache
from importlib.metadata import distribution, requires, version
from pathlib import Path

USUAL_MEMORY = 16 * 1024**3


def software_versions() -> dict[str, str]:
    """Return the versions of faintpath, Python and every library faintpath depends on.

    The same images can give slightly different numbers with another library version, so this belongs
    to every result that is stored or published. The last value is the code of our own files.
    """
    versions = {
        "faintpath": version("faintpath"),
        "python": platform.python_version(),
    }
    for requirement in requires("faintpath") or []:
        if "extra ==" in requirement:
            continue
        name = re.split(r"[^A-Za-z0-9._-]", requirement, maxsplit=1)[0]
        versions[name] = version(name)
    return versions | {"source": code_of(Path(__file__).parent)}


@cache
def code_of(package: Path) -> str:
    """Return a short code for the content of all files of a package.

    The number of a version stays the same while the software is changed between two releases. This
    code does not: any other line in a program or value in a table gives another one.
    """
    whole = hashlib.sha256()
    for path in sorted(package.rglob("*")):
        inside = path.relative_to(package)
        if path.is_dir() or any(p.startswith((".", "__pycache__")) for p in inside.parts):
            continue
        content = path.read_bytes()
        whole.update(f"{inside.as_posix()} {len(content)}\n".encode())
        whole.update(content)
    return whole.hexdigest()[:12]


def memory() -> int:
    """Return the memory of this computer in bytes, or a usual size if the system does not tell."""
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (AttributeError, OSError, ValueError):  # for example on Windows
        return USUAL_MEMORY


def commit() -> str:
    """Return the state of the public source code that was installed.

    That is a commit, or the tag of a release if the package comes from an index. It is empty for a
    copy on this computer, because nobody else can install that one.
    """
    text = distribution("faintpath").read_text("direct_url.json")
    if text is None:
        return f"v{version('faintpath')}"
    try:
        return str(json.loads(text).get("vcs_info", {}).get("commit_id", ""))
    except (ValueError, AttributeError):
        return ""
