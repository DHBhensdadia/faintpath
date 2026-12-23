"""The software a result was made with."""

import platform
import re
from importlib.metadata import requires, version


def software_versions() -> dict[str, str]:
    """Return the versions of faintpath, Python and every library faintpath depends on.

    The same images can give slightly different numbers with another library version,
    so this belongs to every result that is stored or published.
    """
    versions = {"faintpath": version("faintpath"), "python": platform.python_version()}
    for requirement in requires("faintpath") or []:
        if "extra ==" in requirement:
            continue
        name = re.split(r"[^A-Za-z0-9._-]", requirement, maxsplit=1)[0]
        versions[name] = version(name)
    return versions
