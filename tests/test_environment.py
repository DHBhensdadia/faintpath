import platform
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

import faintpath
from faintpath import environment


def test_names_faintpath_and_python_first():
    versions = environment.software_versions()

    assert list(versions)[:2] == ["faintpath", "python"]
    assert versions["faintpath"] == faintpath.__version__
    assert versions["python"] == platform.python_version()


def test_lists_required_libraries_but_not_optional_ones(monkeypatch: pytest.MonkeyPatch):
    declared = ["numpy>=2.3", "astropy[recommended]~=8.0", "s3fs", 'plots==1.0; extra == "plots"']
    monkeypatch.setattr(environment, "requires", lambda _: declared)
    monkeypatch.setattr(environment, "version", lambda name: f"version of {name}")

    versions = environment.software_versions()

    assert list(versions) == ["faintpath", "python", "numpy", "astropy", "s3fs", "source"]
    assert versions["astropy"] == "version of astropy"


def test_every_change_of_the_software_gives_another_code(tmp_path: Path):
    def package(name: str, files: dict[str, bytes]) -> str:
        for path, content in files.items():
            file = tmp_path / name / path
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_bytes(content)
        return environment.code_of(tmp_path / name)

    files = {"search.py": b"LEVEL = 5", "data/table.bin": b"\x00\x01", "empty.py": b""}
    usual = package("usual", files)

    assert package("again", dict(reversed(files.items()))) == usual
    traces = {"__pycache__/search.pyc": b"1", ".DS_Store": b"2"}
    assert package("used", files | traces) == usual
    others = [
        files | {"search.py": b"LEVEL = 6"},
        files | {"data/table.bin": b"\x00\x02"},
        files | {"more.py": b""},
        {name: content for name, content in files.items() if name != "empty.py"},
        {"search.py": b"LEVEL = 5data", "data/table.bin": b"\x00\x01", "empty.py": b""},
        {"empty.py": b"LEVEL = 5", "data/table.bin": b"\x00\x01", "search.py": b""},
    ]
    codes = [package(f"other {k}", other) for k, other in enumerate(others)]
    assert len({usual, *codes}) == 7


def test_the_software_that_runs_has_a_code():
    assert re.fullmatch("[0-9a-f]{12}", environment.software_versions()["source"])


@pytest.mark.parametrize(
    ("origin", "state"),
    [
        ('{"url": "https://github.com", "vcs_info": {"commit_id": "abc"}}', "abc"),
        ('{"url": "file:///home", "dir_info": {}}', ""),
        (None, f"v{faintpath.__version__}"),
        ("[]", ""),
        ("damaged", ""),
    ],
)
def test_the_state_of_the_public_code(
    origin: str | None, state: str, monkeypatch: pytest.MonkeyPatch
):
    installed = SimpleNamespace(read_text=lambda _: origin)
    monkeypatch.setattr(environment, "distribution", lambda _: installed)

    assert environment.commit() == state


def test_knows_the_memory_of_the_computer(monkeypatch: pytest.MonkeyPatch):
    assert 1e9 < environment.memory() < 1e14

    monkeypatch.delattr(environment.os, "sysconf")

    assert environment.memory() == environment.USUAL_MEMORY
