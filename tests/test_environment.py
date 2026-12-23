import platform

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

    assert list(versions) == ["faintpath", "python", "numpy", "astropy", "s3fs"]
    assert versions["astropy"] == "version of astropy"
