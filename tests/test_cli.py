import subprocess
import sys
from pathlib import Path

import pytest

import faintpath
from faintpath.cli import main


def test_version_shows_what_a_report_needs(capsys: pytest.CaptureFixture[str]):
    assert main(["--version"]) == 0

    assert f"faintpath {faintpath.__version__}\npython " in capsys.readouterr().out


def test_help_is_shown_without_arguments(capsys: pytest.CaptureFixture[str]):
    assert main([]) == 0

    assert "usage: faintpath" in capsys.readouterr().out


def test_command_is_installed():
    command = Path(sys.executable).with_name("faintpath")

    result = subprocess.run([command, "--version"], capture_output=True, text=True, check=True)

    assert result.stdout.startswith("faintpath ")
