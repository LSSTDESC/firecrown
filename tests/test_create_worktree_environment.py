"""Tests for the worktree environment setup script."""

from pathlib import Path
import shutil
import subprocess
from typing import NamedTuple

import pytest

SCRIPT = Path("tools/create-worktree-environment")
LOCKFILE = Path(".github/conda-lock/py3.14.conda-lock.yml")

# Each stub logs one line per call, including the build variables visible to it.
LOG_CALL = """#!/bin/sh
printf '%s|%s|%s|%s\\n' "${0##*/}" "${MAKEFLAGS-}" "${PIP_NO_CACHE_DIR-}" \\
    "$(printf '%s' "$*" | tr '\\n' ' ')" >>"$CALL_LOG"
"""
STUBS = {
    "uname": 'echo "$STUB_UNAME"\n',
    "conda-lock": (
        'mkdir -p "$3/conda-meta" "$3/bin"\n'
        'touch "$3/conda-meta/history" "$3/bin/cosmosis-configure"\n'
    ),
    "conda": 'case "$*" in *"import isitgr"*) exit "$STUB_IMPORT_STATUS" ;; esac\n',
}


class Call(NamedTuple):
    """A logged call to one of the stub commands."""

    command: str
    makeflags: str
    no_cache: str
    arguments: str


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    """Copy the script into a disposable checkout with stub commands."""
    root = Path(__file__).resolve().parents[1]
    for path in (SCRIPT, LOCKFILE):
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(root / path, tmp_path / path)
    (tmp_path / "stubs").mkdir()
    for name, body in STUBS.items():
        stub = tmp_path / "stubs" / name
        stub.write_text(LOG_CALL + body, encoding="utf-8")
        stub.chmod(0o755)
    return tmp_path


def run_setup(
    workspace: Path, system: str = "Darwin", import_status: int = 0
) -> subprocess.CompletedProcess[str]:
    """Run the setup script with only the stubs and system tools available.

    :param workspace: the disposable checkout
    :param system: the operating system name reported by ``uname``
    :param import_status: the exit status of the ``import isitgr`` check
    :returns: the completed script process
    """
    return subprocess.run(
        [workspace / SCRIPT],
        env={
            "PATH": f"{workspace / 'stubs'}:/usr/bin:/bin",
            "CALL_LOG": str(workspace / "calls.log"),
            "MAKEFLAGS": "-j4",
            "STUB_UNAME": system,
            "STUB_IMPORT_STATUS": str(import_status),
        },
        check=False,
        capture_output=True,
        text=True,
    )


def logged_calls(workspace: Path) -> list[Call]:
    """Read the calls made to the stubs.

    :param workspace: the disposable checkout
    :returns: the calls in the order they were made
    """
    log = (workspace / "calls.log").read_text(encoding="utf-8")
    return [Call(*line.split("|", 3)) for line in log.splitlines()]


@pytest.mark.parametrize(
    "system, makeflags, no_cache",
    [("Darwin", "-j4 SFFLAGS=-dynamiclib", "1"), ("Linux", "-j4", "")],
)
def test_isitgr_build_settings_apply_only_to_macos_lockfile_install(
    workspace: Path, system: str, makeflags: str, no_cache: str
) -> None:
    """Link isitgr dynamically on macOS without affecting later build steps."""
    result = run_setup(workspace, system=system)

    assert result.returncode == 0, result.stderr
    calls = logged_calls(workspace)
    (install,) = [call for call in calls if call.command == "conda-lock"]
    assert (install.makeflags, install.no_cache) == (makeflags, no_cache)
    others = [call for call in calls if call.command == "conda"]
    assert all((call.makeflags, call.no_cache) == ("-j4", "") for call in others)


def test_unimportable_isitgr_stops_setup_until_a_rerun_rebuilds(
    workspace: Path,
) -> None:
    """Never report a broken environment as ready, and reinstall it next time."""
    failed = run_setup(workspace, import_status=1)

    assert failed.returncode != 0
    assert "Cannot import isitgr" in failed.stderr
    assert "Environment ready" not in failed.stdout
    assert not (workspace / ".conda-env/.firecrown-csl-built").exists()

    repaired = run_setup(workspace)

    assert repaired.returncode == 0, repaired.stderr
    installs = [c for c in logged_calls(workspace) if c.command == "conda-lock"]
    assert len(installs) == 2
