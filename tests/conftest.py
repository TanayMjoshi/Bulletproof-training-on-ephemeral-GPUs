"""Shared helpers for the tests."""
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]


def run_script(script: Path, work_dir: Path, crash_at: int = 0, extra_args=()):
    """Run a script in a new process, the way a user would. Returns the CompletedProcess."""
    env = dict(os.environ, WORK_DIR=str(work_dir), PYTHONUNBUFFERED="1")
    env.pop("CRASH_AT", None)
    if crash_at:
        env["CRASH_AT"] = str(crash_at)
    return subprocess.run([sys.executable, str(script), *extra_args], env=env,
                          capture_output=True, text=True, timeout=600)


@pytest.fixture
def repo() -> Path:
    return REPO
