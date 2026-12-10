"""The promise of the repository, tested on its own examples.

Each example is run twice in separate processes:
  A. without interruption;
  B. killed in the middle (CRASH_AT makes the process die with os._exit, so no
     clean-up code runs, like a reclaimed machine), then started again.
The done marker of B must be byte-identical to the done marker of A.
"""
import pytest

from conftest import run_script


def crash_then_resume(script, tmp_path, crash_at):
    a, b = tmp_path / "uninterrupted", tmp_path / "killed"

    first = run_script(script, a)
    assert first.returncode == 0, first.stderr
    assert (a / "results.json").exists()

    killed = run_script(script, b, crash_at=crash_at)
    assert killed.returncode == 1, "the run should have died"
    assert "b o o m" in killed.stdout
    assert (b / "checkpoint.pt").exists(), "a checkpoint must survive the kill"
    assert not (b / "results.json").exists(), "no done marker for an unfinished run"

    resumed = run_script(script, b)
    assert resumed.returncode == 0, resumed.stderr
    assert f"[resume] continuing from epoch {crash_at + 1}" in resumed.stdout
    assert not (b / "checkpoint.pt").exists(), "the checkpoint is dropped at the end"

    assert (b / "results.json").read_bytes() == (a / "results.json").read_bytes()
    return a, b


def test_numpy_quickstart_resumes_to_the_same_result(repo, tmp_path):
    pytest.importorskip("numpy")
    a, _ = crash_then_resume(repo / "examples" / "quickstart.py", tmp_path, crash_at=6)

    # A finished run is skipped: nothing is trained twice.
    again = run_script(repo / "examples" / "quickstart.py", a)
    assert again.returncode == 0
    assert "[skip] already complete" in again.stdout


def test_pytorch_reference_resumes_to_the_same_result(repo, tmp_path):
    pytest.importorskip("torch")
    crash_then_resume(repo / "examples" / "pytorch_reference.py", tmp_path, crash_at=5)
