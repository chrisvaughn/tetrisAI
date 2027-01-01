"""Only one program may drive FCEUX at a time (no emulator is started here)."""

import subprocess
import sys

import pytest

pytest.importorskip("Cocoa", reason="emulator deps are macOS-only (uv sync --extra macOS)")

from emulator import fceux  # noqa: E402


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    """Own lock file, a process name nobody uses, and a failure if anything tries to open a window."""
    monkeypatch.setattr(fceux, "LOCK_FILE", str(tmp_path / "lock"))
    monkeypatch.setattr(fceux, "FCEUX_NAME", "no-such-fceux")

    def no_launch(*args, **kwargs):
        raise AssertionError("tried to start the emulator")

    monkeypatch.setattr(fceux.FCEUXEmulator, "_launch", no_launch)
    monkeypatch.setattr(fceux, "CaptureController", no_launch)


def test_second_claim_is_refused_until_the_first_ends():
    first = fceux._claim_emulator()
    with pytest.raises(RuntimeError, match="already driving"):
        fceux.FCEUXEmulator()
    first.close()
    fceux._claim_emulator().close()


def test_refused_while_another_process_holds_the_lock():
    code = (
        f"import fcntl; f = open({fceux.LOCK_FILE!r}, 'a'); fcntl.flock(f, fcntl.LOCK_EX); "
        "print('held', flush=True); input()"
    )
    with subprocess.Popen([sys.executable, "-c", code], stdin=subprocess.PIPE, stdout=subprocess.PIPE) as other:
        assert other.stdout.readline().strip() == b"held"
        with pytest.raises(RuntimeError, match="already driving"):
            fceux.FCEUXEmulator()
        other.communicate(b"\n")
    fceux._claim_emulator().close()  # a program that ends, even by crashing, frees the lock


@pytest.mark.parametrize("pgrep_result", [0, 2])
def test_refused_if_fceux_is_open_or_unknown(monkeypatch, pgrep_result):
    result = subprocess.CompletedProcess([], pgrep_result)
    monkeypatch.setattr(fceux.subprocess, "run", lambda *args, **kwargs: result)
    with pytest.raises(RuntimeError, match="already open"):
        fceux.FCEUXEmulator()
