"""The capture loop must survive an emulator that is slow to open its window (no emulator needed)."""

from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("Cocoa", reason="emulator deps are macOS-only (uv sync --extra macOS)")

from emulator import capture  # noqa: E402


def run_capture(monkeypatch, images, parent_alive=True):
    """Runs the loop until it gives up; `images` are what the screen shows. Returns (frames sent, images left)."""
    images = list(images)

    class FakeCapture:
        def __init__(self, *args):
            pass

        @property
        def next_image(self):
            return images.pop(0)

    sent = []
    monkeypatch.setattr(capture, "Capture", FakeCapture)
    monkeypatch.setattr(capture.signal, "signal", lambda *args: None)
    monkeypatch.setattr(capture, "parent_process", lambda: SimpleNamespace(is_alive=lambda: parent_alive))
    memory = SimpleNamespace(buf=bytearray(capture.shape[0] * capture.shape[1]))
    capture.capture_latest_image_into_shared_memory(1000, "fceux", memory, SimpleNamespace(put=sent.append))
    return len(sent), len(images)


PICTURE = np.ones(capture.shape, dtype=capture.dtype)


def test_waits_for_a_window_that_opens_late_and_stops_when_it_closes(monkeypatch):
    assert run_capture(monkeypatch, [None, None, None, PICTURE, PICTURE, None, PICTURE]) == (2, 1)


def test_stops_waiting_when_the_game_process_is_gone(monkeypatch):
    assert run_capture(monkeypatch, [None, PICTURE], parent_alive=False) == (0, 1)
