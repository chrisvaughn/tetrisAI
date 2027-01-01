"""The capture without an emulator: following the window, and handing over pictures."""

import threading
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("ScreenCaptureKit", reason="emulator deps are macOS-only (uv sync --extra macOS)")

from emulator import capture  # noqa: E402

PICTURE = np.full((400, 500), 200, dtype=np.uint8)


def window(number, width, height):
    size = SimpleNamespace(width=width, height=height)
    return SimpleNamespace(windowID=lambda: number, frame=lambda: SimpleNamespace(size=size))


@pytest.fixture
def make_capture(monkeypatch):
    """Returns a function that makes a Capture which finds the given windows, one per check, and the
    list of streams it started."""

    def make(windows):
        windows = list(windows)
        started = []
        all_seen = threading.Event()

        def find_window(self):
            if not windows:
                all_seen.set()
                self._stopped.set()
                return None
            return windows.pop(0)

        def start_stream(self, found, width, height):
            self._stream = (found.windowID(), width, height)
            started.append(self._stream)

        def stop_stream(self):
            self._stream = None

        monkeypatch.setattr(capture.Capture, "window_check_interval", 0)
        monkeypatch.setattr(capture.Capture, "_find_window", find_window)
        monkeypatch.setattr(capture.Capture, "_start_stream", start_stream)
        monkeypatch.setattr(capture.Capture, "_stop_stream", stop_stream)
        made = capture.Capture("fceux")
        assert all_seen.wait(5)
        made._watcher.join(5)
        return made, started

    return make


def test_waits_for_the_window_and_follows_its_size(make_capture):
    growing, open_ = window(7, 505, 481), window(7, 499, 475)
    _, started = make_capture([None, None, growing, open_, open_, None, open_])
    assert started == [(7, 505, 481), (7, 499, 475), (7, 499, 475)]


def test_each_picture_is_returned_once(make_capture):
    made, _ = make_capture([])
    assert made.latest_image(timeout=0) is None
    made._stream = "current"
    made._receive("current", PICTURE)
    image = made.latest_image(timeout=0)
    assert image.shape == capture.shape
    assert not image[: capture.Capture.picture_top].any()
    assert (image[capture.Capture.picture_top :] == 200).all()
    assert made.latest_image(timeout=0) is None
    assert made.get_screenshot() is image


def test_waiting_ends_when_a_picture_arrives(make_capture):
    made, _ = make_capture([])
    made._stream = "current"
    threading.Timer(0.05, made._receive, ("current", PICTURE)).start()
    assert made.latest_image(timeout=5) is not None


def test_pictures_of_an_old_window_size_are_ignored(make_capture):
    made, _ = make_capture([])
    made._stream = "current"
    made._receive("before the resize", PICTURE)
    assert made.latest_image(timeout=0) is None
