"""Captures the emulator window with ScreenCaptureKit.

macOS hands over every new picture of the window as soon as it is composited. Taking screenshots
instead takes longer than a NES frame each, which delays every piece by one to two frames.
"""

import threading

import CoreMedia
import cv2
import numpy as np
import objc
import Quartz
import ScreenCaptureKit as SCK
from Foundation import NSObject

shape = (240, 256)
dtype = np.uint8

_READ_ONLY = 1  # kCVPixelBufferLock_ReadOnly


class _StreamOutput(NSObject, protocols=[objc.protocolNamed("SCStreamOutput")]):
    """Receives the pictures, on a thread of macOS."""

    def stream_didOutputSampleBuffer_ofType_(self, stream, sample, kind):
        try:
            picture = _gray_picture(sample)
            if picture is not None:
                self.capture._receive(stream, picture)
        except Exception as e:  # must not reach macOS, which would end the program
            print(f"Capture error: {e!r}")


def _gray_picture(sample):
    buffer = CoreMedia.CMSampleBufferGetImageBuffer(sample)
    if buffer is None:
        return None  # only says that nothing changed
    Quartz.CVPixelBufferLockBaseAddress(buffer, _READ_ONLY)
    try:
        height, width = Quartz.CVPixelBufferGetHeight(buffer), Quartz.CVPixelBufferGetWidth(buffer)
        stride = Quartz.CVPixelBufferGetBytesPerRow(buffer)
        data = Quartz.CVPixelBufferGetBaseAddress(buffer).as_buffer(height * stride)
        bgra = np.frombuffer(data, dtype).reshape(height, stride)[:, : width * 4].reshape(height, width, 4)
        return cv2.cvtColor(bgra, cv2.COLOR_BGRA2GRAY)
    finally:
        Quartz.CVPixelBufferUnlockBaseAddress(buffer, _READ_ONLY)


class Capture:
    """The newest picture of the emulator's window, as a 256x240 grayscale image."""

    # Heights, in points, of the FCEUX 2.8.1 window parts around the game picture.
    top_bars = 53  # title bar and menu bar
    status_bar = 22
    # The image row where the game picture starts. The templates and the vision offsets were made
    # from captures that had the menu bar above it; those rows are left black now.
    picture_top = 14
    window_check_interval = 0.5  # seconds

    def __init__(self, emulator_name):
        # ScreenCaptureKit ends the program if nothing has connected it to the window server before.
        Quartz.CGMainDisplayID()
        self.emulator_name = emulator_name.lower()
        self._changed = threading.Condition()
        self._image = None
        self._is_new = False
        self._stream = None
        self._window = None  # (id, width, height) of the window being captured
        self._stopped = threading.Event()
        self._output = _StreamOutput.alloc().init()
        self._output.capture = self
        self._watcher = threading.Thread(target=self._watch_window, daemon=True)
        self._watcher.start()

    def latest_image(self, timeout: float = 2.0):
        """Waits for a picture that was not returned before. None if there is none in time."""
        with self._changed:
            if not self._changed.wait_for(lambda: self._is_new, timeout):
                return None
            self._is_new = False
            return self._image

    def get_screenshot(self):
        """The newest picture, without waiting. None while there is no window."""
        with self._changed:
            return self._image

    def stop(self):
        self._stopped.set()
        self._watcher.join(timeout=5)
        self._stop_stream()

    def _receive(self, stream, picture):
        rows = shape[0] - Capture.picture_top
        if picture.shape[0] < rows:
            return
        image = np.zeros(shape, dtype=dtype)
        image[Capture.picture_top :] = cv2.resize(picture, (shape[1], rows), interpolation=cv2.INTER_AREA)
        with self._changed:
            if stream is not self._stream:
                return  # from before the window changed
            self._image = image
            self._is_new = True
            self._changed.notify_all()

    def _watch_window(self):
        """Starts capturing when the window opens, and again whenever its size changes: it grows
        while it opens, and a wrong size shifts the whole picture."""
        while not self._stopped.is_set():
            try:
                window = self._find_window()
                found = None
                if window is not None:
                    size = window.frame().size
                    found = (window.windowID(), int(size.width), int(size.height))
                if found != self._window:
                    self._stop_stream()
                    if window is not None:
                        self._start_stream(window, found[1], found[2])
                    self._window = found
            except Exception as e:
                print(f"Capture error: {e}")
            self._stopped.wait(Capture.window_check_interval)

    def _find_window(self):
        content = _wait_for(
            lambda done: (
                SCK.SCShareableContent.getShareableContentExcludingDesktopWindows_onScreenWindowsOnly_completionHandler_(
                    True, True, done
                )
            )
        )
        windows = []
        for window in content.windows():
            app = window.owningApplication()
            if app is not None and self.emulator_name in (app.applicationName() or "").lower():
                windows.append(window)
        # The game's window, not a dialog or a menu.
        return max(windows, key=lambda w: w.frame().size.width * w.frame().size.height, default=None)

    def _start_stream(self, window, width, height):
        rows = height - Capture.top_bars - Capture.status_bar
        if rows < shape[0] - Capture.picture_top:
            return  # still opening
        config = SCK.SCStreamConfiguration.alloc().init()
        config.setSourceRect_(((0, Capture.top_bars), (width, rows)))
        config.setWidth_(width)
        config.setHeight_(rows)
        config.setPixelFormat_(Quartz.kCVPixelFormatType_32BGRA)
        config.setShowsCursor_(False)
        config.setQueueDepth_(3)
        config.setMinimumFrameInterval_(CoreMedia.CMTimeMake(1, 240))  # no limit in practice
        window_only = SCK.SCContentFilter.alloc().initWithDesktopIndependentWindow_(window)
        stream = SCK.SCStream.alloc().initWithFilter_configuration_delegate_(window_only, config, None)
        added, error = stream.addStreamOutput_type_sampleHandlerQueue_error_(
            self._output, SCK.SCStreamOutputTypeScreen, None, None
        )
        if not added:
            raise RuntimeError(error)
        with self._changed:
            self._stream = stream
        _wait_for(stream.startCaptureWithCompletionHandler_)

    def _stop_stream(self):
        with self._changed:
            stream, self._stream = self._stream, None
            self._image = None
            self._is_new = False
        if stream is not None:
            stopped = threading.Event()
            # An error only means that it has already stopped, as when the window was closed.
            stream.stopCaptureWithCompletionHandler_(lambda error: stopped.set())
            stopped.wait(2)


def _wait_for(start, timeout=5.0):
    """Calls start(done) and returns what ScreenCaptureKit passes to done, or raises its error."""
    finished = threading.Event()
    results = []

    def done(*args):
        results.extend(args)
        finished.set()

    start(done)
    if not finished.wait(timeout):
        raise TimeoutError("ScreenCaptureKit did not answer")
    *values, error = results
    if error is not None:
        raise RuntimeError(f"{error.localizedDescription()} (is Screen Recording allowed for this terminal?)")
    return values[0] if values else None
