import signal
import time
from multiprocessing import Process, Queue, parent_process, shared_memory
from queue import Empty

import cv2
import numpy as np
from Cocoa import NSApplicationActivateIgnoringOtherApps, NSRunningApplication
from mss import mss
from Quartz import (
    CGWindowListCopyWindowInfo,
    kCGNullWindowID,
    kCGWindowListOptionOnScreenOnly,
)

shape = (240, 256)
dtype = np.uint8


def capture_latest_image_into_shared_memory(
    fps,
    emulator_name,
    shared_mem,
    queue,
    display_fps=False,
):
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    capturer = Capture(emulator_name, fps)
    capture_counter = 0
    start_time = time.time()
    img = np.ndarray(shape, dtype=dtype, buffer=shared_mem.buf)
    window_seen = False
    while True:
        capture_start_time = time.time()
        capture_counter += 1
        if display_fps and capture_counter % 100 == 0:
            actual_fps = capture_counter / (time.time() - start_time)
            print(f"Capturing at {actual_fps:.2f} FPS")
        latest = capturer.next_image
        if latest is None:
            # The emulator can take a while to open its window. Once it has been there, it was closed.
            if window_seen or not parent_process().is_alive():
                break
            continue
        window_seen = True
        # copy the latest image into the shared memory
        img[:] = latest
        queue.put(True)
        # sleep for the remaining time to achieve the desired fps
        time.sleep(max(0, 1 / fps - (time.time() - capture_start_time)))


class CaptureController:
    def __init__(self, emulator_name, fps=50, display_fps=False):
        self.shm = shared_memory.SharedMemory(create=True, size=shape[0] * shape[1] * dtype().itemsize)
        self.enabled = True
        self.queue = Queue(1)
        self.process = Process(
            target=capture_latest_image_into_shared_memory,
            args=(fps, emulator_name, self.shm, self.queue, display_fps),
        )
        self.process.start()

    def stop(self):
        self.enabled = False
        self.process.terminate()
        self.shm.close()
        self.shm.unlink()

    def has_new_image(self):
        return not self.queue.empty()

    def latest_image(self, timeout: float = 2.0):
        try:
            self.queue.get(timeout=timeout)
        except Empty:
            return None
        return np.ndarray(shape, dtype=dtype, buffer=self.shm.buf)


class Capture:
    # Heights, in points, of the FCEUX 2.8.1 window parts around the game picture.
    top_bars = 53  # title bar and menu bar
    status_bar = 22
    # The image row where the game picture starts. The templates and the vision offsets were made
    # from captures that had the menu bar above it; those rows are left black now.
    picture_top = 14

    def __init__(self, emulator_name, fps=50):
        self.fps = fps
        self.emulator_name = emulator_name
        self.enabled = True
        self.location = None
        self.last_location_check = 0
        self.location_check_interval = 0.5  # seconds
        self.max_retries = 10

    @property
    def next_image(self):
        attempts = 0
        img = self.get_screenshot()
        while img is None and attempts < self.max_retries:
            time.sleep(0.1)
            img = self.get_screenshot()
            attempts += 1
        return img

    def stop_capturing(self):
        self.enabled = False

    def _location(self, bring_to_front=False):
        wl = CGWindowListCopyWindowInfo(kCGWindowListOptionOnScreenOnly, kCGNullWindowID)
        for v in wl:
            if self.emulator_name in v.valueForKey_("kCGWindowOwnerName"):
                if v.valueForKey_("kCGWindowBounds") is None:
                    return None
                if bring_to_front:
                    pid = int(v.valueForKey_("kCGWindowOwnerPID"))
                    x = NSRunningApplication.runningApplicationWithProcessIdentifier_(pid)
                    x.activateWithOptions_(NSApplicationActivateIgnoringOtherApps)
                return {
                    "x": int(v.valueForKey_("kCGWindowBounds").valueForKey_("X")),
                    "y": int(v.valueForKey_("kCGWindowBounds").valueForKey_("Y")),
                    "height": int(v.valueForKey_("kCGWindowBounds").valueForKey_("Height")),
                    "width": int(v.valueForKey_("kCGWindowBounds").valueForKey_("Width")),
                }

    def get_screenshot(self):
        with mss() as sct:
            if time.time() - self.last_location_check > self.location_check_interval:
                self.location = self._location(False)
                self.last_location_check = time.time()
            if self.location is None:
                print("Can't find emulator window")
                return None

            mon = {
                "top": self.location["y"] + Capture.top_bars,
                "left": self.location["x"],
                "width": self.location["width"],
                "height": self.location["height"] - Capture.top_bars - Capture.status_bar,
            }

            rows = shape[0] - Capture.picture_top
            if mon["height"] < rows:
                return None
            picture = cv2.cvtColor(np.array(sct.grab(mon)), cv2.COLOR_BGR2GRAY)
            img = np.zeros(shape, dtype=dtype)
            img[Capture.picture_top :] = cv2.resize(picture, (shape[1], rows), interpolation=cv2.INTER_AREA)
            return img
