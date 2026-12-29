"""Read the newest camera picture instead of building a slow video queue."""

from threading import Condition, Event, Thread
from time import monotonic
import warnings

import cv2


class LatestCamera:
    def __init__(self, index=0):
        self.capture = cv2.VideoCapture(index)
        if not self.capture.isOpened():
            self.capture.release()
            raise RuntimeError("Camera unavailable. Check macOS camera permission and close other camera apps.")
        self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # Some camera drivers ignore this.
        self.condition = Condition()
        self.stop = Event()
        self.latest = None
        self.sequence = 0
        self.consumed = 0
        self.dropped = 0
        self.error = None
        self.worker = Thread(target=self._read, name="edith-camera", daemon=True)
        self.worker.start()

    def _read(self):
        try:
            while not self.stop.is_set():
                success, frame = self.capture.read()
                if not success:
                    raise RuntimeError("Camera stopped returning pictures.")
                with self.condition:
                    self.latest = (frame, monotonic())
                    self.sequence += 1
                    self.condition.notify_all()
        except Exception as error:
            with self.condition:
                self.error = error
                self.condition.notify_all()
        finally:
            self.capture.release()

    def read(self, timeout=5.0):
        with self.condition:
            ready = self.condition.wait_for(
                lambda: self.sequence > self.consumed or self.error is not None or self.stop.is_set(),
                timeout=timeout)
            if self.error is not None:
                raise RuntimeError(str(self.error)) from self.error
            if not ready:
                raise TimeoutError("Timed out waiting for a new camera picture.")
            if self.stop.is_set():
                return None
            self.dropped += max(0, self.sequence - self.consumed - 1)
            self.consumed = self.sequence
            return self.latest

    def close(self):
        self.stop.set()
        with self.condition:
            self.condition.notify_all()
        self.worker.join(timeout=2.0)
        if self.worker.is_alive():
            warnings.warn("Camera driver is still finishing a read; it will release when the read returns.")
