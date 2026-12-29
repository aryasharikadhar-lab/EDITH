"""EDITH v3: local instance masks and class-aware ByteTrack association.

This is separate from edith_tools.py. Scores and defaults are engineering
settings, not measured recognition accuracy. No downloads or video recording.
"""

from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from time import monotonic
from types import SimpleNamespace

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL = ROOT / "yolo11n-seg.pt"


@dataclass(frozen=True)
class TrackingSettings:
    low_score: float = 0.10
    high_score: float = 0.35
    new_score: float = 0.60
    buffer_frames: int = 30
    confirm_frames: int = 2
    smoothing: float = 0.65  # Weight of current box, not of previous box.
    reset_gap_seconds: float = 1.0

    def __post_init__(self):
        if not 0 < self.low_score < self.high_score <= self.new_score <= 1:
            raise ValueError("Scores must satisfy 0 < low < high <= new <= 1.")
        if self.buffer_frames < 1 or self.confirm_frames < 1:
            raise ValueError("Buffer and confirmation lengths must be positive.")
        if not 0 < self.smoothing <= 1 or self.reset_gap_seconds <= 0:
            raise ValueError("Invalid smoothing or reset gap.")

    def byte_options(self):
        return SimpleNamespace(
            track_high_thresh=self.high_score, track_low_thresh=self.low_score,
            new_track_thresh=self.new_score, track_buffer=self.buffer_frames,
            match_thresh=0.80, fuse_score=True,
        )


@dataclass
class Instance:
    label: str
    score: float
    track_id: int
    box: tuple
    mask: np.ndarray  # Current-frame binary mask in original picture coordinates.
    trail: tuple
    weak: bool = False

    @property
    def center(self):
        x1, y1, x2, y2 = self.box
        return ((x1 + x2) // 2, (y1 + y2) // 2)


@dataclass
class _History:
    identity: int
    box: np.ndarray
    last_frame: int
    observations: int = 0
    confirmed: bool = False
    trail: deque = field(default_factory=lambda: deque(maxlen=20))


class InstanceTracker:
    """Predict masks, then associate independently per trained object class.

    ByteTrack gets low-score boxes instead of discarding them before matching.
    Only matched observations are drawn: lost tracks retain IDs internally but
    never keep an old box or mask on the screen. IDs are temporary.
    """

    def __init__(self, model_path=DEFAULT_MODEL, classes=("scissors",), *,
                 device="cpu", image_size=640, settings=None):
        self.model_path = Path(model_path).expanduser().resolve()
        self.classes = tuple(dict.fromkeys(name.casefold().strip() for name in classes))
        if not self.classes or any(not name for name in self.classes):
            raise ValueError("Choose at least one trained model class.")
        if image_size < 160 or image_size % 32:
            raise ValueError("Image size must be a multiple of 32 and at least 160.")
        self.device = device
        self.image_size = image_size
        self.settings = settings or TrackingSettings()
        self.model = None
        self.labels = {}
        self.trackers = {}
        self.history = {}
        self.frame_number = 0
        self.next_identity = 1
        self.last_time = None
        self.last_shape = None
        self.message = "Object segmentation off."

    def configure(self, enabled):
        self.close()
        if not enabled:
            return
        if not self.model_path.is_file():
            raise FileNotFoundError(
                f"Segmentation model missing: {self.model_path}. "
                "Use a local -seg.pt model; no automatic download is attempted.")
        from ultralytics import YOLO
        model = YOLO(str(self.model_path))
        if model.task != "segment":
            raise ValueError("This model only draws boxes. Choose an instance segmentation (-seg.pt) model.")
        names = model.names
        if not isinstance(names, dict):
            names = dict(enumerate(names))
        available = {name.casefold(): (int(index), name) for index, name in names.items()}
        missing = [name for name in self.classes if name not in available]
        if missing:
            raise ValueError(f"Not trained in this model: {', '.join(missing)}. "
                             "A different display name cannot add a trained class.")
        labels = dict(available[name] for name in self.classes)
        # Warm up before opening the camera; fail early on an unsupported device.
        model.predict(np.zeros((self.image_size, self.image_size, 3), dtype=np.uint8),
                      **self.predict_options())
        self.model = model
        self.labels = labels
        self.message = "Object masks on; instrument accuracy untested."

    def predict_options(self):
        return dict(conf=self.settings.low_score, iou=0.50, imgsz=self.image_size,
                    device=self.device, verbose=False, save=False, max_det=30,
                    agnostic_nms=False, retina_masks=True)

    def _reset_association(self):
        self.trackers.clear()
        self.history.clear()
        # Never reuse a displayed ID after a reset in this process.

    def close(self):
        self.model = None
        self.labels = {}
        self._reset_association()
        self.frame_number = 0
        self.last_time = None
        self.last_shape = None
        self.message = "Object segmentation off."

    def detect(self, frame, timestamp=None):
        if self.model is None:
            return []
        result = self.model.predict(frame, classes=list(self.labels),
                                    **self.predict_options())[0]
        return self.consume(result, frame.shape[:2], timestamp)

    def consume(self, result, shape, timestamp=None):
        """Associate one real or test result; rows and masks stay paired by index."""
        from ultralytics.trackers.byte_tracker import BYTETracker

        now = monotonic() if timestamp is None else timestamp
        if not np.isfinite(now):
            raise ValueError("Timestamp must be finite.")
        if (self.last_time is not None and
                (now <= self.last_time or now - self.last_time > self.settings.reset_gap_seconds)):
            self._reset_association()
        if self.last_shape is not None and self.last_shape != tuple(shape):
            self._reset_association()
        self.last_time, self.last_shape = now, tuple(shape)
        self.frame_number += 1
        height, width = shape
        boxes = result.boxes.cpu().numpy()
        masks = result.masks
        if len(boxes) and (masks is None or len(masks.data) != len(boxes)):
            raise ValueError("Missing or mismatched instance masks; refusing to draw guessed masks.")
        valid = (np.isfinite(boxes.xyxy).all(axis=1) & np.isfinite(boxes.conf)
                 & (boxes.xyxy[:, 2] > boxes.xyxy[:, 0])
                 & (boxes.xyxy[:, 3] > boxes.xyxy[:, 1]))
        output = []
        for class_id, label in self.labels.items():
            if class_id not in self.trackers:
                self.trackers[class_id] = BYTETracker(self.settings.byte_options())
            tracker = self.trackers[class_id]
            indices = np.flatnonzero(valid & (boxes.cls == class_id))
            tracks = tracker.update(boxes[indices])  # Empty updates also age lost tracks.
            for track in tracks:
                local_index = int(track[-1])
                if not 0 <= local_index < len(indices):
                    raise ValueError("Tracker returned an invalid detection index.")
                source_index = int(indices[local_index])
                # retina_masks=True removes letterbox padding inside Ultralytics.
                # Never resize a padded mask by stretching it over the picture.
                mask = masks[source_index].cpu().numpy().data[0]
                if mask.shape != (height, width):
                    raise ValueError("Mask size differs from the camera image; native masks are required.")
                if not np.isfinite(mask).all():
                    continue
                mask = mask > 0.5
                if not mask.any():
                    continue
                raw_box = np.array(track[:4], dtype=float)
                raw_box[[0, 2]] = np.clip(raw_box[[0, 2]], 0, width - 1)
                raw_box[[1, 3]] = np.clip(raw_box[[1, 3]], 0, height - 1)
                if not np.isfinite(raw_box).all() or (raw_box[2:] <= raw_box[:2]).any():
                    continue
                key = (class_id, int(track[4]))
                state = self.history.get(key)
                if state is None:
                    state = _History(self.next_identity, raw_box, self.frame_number - 1)
                    self.next_identity += 1
                    self.history[key] = state
                gap = self.frame_number - state.last_frame
                if gap > 1:
                    state.box = raw_box
                    state.trail.clear()
                    if not state.confirmed:
                        state.observations = 0
                else:
                    weight = self.settings.smoothing
                    state.box = weight * raw_box + (1 - weight) * state.box
                state.last_frame = self.frame_number
                state.observations += 1
                state.confirmed |= state.observations >= self.settings.confirm_frames
                if not state.confirmed:
                    continue
                bounds = tuple(int(round(value)) for value in state.box)
                center = ((bounds[0] + bounds[2]) // 2, (bounds[1] + bounds[3]) // 2)
                state.trail.append(center)
                score = float(boxes.conf[source_index])
                output.append(Instance(label, score, state.identity, bounds, mask,
                                       tuple(state.trail), score < self.settings.high_score))
        self.history = {key: state for key, state in self.history.items()
                        if self.frame_number - state.last_frame <= self.settings.buffer_frames}
        return output


def instance_color(identity):
    """A repeatable color for each ID (OpenCV uses blue, green, red order)."""
    hue = np.uint8([[[int(identity * 67 % 180), 180, 245]]])
    return tuple(int(value) for value in cv2.cvtColor(hue, cv2.COLOR_HSV2BGR)[0, 0])


def draw_instances(picture, instances, show_masks=True):
    """Overlay actual per-instance pixels; keep thin tools/holes in the mask."""
    for item in instances:
        color = instance_color(item.track_id)
        if show_masks:
            pixels = picture[item.mask].astype(np.float32)
            picture[item.mask] = (pixels * 0.65 + np.array(color) * 0.35).astype(np.uint8)
            contours, _ = cv2.findContours(item.mask.astype(np.uint8),
                                           cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(picture, contours, -1, color, 1, cv2.LINE_AA)
        x1, y1, x2, y2 = item.box
        cv2.rectangle(picture, (x1, y1), (x2, y2), color, 2)
        if len(item.trail) > 1:
            cv2.polylines(picture, [np.array(item.trail, np.int32)], False, color, 2)
        label = f"{item.label}? #{item.track_id} | {item.score:.2f}"
        if item.weak:
            label += " | weak match"
        text_width = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, .45, 1)[0][0]
        x = max(0, min(x1, picture.shape[1] - text_width - 6))
        y = max(18, y1 - 7)
        cv2.rectangle(picture, (x, y - 16),
                      (min(picture.shape[1] - 1, x + text_width + 5), y + 4), (20, 20, 20), -1)
        cv2.putText(picture, label, (x + 2, y), cv2.FONT_HERSHEY_SIMPLEX,
                    .45, color, 1, cv2.LINE_AA)
