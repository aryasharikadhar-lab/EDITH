"""General scissors detection and temporary video tracking with local YOLO11.

Only selected, already-trained object categories are allowed. Surgical subtype
labels are removed because we have no instrument-specific evaluation for them.
Scissors detection is still untested on the user's instruments. No downloads,
recording, or image uploads are performed by this module.
"""

from collections import deque
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
CATEGORIES_PATH = ROOT / "tool_categories.json"
MODEL_PATH = ROOT / "yolo11n.pt"
DEFAULT_CONFIDENCE = 0.60


def load_categories():
    categories = json.loads(CATEGORIES_PATH.read_text())
    if not isinstance(categories, list) or not categories:
        raise ValueError("Tool categories must be a nonempty list.")
    for category in categories:
        if not isinstance(category, dict) or any(
            not isinstance(category.get(key), str) or not category[key].strip()
            for key in ("label", "model_class")
        ):
            raise ValueError("Every tool needs a label and a trained model class.")
        if category["label"].casefold() != category["model_class"].casefold():
            raise ValueError("Display labels must match trained classes; no surgical relabeling.")
    for key in ("label", "model_class"):
        if len({category[key] for category in categories}) != len(categories):
            raise ValueError(f"Duplicate tool {key}.")
    return categories


@dataclass
class ToolGuess:
    label: str
    score: float
    box: tuple
    track_id: int | None
    trail: tuple = ()

    @property
    def center(self):
        x1, y1, x2, y2 = self.box
        return ((x1 + x2) // 2, (y1 + y2) // 2)


class ToolTracker:
    """Keep tool failures isolated so the existing hand demo can keep running."""

    def __init__(self, confidence=DEFAULT_CONFIDENCE):
        if not 0 < confidence <= 1:
            raise ValueError("Tool confidence must be above 0 and at most 1.")
        self.confidence = confidence
        self.model = None
        self.categories = load_categories()
        self.labels_by_class = {}
        self.message = "Tools off. Press T to enable."
        self.frame_number = 0
        self.trails = {}

    def configure(self, enabled):
        self.close()
        if not enabled:
            self.message = "Tools off. Press T to enable."
            return
        try:
            if not MODEL_PATH.is_file():
                raise FileNotFoundError(f"Local object model missing: {MODEL_PATH}. No download attempted.")
            from ultralytics import YOLO

            model = YOLO(str(MODEL_PATH))
            names = model.names
            if not isinstance(names, dict):
                names = dict(enumerate(names))
            trained_classes = {name: index for index, name in names.items()}
            labels = {}
            for category in self.categories:
                name = category["model_class"]
                if name not in trained_classes:
                    raise ValueError(f"{name!r} is not a trained class in the local model.")
                labels[trained_classes[name]] = category["label"]
            self.labels_by_class = labels
            self.model = model
            self.message = "Scissors only; accuracy untested."
            print(f"General object tracking enabled: {', '.join(labels.values())}. "
                  "Instrument accuracy is untested.", flush=True)
        except Exception as error:
            self.message = "Tools unavailable. See terminal."
            print(f"{self.message} {error}", flush=True)

    def detect(self, frame):
        if self.model is None:
            return []
        try:
            result = self.model.track(
                frame, persist=True, tracker="bytetrack.yaml", conf=self.confidence,
                classes=list(self.labels_by_class),
                imgsz=640, device="cpu", verbose=False, save=False, max_det=30,
                agnostic_nms=True,
            )[0]
            self.frame_number += 1
            guesses = []
            boxes = result.boxes
            if boxes is not None:
                boxes = boxes.cpu().numpy()
                coordinates = boxes.xyxy
                scores = boxes.conf
                classes = boxes.cls
                ids = boxes.id if boxes.id is not None else [None] * len(boxes)
                height, width = frame.shape[:2]
                for box, score, class_id, track_id in zip(coordinates, scores, classes, ids):
                    if (not np.isfinite(box).all() or not np.isfinite(score)
                            or score < self.confidence):
                        continue
                    class_id = int(class_id)
                    if class_id not in self.labels_by_class:
                        continue
                    x1, y1, x2, y2 = map(int, box)
                    bounds = (max(0, min(width - 1, x1)), max(0, min(height - 1, y1)),
                              max(0, min(width - 1, x2)), max(0, min(height - 1, y2)))
                    if bounds[2] <= bounds[0] or bounds[3] <= bounds[1]:
                        continue
                    identity = None if track_id is None else int(track_id)
                    guess = ToolGuess(self.labels_by_class[class_id], float(score),
                                      bounds, identity)
                    if identity is not None:
                        trail, _ = self.trails.get(identity, (deque(maxlen=20), 0))
                        trail.append(guess.center)
                        self.trails[identity] = (trail, self.frame_number)
                        guess.trail = tuple(trail)
                    guesses.append(guess)
            # Never draw stale boxes when a tool is no longer detected.
            self.trails = {key: value for key, value in self.trails.items()
                           if self.frame_number - value[1] <= 30}
            return guesses
        except Exception as error:
            self.close()
            self.message = "Tools stopped. Hands still active."
            print(f"{self.message} {error}", flush=True)
            return []

    def close(self):
        self.model = None
        self.labels_by_class.clear()
        self.trails.clear()
        self.frame_number = 0
