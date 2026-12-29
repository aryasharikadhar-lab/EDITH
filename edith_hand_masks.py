"""Learned, per-hand pixel masks. No landmark hull or box is used as a mask.

The local ONNX model is NightingaleCen's YOLO26m-seg-hand (AGPL-3.0).
MediaPipe points only locate an image crop; the model predicts its pixels.
"""

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


DEFAULT_HAND_MASK_MODEL = Path(__file__).resolve().parent / "models/hand-segmentation.onnx"
INPUT_SIZE = 224


@dataclass
class HandMask:
    mask: np.ndarray
    score: float
    side: str


def hand_crop(frame, landmarks):
    """Return a padded square, its top-left origin, and palm anchor points."""
    height, width = frame.shape[:2]
    xy = np.array([(point.x * width, point.y * height) for point in landmarks], dtype=float)
    if xy.shape != (21, 2) or not np.isfinite(xy).all():
        return None
    # Reject implausible coordinates instead of allocating an enormous crop.
    if (xy[:, 0] < -width).any() or (xy[:, 0] > 2 * width).any():
        return None
    if (xy[:, 1] < -height).any() or (xy[:, 1] > 2 * height).any():
        return None
    low, high = xy.min(axis=0), xy.max(axis=0)
    size = int(np.ceil(max(high - low) * 1.4))
    if size < 12 or size > 2 * max(height, width):
        return None
    left, top = np.floor((low + high) / 2 - size / 2).astype(int)
    right, bottom = left + size, top + size
    x1, y1 = max(0, left), max(0, top)
    x2, y2 = min(width, right), min(height, bottom)
    if x2 <= x1 or y2 <= y1:
        return None
    crop = np.full((size, size, 3), 114, dtype=np.uint8)
    crop[y1-top:y2-top, x1-left:x2-left] = frame[y1:y2, x1:x2]
    # Anchors choose the intended hand when another hand enters the same crop.
    # They do not draw, fill, or otherwise manufacture a foreground region.
    anchors = (xy[[0, 5, 9, 13, 17]] - (left, top)) / size
    return crop, (int(left), int(top)), anchors


def decode_hand(outputs, anchors, score_cutoff=.45):
    """Decode the model's mask coefficients and select the intended hand."""
    predictions, prototypes = outputs
    if (predictions.shape != (1, 300, 38) or prototypes.shape != (1, 32, 56, 56)):
        raise ValueError("Unexpected hand model outputs; use the documented hand ONNX model.")
    rows = predictions[0]
    eligible = np.flatnonzero(np.isfinite(rows).all(axis=1) & (rows[:, 4] >= score_cutoff)
                             & (rows[:, 5] == 0))
    best = None
    best_rank = -1.0
    anchor_pixels = np.clip(np.rint(anchors * (INPUT_SIZE - 1)).astype(int), 0, INPUT_SIZE - 1)
    # Limit work on malformed or unusually crowded outputs.
    eligible = sorted(eligible, key=lambda index: rows[index, 4], reverse=True)[:6]
    for index in eligible:
        row = rows[index]
        box = np.clip(row[:4], 0, INPUT_SIZE)
        if box[2] <= box[0] or box[3] <= box[1]:
            continue
        logits = (row[6:] @ prototypes[0].reshape(32, -1)).reshape(56, 56)
        # A zero logit is the 0.5 probability boundary. Resize learned logits,
        # then threshold; no convex hull and no filled detection rectangle.
        logits = cv2.resize(logits, (INPUT_SIZE, INPUT_SIZE), interpolation=cv2.INTER_LINEAR)
        yy, xx = np.ogrid[:INPUT_SIZE, :INPUT_SIZE]
        mask = ((logits > 0) & (xx >= box[0]) & (xx < box[2])
                & (yy >= box[1]) & (yy < box[3]))
        if not mask.any():
            continue
        support = float(mask[anchor_pixels[:, 1], anchor_pixels[:, 0]].mean())
        if support < .2:
            continue
        rank = support + float(row[4]) * .25
        if rank > best_rank:
            best_rank = rank
            best = (mask, float(row[4]))
    return best


def project_mask(small_mask, origin, crop_size, frame_shape):
    """Map a model mask back to the current frame, trimming outside padding."""
    height, width = frame_shape
    left, top = origin
    result = np.zeros((height, width), dtype=bool)
    x1, y1 = max(0, left), max(0, top)
    x2, y2 = min(width, left + crop_size), min(height, top + crop_size)
    if x2 > x1 and y2 > y1:
        mask = cv2.resize(small_mask.astype(np.uint8), (crop_size, crop_size),
                          interpolation=cv2.INTER_NEAREST) > 0
        result[y1:y2, x1:x2] = mask[y1-top:y2-top, x1-left:x2-left]
    return result


class HandSegmenter:
    def __init__(self, model_path=DEFAULT_HAND_MASK_MODEL):
        path = Path(model_path)
        if not path.is_file():
            raise FileNotFoundError(f"Hand segmentation model missing: {path}")
        try:
            import onnxruntime as ort
        except ImportError as error:
            raise RuntimeError("Install the added dependency with: .venv/bin/python -m pip install -r requirements_v4.txt") from error
        ort.disable_telemetry_events()
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        options.inter_op_num_threads = 1
        options.log_severity_level = 3
        self.session = ort.InferenceSession(str(path), sess_options=options,
                                            providers=["CPUExecutionProvider"])
        inputs = self.session.get_inputs()
        if len(inputs) != 1 or inputs[0].shape != [1, 3, INPUT_SIZE, INPUT_SIZE]:
            raise ValueError("Incorrect hand model input dimensions.")
        self.input_name = inputs[0].name
        self.session.run(None, {self.input_name: np.zeros((1, 3, INPUT_SIZE, INPUT_SIZE), np.float32)})

    def detect(self, frame, hand_result):
        masks = []
        for index, landmarks in enumerate(hand_result.hand_landmarks):
            region = hand_crop(frame, landmarks)
            if region is None:
                continue
            crop, origin, anchors = region
            rgb = cv2.cvtColor(cv2.resize(crop, (INPUT_SIZE, INPUT_SIZE)), cv2.COLOR_BGR2RGB)
            tensor = np.ascontiguousarray(rgb.transpose(2, 0, 1)[None], dtype=np.float32) / 255
            decoded = decode_hand(self.session.run(None, {self.input_name: tensor}), anchors)
            if decoded is None:
                continue
            mask, score = decoded
            full_mask = project_mask(mask, origin, crop.shape[0], frame.shape[:2])
            if not full_mask.any():
                continue
            # Avoid painting the same pixels twice when hand crops overlap.
            duplicate = any(np.count_nonzero(full_mask & other.mask) /
                            max(1, np.count_nonzero(full_mask | other.mask)) > .65 for other in masks)
            if duplicate:
                continue
            handedness = hand_result.handedness[index] if index < len(hand_result.handedness) else []
            side = handedness[0].category_name if handedness else str(index)
            masks.append(HandMask(full_mask, score, side))
        return masks


def overlay_mask(picture, mask, color):
    """Color only predicted foreground pixels; never draw a surrounding box."""
    if mask.shape != picture.shape[:2]:
        raise ValueError("Mask and picture dimensions must match.")
    picture[mask] = (picture[mask].astype(np.float32) * .58 + np.array(color) * .42).astype(np.uint8)
    outlines, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(picture, outlines, -1, color, 1, cv2.LINE_AA)
