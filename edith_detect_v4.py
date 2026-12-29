"""EDITH v4: learned hand silhouettes in one fixed-size camera window.

Run: .venv/bin/python edith_detect_v4.py
Q/Esc: close; M: show/hide masks; T: optional scissors masks.
Earlier versions are preserved. No camera pictures are recorded or uploaded.
"""

import argparse
from collections import deque
from pathlib import Path
from time import monotonic, monotonic_ns

import cv2
import mediapipe as mp
import numpy as np

from edith_capture_v3 import LatestCamera
from edith_detect_v2 import create_hand_detector
from edith_hand_masks import HandSegmenter, overlay_mask
from edith_instances import InstanceTracker, instance_color


WINDOW = "EDITH | Hand silhouettes | Q to close"
VIDEO_WIDTH, VIDEO_HEIGHT = 640, 480
DISPLAY_HEIGHT = 560


def prepare_frame(frame):
    """Mirror and letterbox every camera mode into one constant image size."""
    frame = cv2.flip(frame, 1)
    height, width = frame.shape[:2]
    ratio = min(VIDEO_WIDTH / width, VIDEO_HEIGHT / height)
    new_width = max(1, round(width * ratio))
    new_height = max(1, round(height * ratio))
    resized = cv2.resize(frame, (new_width, new_height))
    output = np.zeros((VIDEO_HEIGHT, VIDEO_WIDTH, 3), np.uint8)
    x, y = (VIDEO_WIDTH - new_width) // 2, (VIDEO_HEIGHT - new_height) // 2
    output[y:y + new_height, x:x + new_width] = resized
    return output


def compose_display(picture, hands, tools, fps, show_masks, tool_message):
    display = np.full((DISPLAY_HEIGHT, VIDEO_WIDTH, 3), 22, np.uint8)
    display[:VIDEO_HEIGHT] = picture
    lines = [
        f"Hand masks: {len(hands)} | Tool masks: {len(tools)} | FPS: {fps:.1f}",
        "Q: close | M: masks " + ("ON" if show_masks else "OFF") + " | T: scissors " + tool_message,
        "Prototype: masks can be wrong; surgical tools are not validated.",
    ]
    for index, message in enumerate(lines):
        cv2.putText(display, message, (12, 500 + index * 23), cv2.FONT_HERSHEY_SIMPLEX,
                    .44, (230, 235, 240), 1, cv2.LINE_AA)
    return display


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default="0", help="Camera number or local video file")
    parser.add_argument("--tools", action="store_true", help="Also segment general scissors")
    parser.add_argument("--headless", action="store_true", help="Test a local video without a window")
    parser.add_argument("--max-frames", type=int, default=0)
    args = parser.parse_args(argv)
    if args.max_frames < 0:
        parser.error("--max-frames must be zero or positive")
    camera = file_capture = hand_detector = segmenter = None
    tools = InstanceTracker(image_size=480)
    count = frames_with_hands = 0
    times = deque(maxlen=120)
    try:
        print("Loading the hand pixel-segmentation model...", flush=True)
        segmenter = HandSegmenter()
        hand_detector = create_hand_detector()
        if args.tools:
            tools.configure(True)
        if args.source.isdecimal():
            print("Opening camera...", flush=True)
            camera = LatestCamera(int(args.source))
        else:
            path = Path(args.source).expanduser()
            if not path.is_file():
                raise FileNotFoundError(f"Local video not found: {path}")
            file_capture = cv2.VideoCapture(str(path))
            if not file_capture.isOpened():
                raise RuntimeError(f"Cannot open video: {path}")
        if not args.headless:
            # Create the window once, on the main thread. Every displayed image
            # has the same dimensions, regardless of the number of detections.
            cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
        print("Hand silhouettes ready. Hold a hand fully in view. Q closes the window.", flush=True)
        show_masks = True
        last_timestamp = -1
        previous_frame = monotonic()
        while not args.max_frames or count < args.max_frames:
            if camera is not None:
                item = camera.read()
                if item is None:
                    break
                raw, captured = item
            else:
                success, raw = file_capture.read()
                if not success:
                    break
                captured = monotonic()
            frame = prepare_frame(raw)
            timestamp = max(last_timestamp + 1, monotonic_ns() // 1_000_000)
            last_timestamp = timestamp
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            hand_result = hand_detector.detect_for_video(image, timestamp)
            hands = segmenter.detect(frame, hand_result)
            # A hand segmentation error stops visibly; never fall back to a box.
            instances = []
            if tools.model is not None:
                try:
                    instances = tools.detect(frame, captured)
                except Exception as error:
                    if args.headless:
                        raise
                    tools.close()
                    print(f"Optional scissors masks stopped: {error}", flush=True)
            picture = frame.copy()
            if show_masks:
                for item in instances:
                    overlay_mask(picture, item.mask, instance_color(item.track_id))
                for item in hands:
                    color = (90, 235, 110) if item.side == "Left" else (255, 170, 70)
                    overlay_mask(picture, item.mask, color)
            count += 1
            frames_with_hands += bool(hands)
            now = monotonic()
            times.append(now - previous_frame)
            previous_frame = now
            if args.headless:
                continue
            fps = 1 / max(float(np.mean(times)), 1e-6)
            display = compose_display(picture, hands, instances, fps, show_masks,
                                      "ON" if tools.model is not None else "OFF")
            cv2.imshow(WINDOW, display)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord('q'), ord('Q'), 27) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key in (ord('m'), ord('M')):
                show_masks = not show_masks
            elif key in (ord('t'), ord('T')):
                try:
                    tools.configure(tools.model is None)
                except Exception as error:
                    print(f"Could not enable scissors masks: {error}", flush=True)
        if not count:
            raise RuntimeError("No readable camera pictures or video frames.")
        return 0
    except KeyboardInterrupt:
        return 0
    except Exception as error:
        print(f"EDITH stopped: {error}", flush=True)
        return 1
    finally:
        if camera is not None:
            camera.close()
        if file_capture is not None:
            file_capture.release()
        tools.close()
        if hand_detector is not None:
            hand_detector.close()
        if not args.headless:
            cv2.destroyAllWindows()
        if count:
            print(f"Processed {count} frames; learned hand masks present in {frames_with_hands}. "
                  "These counts do not measure accuracy.", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
