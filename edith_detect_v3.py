"""EDITH v3: hands plus per-object masks and more stable temporary tracking.

Run: .venv/bin/python edith_detect_v3.py
Uses local models only. Does not record or upload pictures or video.
Original v2 and its helper files are imported, never edited.
"""

import argparse
from collections import deque
from pathlib import Path
from time import monotonic, monotonic_ns

import cv2
import mediapipe as mp
import numpy as np

from edith_capture_v3 import LatestCamera
from edith_instances import DEFAULT_MODEL, InstanceTracker, TrackingSettings, draw_instances
from edith_detect_v2 import (
    BodyTracker, HAND_COORDINATES, create_hand_detector, draw_hands,
    draw_pose, text, tint_person,
)


WINDOW = "EDITH v3 | Object masks | Q / Esc to close"


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default="0", help="Camera number or local video file")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="Local instance segmentation model")
    parser.add_argument("--classes", nargs="+", default=["scissors"], help="Exact trained class names; quote names with spaces")
    parser.add_argument("--device", default="cpu", help="Ultralytics device, e.g. cpu or mps")
    parser.add_argument("--imgsz", type=int, default=640, help="Model input size; try 480 for speed")
    parser.add_argument("--new-track-score", type=float, default=.60, help="Score to start a track, not measured accuracy")
    parser.add_argument("--no-hands", action="store_true", help="Skip hand detection to reduce work")
    parser.add_argument("--pose", action="store_true", help="Enable external body joint estimates")
    parser.add_argument("--body-silhouette", action="store_true", help="Also highlight the person, separately from object masks")
    parser.add_argument("--headless", action="store_true", help="Process without opening a window")
    parser.add_argument("--max-frames", type=int, default=0, help="Stop after this many processed pictures; 0 means unlimited")
    args = parser.parse_args(argv)
    if args.max_frames < 0:
        parser.error("--max-frames must be zero or positive")
    try:
        TrackingSettings(new_score=args.new_track_score)
        if args.imgsz < 160 or args.imgsz % 32:
            raise ValueError("--imgsz must be a multiple of 32 and at least 160")
    except ValueError as error:
        parser.error(str(error))
    return args


def compose_display(picture, instances, hands, joints, tracker, body, *,
                    fps, processing_ms, age_ms, dropped, details, show_masks):
    rows = [
        "EDITH v3 | INSTANCE SEGMENTATION",
        f"FPS: {fps:.1f} | Processing: {processing_ms:.0f} ms",
        f"Read-to-display age: {age_ms:.0f} ms | Skipped: {dropped}",
        f"Object masks: {'shown' if show_masks else 'hidden'} | Active: {len(instances)}",
        tracker.message,
        "Scores are not measured accuracy. IDs are temporary.",
        "",
    ]
    for item in instances[:10]:
        suffix = " (weak match)" if item.weak else ""
        rows.append(f"#{item.track_id} {item.label}? | score {item.score:.2f}{suffix}")
        if details:
            rows.append(f"  Center: {item.center} | Mask: {np.count_nonzero(item.mask)} px")
    rows += ["", f"Hands: {len(hands)} | Body: {'on' if body.detector else 'off'}"]
    if details:
        for number, _, points in hands:
            rows.append(f"Hand {number} (number can change)")
            for index, name in HAND_COORDINATES:
                point = points[index]
                rows.append(f"  {name}: {point if point is not None else 'not visible'}")
        for name, point in joints.items():
            rows.append(f"{name}: {point if point is not None else 'not visible'}")
    rows += ["", "Coordinates: top-left origin; x right, y down."]
    height, width = picture.shape[:2]
    display = np.full((max(height + 115, 35 + len(rows) * 23), width + 580, 3), 22, np.uint8)
    display[:height, :width] = picture
    for number, row in enumerate(rows):
        text(display, row, (width + 15, 27 + number * 23), scale=.44)
    text(display, "T: objects | M: masks | P: body | S: silhouette | C: details",
         (12, height + 25), scale=.43)
    text(display, "Q / Esc: close | Local video processing; no recording.",
         (12, height + 51), scale=.43)
    text(display, "Prototype: surgical instrument accuracy is untested.",
         (12, height + 77), color=(70, 220, 255), scale=.43)
    return display


def main(argv=None):
    args = parse_args(argv)
    tracker = InstanceTracker(args.model, args.classes, device=args.device,
                              image_size=args.imgsz,
                              settings=TrackingSettings(new_score=args.new_track_score))
    body = BodyTracker()
    hand_detector = None
    source = None
    file_capture = None
    processed = 0
    shown_instances = 0
    frames_with_masks = 0
    start = None
    processing_times = deque(maxlen=300)
    try:
        print("Loading local instance segmentation model...", flush=True)
        tracker.configure(True)
        print(f"Trained classes selected: {', '.join(tracker.labels.values())}", flush=True)
        if not args.no_hands:
            hand_detector = create_hand_detector()
        if args.pose or args.body_silhouette:
            body.configure(True, args.body_silhouette)

        if args.source.isdecimal():
            source = LatestCamera(int(args.source))
        else:
            video_path = Path(args.source).expanduser()
            if not video_path.is_file():
                raise FileNotFoundError(f"Local video not found: {video_path}")
            file_capture = cv2.VideoCapture(str(video_path))
            if not file_capture.isOpened():
                raise RuntimeError(f"Could not open local video: {video_path}")
        if not args.headless:
            cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(WINDOW, 1280, 800)
        print("EDITH v3 ready. No video is saved or uploaded.", flush=True)
        details, show_masks = True, True
        last_timestamp = -1
        start = previous = monotonic()
        fps = 0.0
        while not args.max_frames or processed < args.max_frames:
            if source is not None:
                item = source.read()
                if item is None:
                    break
                raw_frame, captured = item
            else:
                success, raw_frame = file_capture.read()
                if not success:
                    break
                captured = monotonic()
            tick = monotonic()
            frame = cv2.flip(raw_frame, 1)
            picture = frame.copy()
            # Both masks and boxes see the same unannotated, mirrored image.
            try:
                instances = tracker.detect(frame, captured)
            except Exception as error:
                if args.headless:
                    raise  # Automated tests must report failures, not silently pass.
                tracker.close()
                tracker.message = "Objects stopped; see terminal. T to retry."
                print(f"Object segmentation stopped: {error}", flush=True)
                instances = []
            timestamp = max(last_timestamp + 1, monotonic_ns() // 1_000_000)
            last_timestamp = timestamp
            pose = None
            if body.detector is not None:
                pose_image = mp.Image(image_format=mp.ImageFormat.SRGB,
                                      data=cv2.cvtColor(raw_frame, cv2.COLOR_BGR2RGB))
                pose = body.detect(pose_image, timestamp)
            if body.segmentation:
                tint_person(picture, pose)
            draw_instances(picture, instances, show_masks)
            joints = draw_pose(picture, pose)
            hands = []
            if hand_detector is not None:
                hand_image = mp.Image(image_format=mp.ImageFormat.SRGB,
                                      data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                hands = draw_hands(picture, hand_detector.detect_for_video(hand_image, timestamp))
            processed += 1
            shown_instances += len(instances)
            frames_with_masks += bool(instances)
            now = monotonic()
            processing_ms = (now - tick) * 1000
            processing_times.append(processing_ms)
            instant_fps = 1 / max(now - previous, 1e-6)
            fps = instant_fps if fps == 0 else .9 * fps + .1 * instant_fps
            previous = now
            if args.headless:
                continue
            cv2.imshow(WINDOW, compose_display(
                picture, instances, hands, joints, tracker, body,
                fps=fps, processing_ms=processing_ms, age_ms=(now - captured) * 1000,
                dropped=source.dropped if source else 0, details=details, show_masks=show_masks))
            key = cv2.waitKey(1) & 0xFF
            if key in (ord('q'), ord('Q'), 27) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key in (ord('t'), ord('T')):
                try:
                    tracker.configure(tracker.model is None)
                except Exception as error:
                    tracker.message = "Objects unavailable; see terminal. T to retry."
                    print(f"Could not enable objects: {error}", flush=True)
            elif key in (ord('m'), ord('M')):
                show_masks = not show_masks
            elif key in (ord('p'), ord('P')):
                body.configure(body.detector is None)
            elif key in (ord('s'), ord('S')):
                if body.detector is not None:
                    body.configure(True, not body.segmentation)
                else:
                    print("Press P before enabling the body silhouette.", flush=True)
            elif key in (ord('c'), ord('C')):
                details = not details
        if processed == 0:
            raise RuntimeError("The source contained no readable pictures.")
        return 0
    except KeyboardInterrupt:
        return 0
    except Exception as error:
        print(f"EDITH v3 stopped: {error}", flush=True)
        return 1
    finally:
        if source is not None:
            source.close()
        if file_capture is not None:
            file_capture.release()
        body.close()
        tracker.close()
        try:
            if hand_detector is not None:
                hand_detector.close()
        finally:
            if not args.headless:
                cv2.destroyAllWindows()
        if start is not None and processed:
            elapsed = monotonic() - start
            print(f"Processed {processed} pictures in {elapsed:.2f}s ({processed / elapsed:.1f} FPS). "
                  f"Recent median processing: {np.median(processing_times):.0f} ms. "
                  f"Pictures with confirmed masks: {frames_with_masks}. "
                  f"Total displayed instance observations: {shown_instances}. "
                  "These are runtime counts, not accuracy results.", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
