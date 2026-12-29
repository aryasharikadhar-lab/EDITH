"""Synthetic correctness tests; these do not measure recognition accuracy."""

from pathlib import Path
from queue import Queue
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np
from ultralytics.engine.results import Results

from edith_capture_v3 import LatestCamera
from edith_instances import Instance, InstanceTracker, TrackingSettings, draw_instances


class InstanceTrackerTests(unittest.TestCase):
    def setUp(self):
        self.frame = np.zeros((120, 200, 3), dtype=np.uint8)
        self.tracker = InstanceTracker()
        self.tracker.labels = {76: "scissors"}
        self.tick = 0

    def result(self, rows, masks=None):
        boxes = np.array(rows, dtype=np.float32).reshape(-1, 6)
        if masks is None and len(rows):
            masks = np.zeros((len(rows), 120, 200), dtype=np.uint8)
            for index, row in enumerate(rows):
                x1, y1, x2, y2 = [int(v) for v in row[:4]]
                masks[index, max(0, y1):min(120, y2), max(0, x1):min(200, x2)] = 1
        return Results(self.frame, path="", names={76: "scissors", 41: "cup"},
                       boxes=boxes, masks=masks)

    def consume(self, rows, masks=None):
        self.tick += .03
        return self.tracker.consume(self.result(rows, masks), self.frame.shape[:2], self.tick)

    def confirm(self, row=(20, 20, 70, 90, .9, 76)):
        self.assertEqual(self.consume([row]), [])
        return self.consume([row])[0]

    def test_two_observations_required(self):
        item = self.confirm()
        self.assertEqual(item.label, "scissors")
        self.assertEqual(item.mask.shape, self.frame.shape[:2])
        self.assertEqual(item.mask.dtype, np.bool_)

    def test_one_picture_false_positive_is_hidden(self):
        self.assertEqual(self.consume([[20, 20, 70, 90, .9, 76]]), [])
        self.assertEqual(self.consume([]), [])

    def test_weak_detection_keeps_existing_identity(self):
        first = self.confirm()
        item = self.consume([[22, 20, 72, 90, .20, 76]])[0]
        self.assertEqual(item.track_id, first.track_id)
        self.assertTrue(item.weak)
        self.assertAlmostEqual(item.score, .20, places=5)

    def test_weak_detections_cannot_start_a_track(self):
        for _ in range(5):
            self.assertEqual(self.consume([[20, 20, 70, 90, .20, 76]]), [])

    def test_brief_occlusion_hides_mask_then_recovers_id(self):
        first = self.confirm()
        self.assertEqual(self.consume([]), [])
        item = self.consume([[22, 20, 72, 90, .9, 76]])[0]
        self.assertEqual(item.track_id, first.track_id)
        self.assertEqual(len(item.trail), 1)  # No line across unseen movement.

    def test_lost_tracks_expire(self):
        self.confirm()
        for _ in range(32):
            self.assertEqual(self.consume([]), [])
        self.assertEqual(self.tracker.history, {})

    def test_class_changes_do_not_reuse_identity(self):
        self.tracker.labels[41] = "cup"
        first = self.confirm()
        items = []
        for _ in range(4):
            items = self.consume([[20, 20, 70, 90, .9, 41]])
        self.assertEqual(len(items), 1)
        self.assertEqual(items[0].label, "cup")
        self.assertNotEqual(first.track_id, items[0].track_id)

    def test_mask_stays_paired_when_detection_order_changes(self):
        left = [10, 10, 50, 95, .9, 76]
        right = [135, 10, 185, 95, .9, 76]
        self.consume([left, right])
        first = self.consume([left, right])
        moved = self.consume([right, left])
        by_id = {item.track_id: item for item in moved}
        self.assertEqual(len(by_id), 2)
        for item in first:
            np.testing.assert_array_equal(item.mask, by_id[item.track_id].mask)

    def test_box_smoothing_does_not_move_or_average_the_mask(self):
        first = self.confirm()
        row = [26, 20, 76, 90, .9, 76]
        item = self.consume([row])[0]
        self.assertEqual(first.track_id, item.track_id)
        self.assertGreaterEqual(item.box[0], first.box[0])
        self.assertLess(item.box[0], row[0])
        np.testing.assert_array_equal(item.mask, self.result([row]).masks.cpu().numpy().data[0] > .5)

    def test_pause_resets_association_without_reusing_display_ids(self):
        first = self.confirm()
        self.tick += 2
        self.consume([[20, 20, 70, 90, .9, 76]])
        items = []
        for _ in range(3):
            items = self.consume([[20, 20, 70, 90, .9, 76]])
        self.assertNotEqual(first.track_id, items[0].track_id)

    def test_wrong_size_mask_is_rejected(self):
        row = [[20, 20, 70, 90, .9, 76]]
        with self.assertRaisesRegex(ValueError, "Mask size"):
            self.consume(row, np.ones((1, 64, 64), dtype=np.uint8))

    def test_missing_masks_are_rejected(self):
        result = self.result([[20, 20, 70, 90, .9, 76]])
        result.masks = None
        with self.assertRaisesRegex(ValueError, "Missing or mismatched"):
            self.tracker.consume(result, self.frame.shape[:2], .03)

    def test_nonfinite_detection_is_not_tracked(self):
        result = self.result([[20, 20, 70, 90, .9, 76]])
        result.boxes.data[0, 0] = float('nan')
        self.assertEqual(self.tracker.consume(result, self.frame.shape[:2], .03), [])

    def test_disabled_tracker_skips_inference(self):
        self.assertEqual(self.tracker.detect(self.frame), [])

    def test_mask_overlay_preserves_holes(self):
        picture = self.frame.copy()
        mask = np.zeros((120, 200), dtype=bool)
        mask[20:90, 20:90] = True
        mask[40:65, 40:65] = False
        instance = Instance("scissors", .9, 1, (10, 20, 100, 100), mask, ())
        draw_instances(picture, [instance])
        self.assertTrue(picture[30, 30].any())
        self.assertFalse(picture[50, 50].any())
        self.assertFalse(picture[110, 150].any())

    def test_masks_can_be_hidden_without_changing_results(self):
        item = self.confirm()
        picture = self.frame.copy()
        draw_instances(picture, [item], show_masks=False)
        self.assertFalse(picture[50, 50].any())
        self.assertTrue(item.mask[50, 50])

    def test_detection_passes_low_scores_and_native_mask_settings(self):
        self.tracker.model = Mock()
        self.tracker.model.predict.return_value = [self.result([])]
        self.tracker.detect(self.frame)
        options = self.tracker.model.predict.call_args.kwargs
        self.assertEqual(options['conf'], .1)
        self.assertTrue(options['retina_masks'])
        self.assertFalse(options['agnostic_nms'])
        self.assertFalse(options['save'])
        self.assertEqual(options['classes'], [76])

    def test_missing_model_never_requests_download(self):
        with TemporaryDirectory() as folder, patch('ultralytics.YOLO') as model:
            engine = InstanceTracker(Path(folder) / 'absent.pt')
            with self.assertRaises(FileNotFoundError):
                engine.configure(True)
            model.assert_not_called()

    def test_box_model_and_unknown_class_are_rejected(self):
        with TemporaryDirectory() as folder, patch('ultralytics.YOLO') as factory:
            path = Path(folder) / 'model.pt'
            path.touch()
            factory.return_value.task = 'detect'
            with self.assertRaisesRegex(ValueError, 'only draws boxes'):
                InstanceTracker(path).configure(True)
            factory.return_value.task = 'segment'
            factory.return_value.names = {76: 'scissors'}
            with self.assertRaisesRegex(ValueError, 'Not trained'):
                InstanceTracker(path, ['scalpel']).configure(True)

    def test_settings_reject_invalid_threshold_order(self):
        with self.assertRaises(ValueError):
            TrackingSettings(new_score=.2)


class CameraTests(unittest.TestCase):
    def test_newest_picture_replaces_queue(self):
        queue = Queue()
        capture = Mock()
        capture.isOpened.return_value = True
        capture.read.side_effect = lambda: queue.get(timeout=2)
        with patch('edith_capture_v3.cv2.VideoCapture', return_value=capture):
            camera = LatestCamera()
        try:
            for number in range(3):
                queue.put((True, np.full((10, 10, 3), number, np.uint8)))
            with camera.condition:
                self.assertTrue(camera.condition.wait_for(lambda: camera.sequence == 3, timeout=1))
            picture, _ = camera.read()
            self.assertEqual(int(picture[0, 0, 0]), 2)
            self.assertEqual(camera.dropped, 2)
            queue.put((True, np.full((10, 10, 3), 4, np.uint8)))
            picture, _ = camera.read()
            self.assertEqual(int(picture[0, 0, 0]), 4)
        finally:
            queue.put((False, None))
            camera.close()
        capture.release.assert_called_once()

    def test_unavailable_camera_is_released(self):
        capture = Mock()
        capture.isOpened.return_value = False
        with patch('edith_capture_v3.cv2.VideoCapture', return_value=capture):
            with self.assertRaisesRegex(RuntimeError, 'Camera unavailable'):
                LatestCamera()
        capture.release.assert_called_once()

    def test_camera_read_failure_reaches_main_thread(self):
        capture = Mock()
        capture.isOpened.return_value = True
        capture.read.return_value = (False, None)
        with patch('edith_capture_v3.cv2.VideoCapture', return_value=capture):
            camera = LatestCamera()
        try:
            with self.assertRaisesRegex(RuntimeError, 'stopped returning'):
                camera.read()
        finally:
            camera.close()


if __name__ == '__main__':
    unittest.main()
