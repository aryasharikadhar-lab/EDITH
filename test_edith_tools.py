"""Check tracking/display behavior, not instrument recognition accuracy."""

from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
from ultralytics.engine.results import Results

from edith_tools import ToolTracker, load_categories


class ToolTrackerTests(unittest.TestCase):
    def setUp(self):
        self.frame = np.zeros((480, 640, 3), dtype=np.uint8)
        self.tracker = ToolTracker()
        self.model = Mock()
        self.tracker.model = self.model
        self.tracker.labels_by_class = {76: "Scissors"}

    def results(self, rows, tracked=True):
        boxes = np.array(rows, dtype=np.float32).reshape(-1, 7 if tracked else 6)
        return [Results(self.frame, path="", names={76: "scissors", 43: "knife"}, boxes=boxes)]

    def test_id_and_trail_follow_movement(self):
        self.model.track.side_effect = [
            self.results([[10, 20, 50, 60, 7, .8, 76]]),
            self.results([[20, 25, 60, 65, 7, .7, 76]]),
        ]
        first = self.tracker.detect(self.frame)[0]
        second = self.tracker.detect(self.frame)[0]
        self.assertEqual((first.track_id, second.track_id), (7, 7))
        self.assertEqual(second.trail, ((30, 40), (40, 45)))
        self.assertEqual(second.label, self.tracker.categories[0]["label"])
        self.assertTrue(self.model.track.call_args.kwargs["persist"])
        self.assertEqual(self.model.track.call_args.kwargs["classes"], [76])

    def test_missing_detections_do_not_keep_stale_boxes(self):
        self.model.track.side_effect = [
            self.results([[10, 20, 50, 60, 7, .8, 76]]), self.results([]),
        ]
        self.assertEqual(len(self.tracker.detect(self.frame)), 1)
        self.assertEqual(self.tracker.detect(self.frame), [])
        for _ in range(31):
            self.model.track.return_value = self.results([])
            self.model.track.side_effect = None
            self.tracker.detect(self.frame)
        self.assertEqual(self.tracker.trails, {})

    def test_pending_id_and_box_clipping(self):
        self.model.track.return_value = self.results([[-10, -20, 700, 600, .6, 76]],
                                                     tracked=False)
        guess = self.tracker.detect(self.frame)[0]
        self.assertIsNone(guess.track_id)
        self.assertEqual(guess.box, (0, 0, 639, 479))

    def test_detector_failure_disables_tools(self):
        self.model.track.side_effect = RuntimeError("test inference failure")
        self.assertEqual(self.tracker.detect(self.frame), [])
        self.assertIsNone(self.tracker.model)
        self.assertIn("Hands still active", self.tracker.message)

    def test_missing_trained_class_is_rejected(self):
        with patch("edith_tools.MODEL_PATH") as path, patch("ultralytics.YOLO") as model:
            path.is_file.return_value = True
            model.return_value.names = {0: "wrong prompt"}
            self.tracker.configure(True)
        self.assertIsNone(self.tracker.model)

    def test_other_objects_and_low_score_scissors_are_hidden(self):
        self.model.track.return_value = self.results([
            [10, 20, 50, 60, 1, .99, 43],
            [70, 20, 110, 60, 2, .59, 76],
        ])
        self.assertEqual(self.tracker.detect(self.frame), [])
        self.assertIsNotNone(self.tracker.model)

    def test_surgical_relabeling_is_rejected(self):
        with patch("edith_tools.CATEGORIES_PATH") as path:
            path.read_text.return_value = '[{"label": "Scalpel", "model_class": "knife"}]'
            with self.assertRaisesRegex(ValueError, "no surgical relabeling"):
                load_categories()

    def test_disabled_tools_skip_inference(self):
        self.tracker.configure(False)
        self.assertEqual(self.tracker.detect(self.frame), [])
        self.model.track.assert_not_called()

    def test_actual_bytetrack_keeps_id_through_brief_occlusion(self):
        from ultralytics.trackers.byte_tracker import BYTETracker

        tracker = BYTETracker(SimpleNamespace(
            track_high_thresh=.25, track_low_thresh=.1, new_track_thresh=.25,
            track_buffer=30, match_thresh=.8, fuse_score=True,
        ))
        frames = [
            [[100, 100, 200, 200, .9, 76]],
            [[105, 100, 205, 200, .9, 76]],
            [],
            [[110, 100, 210, 200, .9, 76]],
        ]
        tracks = [tracker.update(self.results(rows, tracked=False)[0].boxes.numpy())
                  for rows in frames]
        self.assertEqual(len(tracks[2]), 0)
        self.assertEqual([int(tracks[i][0, 4]) for i in (0, 1, 3)], [1, 1, 1])

    def test_display_fits_two_hands_body_and_tool_panel(self):
        from edith_detect_v2 import compose_display, draw_tools
        self.model.track.return_value = self.results([[10, 20, 50, 60, 7, .8, 76]])
        guesses = self.tracker.detect(self.frame)
        self.assertEqual(len(guesses), 1)
        draw_tools(self.frame, guesses)
        body = SimpleNamespace(detector=object(), segmentation=False)
        hands = [(1, (0, 0, 100, 100), [None] * 21),
                 (2, (100, 100, 200, 200), [None] * 21)]
        display = compose_display(self.frame, hands, {}, body, True, 20,
                                  self.tracker, guesses)
        self.assertEqual(display.shape, (770, 1340, 3))


if __name__ == "__main__":
    unittest.main()
