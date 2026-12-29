"""Check actual mask decoding and stable display geometry, not accuracy."""

from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from edith_hand_masks import HandSegmenter, decode_hand, hand_crop, overlay_mask, project_mask
from edith_detect_v4 import compose_display, prepare_frame, main


class HandMaskTests(unittest.TestCase):
    def outputs(self):
        detections = np.zeros((1, 300, 38), np.float32)
        detections[0, 0, :6] = [0, 0, 224, 224, .9, 0]
        detections[0, 0, 6] = 1
        proto = np.full((1, 32, 56, 56), -8, np.float32)
        proto[0, 0, 6:50, 6:50] = 8
        proto[0, 0, 22:34, 22:34] = -8
        return detections, proto

    def landmarks(self):
        return [SimpleNamespace(x=.1 + i / 40, y=.2 + i / 40) for i in range(21)]

    def test_mask_decodes_pixels_and_preserves_hole(self):
        mask, score = decode_hand(self.outputs(), np.full((5, 2), .25))
        self.assertTrue(mask[56, 56])
        self.assertFalse(mask[112, 112])
        self.assertFalse(mask[2, 2])
        self.assertAlmostEqual(score, .9, places=5)
        # The detection rectangle covers the entire input; its center remains empty.
        self.assertLess(mask.sum(), 224 * 224)

    def test_no_confident_mask_has_no_geometric_fallback(self):
        outputs = self.outputs()
        outputs[0][0, 0, 4] = .1
        self.assertIsNone(decode_hand(outputs, np.full((5, 2), .25)))

    def test_foreground_without_anchor_support_is_rejected(self):
        self.assertIsNone(decode_hand(self.outputs(), np.full((5, 2), .5)))

    def test_padded_crop_is_square_and_does_not_wrap_pixels(self):
        frame = np.full((100, 150, 3), 20, np.uint8)
        points = self.landmarks()
        points[0] = SimpleNamespace(x=0, y=0)
        crop, origin, _ = hand_crop(frame, points)
        self.assertEqual(crop.shape[0], crop.shape[1])
        self.assertLess(origin[1], 0)
        self.assertTrue(np.all(crop[0, 0] == 114))

    def test_nonfinite_landmark_is_rejected(self):
        points = self.landmarks()
        points[0].x = float('nan')
        self.assertIsNone(hand_crop(np.zeros((100, 150, 3), np.uint8), points))

    def test_projecting_negative_origin_trims_padding(self):
        mask = np.ones((224, 224), bool)
        result = project_mask(mask, (-10, -20), 40, (100, 150))
        self.assertEqual(result.shape, (100, 150))
        self.assertEqual(result.sum(), 30 * 20)
        self.assertTrue(result[0, 0])
        self.assertFalse(result[25, 35])

    def test_overlay_does_not_draw_detection_rectangle(self):
        mask, _ = decode_hand(self.outputs(), np.full((5, 2), .25))
        picture = np.zeros((224, 224, 3), np.uint8)
        overlay_mask(picture, mask, (80, 230, 100))
        self.assertTrue(picture[56, 56].any())
        self.assertFalse(picture[112, 112].any())
        self.assertFalse(picture[0, 0].any())

    def test_no_landmark_hands_skips_model(self):
        engine = HandSegmenter.__new__(HandSegmenter)
        engine.session = Mock()
        self.assertEqual(engine.detect(np.zeros((480, 640, 3), np.uint8),
                                       SimpleNamespace(hand_landmarks=[])), [])
        engine.session.run.assert_not_called()


class DisplayTests(unittest.TestCase):
    def test_display_shape_stays_constant_as_detections_change(self):
        picture = np.zeros((480, 640, 3), np.uint8)
        for hand_count, tool_count in [(0, 0), (1, 0), (2, 2), (0, 30)]:
            display = compose_display(picture, [None] * hand_count, [None] * tool_count,
                                      10, True, 'OFF')
            self.assertEqual(display.shape, (560, 640, 3))

    def test_camera_resolution_changes_keep_fixed_video_size(self):
        for height, width in [(480, 640), (720, 1280), (640, 480)]:
            self.assertEqual(prepare_frame(np.zeros((height, width, 3), np.uint8)).shape,
                             (480, 640, 3))

    def test_main_creates_and_destroys_window_once(self):
        frame = np.zeros((480, 640, 3), np.uint8)
        with patch('edith_detect_v4.HandSegmenter') as segmenter, \
             patch('edith_detect_v4.create_hand_detector') as detector, \
             patch('edith_detect_v4.LatestCamera') as camera, \
             patch('edith_detect_v4.cv2.namedWindow') as named, \
             patch('edith_detect_v4.cv2.imshow') as show, \
             patch('edith_detect_v4.cv2.waitKey', return_value=-1), \
             patch('edith_detect_v4.cv2.getWindowProperty', return_value=1), \
             patch('edith_detect_v4.cv2.destroyAllWindows') as destroy:
            camera.return_value.read.side_effect = [(frame, .1), (frame, .2), (frame, .3)]
            segmenter.return_value.detect.return_value = []
            self.assertEqual(main(['--max-frames', '3']), 0)
            named.assert_called_once()
            destroy.assert_called_once()
            self.assertEqual(show.call_count, 3)
            self.assertTrue(all(call.args[1].shape == (560, 640, 3) for call in show.call_args_list))
            camera.return_value.close.assert_called_once()
            detector.return_value.close.assert_called_once()


if __name__ == '__main__':
    unittest.main()
