import base64
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from fastapi import HTTPException

from backend.app.main import (
    SESSIONS,
    compare_frame,
    get_comparison_frames,
    get_review_frame,
)


class ComparisonFrameSelectionTests(unittest.TestCase):
    def test_returns_sorted_union_of_valid_annotation_samples(self):
        session = {
            "audited": {1: [], 3: [], 8: []},
            "unaudited": {2: [], 3: [], 5: [], 0: [], -1: []},
            "total_samples": 5,
            "interval": 2,
            "fps": 1,
            "total_frames": 9,
        }

        self.assertEqual(get_comparison_frames(session), [1, 2, 3, 5])

    def test_returns_empty_list_when_neither_file_has_valid_samples(self):
        session = {
            "audited": {},
            "unaudited": {0: [], 6: []},
            "total_samples": 5,
            "interval": 2,
            "fps": 1,
            "total_frames": 9,
        }

        self.assertEqual(get_comparison_frames(session), [])

    def test_compare_endpoint_rejects_sample_missing_from_both_files(self):
        session_id = "comparison-frame-selection-test"
        SESSIONS[session_id] = {
            "annotations_ready": True,
            "audited": {1: []},
            "unaudited": {3: []},
            "total_samples": 5,
            "interval": 2,
            "fps": 1,
            "total_frames": 9,
        }
        try:
            with self.assertRaises(HTTPException) as raised:
                compare_frame(session_id, 2)
        finally:
            SESSIONS.pop(session_id, None)

        self.assertEqual(raised.exception.status_code, 422)


class ReviewFrameEndpointTests(unittest.TestCase):
    def test_returns_original_and_both_annotation_views_from_one_decode(self):
        session_id = "review-frame-shared-decode-test"
        frame = Mock()
        frame.copy.return_value = frame
        frame.shape = (720, 1280, 3)
        encoded_original = Mock()
        encoded_original.tobytes.return_value = b"original-image"
        session = {
            "folder": Path("review-frame-test"),
            "annotations_ready": True,
            "audited": {1: [{"label": "Audited"}]},
            "unaudited": {1: [{"label": "Original"}]},
            "coordinate_width": 720,
            "coordinate_height": 576,
            "interval": 2,
            "total_samples": 3,
            "total_frames": 150,
            "fps": 30,
        }
        SESSIONS[session_id] = session
        try:
            with (
                patch(
                    "backend.app.main.read_source_sample",
                    return_value=(frame, 0),
                ) as read_sample,
                patch(
                    "backend.app.main.draw_annotations",
                    return_value=frame,
                ) as draw_annotations,
                patch(
                    "backend.app.main.encode_and_save_frame",
                    side_effect=[b"unaudited-image", b"audited-image"],
                ),
                patch(
                    "backend.app.main.cv2.imencode",
                    return_value=(True, encoded_original),
                ),
            ):
                result = get_review_frame(session_id, 1)
        finally:
            SESSIONS.pop(session_id, None)

        read_sample.assert_called_once_with(session_id, session, 1)
        self.assertEqual(draw_annotations.call_count, 2)
        self.assertEqual(
            result["image"],
            base64.b64encode(b"original-image").decode("ascii"),
        )
        self.assertEqual(
            result["unaudited"]["image"],
            base64.b64encode(b"unaudited-image").decode("ascii"),
        )
        self.assertEqual(
            result["audited"]["image"],
            base64.b64encode(b"audited-image").decode("ascii"),
        )
        self.assertEqual(result["unaudited"]["box_count"], 1)
        self.assertEqual(result["audited"]["box_count"], 1)
        self.assertEqual((result["width"], result["height"]), (1280, 720))

    def test_review_frame_without_annotations_returns_original_only(self):
        session_id = "review-frame-no-annotations-test"
        frame = Mock()
        frame.shape = (720, 1280, 3)
        encoded_original = Mock()
        encoded_original.tobytes.return_value = b"original-image"
        session = {
            "annotations_ready": False,
            "interval": 2,
            "total_samples": 3,
            "total_frames": 150,
        }
        SESSIONS[session_id] = session
        try:
            with (
                patch(
                    "backend.app.main.read_source_sample",
                    return_value=(frame, 0),
                ),
                patch("backend.app.main.draw_annotations") as draw_annotations,
                patch(
                    "backend.app.main.cv2.imencode",
                    return_value=(True, encoded_original),
                ),
            ):
                result = get_review_frame(session_id, 1)
        finally:
            SESSIONS.pop(session_id, None)

        draw_annotations.assert_not_called()
        self.assertEqual(result["unaudited"]["image"], "")
        self.assertEqual(result["audited"]["image"], "")
        self.assertEqual(
            result["image"],
            base64.b64encode(b"original-image").decode("ascii"),
        )


if __name__ == "__main__":
    unittest.main()
