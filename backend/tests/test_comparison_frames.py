import unittest

from fastapi import HTTPException

from backend.app.main import SESSIONS, compare_frame, get_comparison_frames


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


if __name__ == "__main__":
    unittest.main()
