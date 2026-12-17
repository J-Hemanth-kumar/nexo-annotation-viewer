import base64
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from backend.app.main import SESSIONS, analyze_ai_frame


class AIAnalysisCacheTests(unittest.TestCase):
    def setUp(self):
        self.session_id = "ai-analysis-cache-test"
        self.temp_dir = tempfile.TemporaryDirectory()
        self.session_folder = Path(self.temp_dir.name)
        SESSIONS[self.session_id] = {
            "folder": self.session_folder,
            "interval": 1,
            "fps": 30,
            "total_samples": 7000,
            "total_frames": 210000,
        }

    def tearDown(self):
        SESSIONS.pop(self.session_id, None)
        self.temp_dir.cleanup()

    def analyzed_dir(self) -> Path:
        path = self.session_folder / "frames" / "analyzed"
        path.mkdir(parents=True)
        return path

    def test_returns_saved_analysis_without_api_key_or_decoding_video(self):
        analyzed_dir = self.analyzed_dir()
        image_bytes = b"saved annotated frame"
        (analyzed_dir / "sample_6324.jpg").write_bytes(image_bytes)
        metadata = {
            "sample_number": 6324,
            "timestamp_seconds": 6323,
            "source_frame_index": 189690,
            "brand_list": [
                {
                    "brand": "Nexo",
                    "location_category": "Physical Locations",
                    "location_sub_category": "Scoreboard",
                    "bbox_1000": [10, 20, 30, 40],
                }
            ],
            "model": "gpt-5.6",
        }
        (analyzed_dir / "sample_6324.json").write_text(
            json.dumps(metadata),
            encoding="utf-8",
        )

        with (
            patch("backend.app.main.OPENAI_API_KEY", ""),
            patch("backend.app.main.read_source_sample") as read_sample,
        ):
            result = analyze_ai_frame(self.session_id, 6324)

        read_sample.assert_not_called()
        self.assertEqual(result["brand_list"], metadata["brand_list"])
        self.assertEqual(result["hole_number_list"], [])
        self.assertEqual(
            result["annotated_image"],
            base64.b64encode(image_bytes).decode("ascii"),
        )
        self.assertFalse(result["cached_image_only"])

    def test_existing_image_without_metadata_is_used_as_legacy_cache(self):
        analyzed_dir = self.analyzed_dir()
        image_bytes = b"legacy annotated frame"
        (analyzed_dir / "sample_6324.jpg").write_bytes(image_bytes)

        with (
            patch("backend.app.main.OPENAI_API_KEY", ""),
            patch("backend.app.main.read_source_sample") as read_sample,
        ):
            result = analyze_ai_frame(self.session_id, 6324)

        read_sample.assert_not_called()
        self.assertEqual(result["brand_list"], [])
        self.assertEqual(result["hole_number_list"], [])
        self.assertTrue(result["cached_image_only"])
        self.assertEqual(
            result["annotated_image"],
            base64.b64encode(image_bytes).decode("ascii"),
        )


if __name__ == "__main__":
    unittest.main()
