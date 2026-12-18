import base64
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi import HTTPException

from backend.app.main import (
    DEFAULT_OPENAI_VISION_MODEL,
    SESSIONS,
    ai_analysis_directory,
    analyze_ai_frame,
    load_cached_ai_analysis,
    load_v2_prompt,
)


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
        path = ai_analysis_directory(SESSIONS[self.session_id], 1)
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
            "model": DEFAULT_OPENAI_VISION_MODEL,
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

    def test_analysis_versions_use_separate_cache_directories(self):
        version_1_dir = ai_analysis_directory(SESSIONS[self.session_id], 1)
        version_2_dir = ai_analysis_directory(SESSIONS[self.session_id], 2)

        self.assertEqual(
            version_1_dir,
            self.session_folder
            / "frames"
            / "analyzed_gpt_6_2_sol",
        )
        self.assertEqual(
            version_2_dir,
            self.session_folder
            / "frames"
            / "analyzed_v2_gpt_6_2_sol",
        )

        version_1_dir.mkdir(parents=True)
        (version_1_dir / "sample_1888.jpg").write_bytes(b"version 1")
        self.assertIsNone(
            load_cached_ai_analysis(
                SESSIONS[self.session_id],
                1888,
                56610,
                version=2,
            )
        )

    def test_loads_configured_brand_names_from_version_2_prompt(self):
        prompt_path = self.session_folder / "Prompt for Golf V2.txt"
        prompt_path.write_text(
            "Targets:\n"
            "<!-- TARGET_BRANDS_START -->\n"
            "<!-- ADD TARGET BRAND NAMES HERE -->\n"
            "- Nexo\n"
            "DP World Tour\n"
            "<!-- TARGET_BRANDS_END -->\n"
            "Detect only configured brands.",
            encoding="utf-8",
        )

        with patch("backend.app.main.V2_PROMPT_PATH", prompt_path):
            prompt, brand_names = load_v2_prompt()

        self.assertEqual(brand_names, ["Nexo", "DP World Tour"])
        self.assertIn("- Nexo\n- DP World Tour", prompt)
        self.assertNotIn("ADD TARGET BRAND NAMES HERE", prompt)

    def test_version_two_does_not_reuse_version_one_cached_frame(self):
        version_1_dir = self.analyzed_dir()
        (version_1_dir / "sample_6324.jpg").write_bytes(b"version 1 frame")

        with (
            patch("backend.app.main.OPENAI_API_KEY", ""),
            patch(
                "backend.app.main.load_v2_prompt",
                return_value=("focused prompt", ["Nexo"]),
            ),
            patch("backend.app.main.read_source_sample") as read_sample,
        ):
            with self.assertRaises(HTTPException) as raised:
                analyze_ai_frame(self.session_id, 6324, version=2)

        self.assertEqual(raised.exception.status_code, 503)
        read_sample.assert_not_called()

    def test_version_two_reuses_its_own_saved_frame(self):
        version_2_dir = ai_analysis_directory(SESSIONS[self.session_id], 2)
        version_2_dir.mkdir(parents=True)
        image_bytes = b"version 2 annotated frame"
        (version_2_dir / "sample_6324.jpg").write_bytes(image_bytes)
        metadata = {
            "sample_number": 6324,
            "analysis_version": 2,
            "timestamp_seconds": 6323,
            "source_frame_index": 189690,
            "brand_list": [],
            "hole_number_list": [{"hole_number": 9, "bbox_1000": [1, 2, 3, 4]}],
            "model": DEFAULT_OPENAI_VISION_MODEL,
        }
        (version_2_dir / "sample_6324.json").write_text(
            json.dumps(metadata),
            encoding="utf-8",
        )

        with (
            patch("backend.app.main.OPENAI_API_KEY", ""),
            patch("backend.app.main.read_source_sample") as read_sample,
        ):
            result = analyze_ai_frame(self.session_id, 6324, version=2)

        read_sample.assert_not_called()
        self.assertEqual(result["analysis_version"], 2)
        self.assertEqual(result["hole_number_list"], metadata["hole_number_list"])
        self.assertEqual(
            result["annotated_image"],
            base64.b64encode(image_bytes).decode("ascii"),
        )

    def test_analysis_cache_is_separate_for_each_model(self):
        first_model_dir = ai_analysis_directory(
            SESSIONS[self.session_id],
            1,
            "gpt-6.2-sol",
        )
        second_model_dir = ai_analysis_directory(
            SESSIONS[self.session_id],
            1,
            "gpt-6.1-terra",
        )

        self.assertNotEqual(first_model_dir, second_model_dir)
        first_model_dir.mkdir(parents=True)
        (first_model_dir / "sample_1888.jpg").write_bytes(b"sol cache")

        self.assertIsNone(
            load_cached_ai_analysis(
                SESSIONS[self.session_id],
                1888,
                56610,
                version=1,
                model="gpt-6.1-terra",
            )
        )

    def test_rejects_unavailable_model_before_api_or_video_access(self):
        with (
            patch("backend.app.main.OPENAI_API_KEY", ""),
            patch("backend.app.main.read_source_sample") as read_sample,
        ):
            with self.assertRaises(HTTPException) as raised:
                analyze_ai_frame(
                    self.session_id,
                    6324,
                    model="not-an-available-model",
                )

        self.assertEqual(raised.exception.status_code, 422)
        read_sample.assert_not_called()


if __name__ == "__main__":
    unittest.main()
