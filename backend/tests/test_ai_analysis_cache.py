import base64
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from fastapi import HTTPException

from backend.app.main import (
    DEFAULT_OPENAI_VISION_MODEL,
    OPENAI_REASONING_EFFORT,
    OPENAI_REASONING_EFFORTS,
    SESSIONS,
    ai_analysis_directory,
    analyze_ai_frame,
    get_saved_ai_analysis,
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
            result = get_saved_ai_analysis(self.session_id, 6324)

        read_sample.assert_not_called()
        self.assertEqual(result["brand_list"], metadata["brand_list"])
        self.assertEqual(result["hole_number_list"], [])
        self.assertEqual(
            result["annotated_image"],
            base64.b64encode(image_bytes).decode("ascii"),
        )
        self.assertFalse(result["cached_image_only"])

    def test_analyze_ignores_saved_analysis_and_runs_again(self):
        analyzed_dir = self.analyzed_dir()
        (analyzed_dir / "sample_6324.jpg").write_bytes(b"saved annotated frame")
        (analyzed_dir / "sample_6324.json").write_text(
            json.dumps({
                "sample_number": 6324,
                "brand_list": [],
                "model": DEFAULT_OPENAI_VISION_MODEL,
            }),
            encoding="utf-8",
        )

        # Without an API key a fresh analysis must fail instead of
        # returning the saved result.
        with patch("backend.app.main.OPENAI_API_KEY", ""):
            with self.assertRaises(HTTPException) as raised:
                analyze_ai_frame(self.session_id, 6324)

        self.assertEqual(raised.exception.status_code, 503)

    def test_saved_analysis_lookup_returns_404_when_missing(self):
        with self.assertRaises(HTTPException) as raised:
            get_saved_ai_analysis(self.session_id, 6324)
        self.assertEqual(raised.exception.status_code, 404)

    def test_existing_image_without_metadata_is_used_as_legacy_cache(self):
        analyzed_dir = self.analyzed_dir()
        image_bytes = b"legacy annotated frame"
        (analyzed_dir / "sample_6324.jpg").write_bytes(image_bytes)

        with (
            patch("backend.app.main.OPENAI_API_KEY", ""),
            patch("backend.app.main.read_source_sample") as read_sample,
        ):
            result = get_saved_ai_analysis(self.session_id, 6324)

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
            result = get_saved_ai_analysis(self.session_id, 6324, version=2)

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

    def test_analysis_cache_is_separate_for_each_reasoning_effort(self):
        alternative_effort = next(
            effort
            for effort in OPENAI_REASONING_EFFORTS
            if effort != OPENAI_REASONING_EFFORT
        )
        default_effort_dir = ai_analysis_directory(
            SESSIONS[self.session_id],
            1,
            reasoning_effort=OPENAI_REASONING_EFFORT,
        )
        alternative_effort_dir = ai_analysis_directory(
            SESSIONS[self.session_id],
            1,
            reasoning_effort=alternative_effort,
        )

        self.assertNotEqual(default_effort_dir, alternative_effort_dir)
        default_effort_dir.mkdir(parents=True)
        (default_effort_dir / "sample_1888.jpg").write_bytes(b"default effort")

        self.assertIsNone(
            load_cached_ai_analysis(
                SESSIONS[self.session_id],
                1888,
                56610,
                reasoning_effort=alternative_effort,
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

    def test_rejects_unsupported_reasoning_effort_before_api_or_video_access(self):
        with (
            patch("backend.app.main.OPENAI_API_KEY", ""),
            patch("backend.app.main.read_source_sample") as read_sample,
        ):
            with self.assertRaises(HTTPException) as raised:
                analyze_ai_frame(
                    self.session_id,
                    6324,
                    reasoning_effort="invalid",
                )

        self.assertEqual(raised.exception.status_code, 422)
        read_sample.assert_not_called()

    def test_selected_reasoning_effort_is_sent_to_api(self):
        class Frame:
            shape = (10, 10, 3)

            def copy(self):
                return self

        SESSIONS[self.session_id].update({"width": 10, "height": 10})
        frame = Frame()
        taxonomy = {
            "prompt": "{taxonomy_text_g}{taxonomy_text_c}",
            "categories": [],
            "locations_by_category": {},
            "location_to_category": {},
            "raw_to_normalized": {},
            "taxonomy_text_g": "",
            "taxonomy_text_c": "",
        }
        response = SimpleNamespace(
            id="test-response",
            usage=SimpleNamespace(
                prompt_tokens=1,
                completion_tokens=1,
                total_tokens=2,
                prompt_tokens_details=None,
                completion_tokens_details=None,
            ),
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content='{"brand_list":[],"hole_number_list":[]}'
                    )
                )
            ],
        )

        with (
            patch("backend.app.main.OPENAI_API_KEY", "test-key"),
            patch(
                "backend.app.main.read_source_sample",
                return_value=(frame, 0),
            ),
            patch(
                "backend.app.main.build_analysis_views",
                return_value=[
                    {
                        "view_id": "whole",
                        "bounds": (0, 0, 10, 10),
                        "image_b64": "encoded-frame",
                    }
                ],
            ),
            patch(
                "backend.app.main.load_golf_prompt_and_taxonomy",
                return_value=taxonomy,
            ),
            patch(
                "backend.app.main.load_v2_prompt",
                return_value=("focused prompt", ["Nexo"]),
            ),
            patch("backend.app.main.append_openai_usage"),
            patch("backend.app.main._draw_ai_detections", return_value=frame),
            patch(
                "backend.app.main.encode_and_save_frame",
                return_value=b"annotated-frame",
            ),
            patch("openai.OpenAI") as openai_client,
        ):
            openai_client.return_value.chat.completions.create.return_value = (
                response
            )

            for version in (1, 2):
                analyze_ai_frame(
                    self.session_id,
                    6324,
                    version=version,
                    reasoning_effort="low",
                )
                request = (
                    openai_client.return_value.chat.completions.create
                    .call_args.kwargs
                )
                self.assertEqual(request["reasoning_effort"], "low")
                self.assertNotIn("max_completion_tokens", request)


if __name__ == "__main__":
    unittest.main()
