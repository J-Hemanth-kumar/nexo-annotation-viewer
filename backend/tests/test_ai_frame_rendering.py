import unittest
from unittest.mock import patch

from backend.app.main import _draw_ai_detections, _map_view_detections


class AIDetectionFrameRenderingTests(unittest.TestCase):
    def setUp(self):
        self.frame = type("Frame", (), {"shape": (100, 200, 3)})()

    def test_draws_box_and_brand_taxonomy_label(self):
        detection = {
            "brand": "Nexo",
            "location_category": "Player Apparel",
            "location_sub_category": "Hat Front",
            "bbox_1000": [100, 200, 500, 700],
        }

        with (
            patch("backend.app.main.cv2.rectangle") as rectangle,
            patch(
                "backend.app.main.cv2.getTextSize",
                return_value=((120, 10), 2),
            ),
            patch("backend.app.main.cv2.putText") as put_text,
        ):
            result = _draw_ai_detections(self.frame, [detection])

        self.assertIs(result, self.frame)
        self.assertEqual(rectangle.call_args_list[0].args[1:3], ((20, 20), (100, 70)))
        self.assertEqual(rectangle.call_args_list[0].args[3], (248, 189, 56))
        self.assertEqual(rectangle.call_args_list[1].args[3], (56, 35, 16))
        self.assertEqual(put_text.call_args.args[1], "Nexo-Player Apparel-Hat Front")

    def test_unidentified_logo_keeps_box_without_invented_label(self):
        detection = {
            "brand": None,
            "location_category": None,
            "location_sub_category": None,
            "bbox_1000": [100, 200, 500, 700],
        }

        with (
            patch("backend.app.main.cv2.rectangle") as rectangle,
            patch("backend.app.main.cv2.putText") as put_text,
        ):
            _draw_ai_detections(self.frame, [detection])

        rectangle.assert_called_once()
        put_text.assert_not_called()

    def test_draws_hole_number_with_explicit_label(self):
        hole_number = {
            "hole_number": 9,
            "bbox_1000": [100, 200, 500, 700],
        }

        with (
            patch("backend.app.main.cv2.rectangle") as rectangle,
            patch(
                "backend.app.main.cv2.getTextSize",
                return_value=((120, 10), 2),
            ),
            patch("backend.app.main.cv2.putText") as put_text,
        ):
            _draw_ai_detections(self.frame, [], [hole_number])

        self.assertEqual(rectangle.call_count, 2)
        self.assertEqual(put_text.call_args.args[1], "Hole number 9")

    def test_maps_hole_number_box_from_region_to_full_frame(self):
        mapped = _map_view_detections(
            [
                {
                    "view_id": "top_left",
                    "hole_number": 9,
                    "bbox_1000": [100, 200, 500, 700],
                }
            ],
            {
                "top_left": {
                    "view_id": "top_left",
                    "bounds": (0, 0, 50, 50),
                }
            },
            frame_width=100,
            frame_height=100,
        )

        self.assertEqual(mapped[0]["bbox_1000"], [50, 100, 250, 350])


if __name__ == "__main__":
    unittest.main()
