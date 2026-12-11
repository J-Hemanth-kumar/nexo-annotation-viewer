import unittest

from backend.app.main import (
    map_view_box_to_frame,
    remove_overlapping_view_duplicates,
)


class OverlappingViewDeduplicationTests(unittest.TestCase):
    def test_maps_view_relative_coordinates_to_the_original_frame(self):
        mapped = map_view_box_to_frame(
            [0, 0, 1000, 1000],
            (100, 50, 900, 650),
            frame_width=1000,
            frame_height=700,
        )

        self.assertEqual(mapped, [100, 71, 900, 929])

    def test_merges_split_mark_but_keeps_distinct_placements(self):
        views = {
            "top_left": {"bounds": (0, 0, 600, 600)},
            "top_right": {"bounds": (400, 0, 1000, 600)},
        }
        detections = [
            {
                "view_id": "top_left",
                "_source_views": ["top_left"],
                "brand": "TaylorMade",
                "location_category": "Player Apparel",
                "location_sub_category": "Hat Front",
                "bbox_1000": [490, 200, 500, 300],
            },
            {
                "view_id": "top_right",
                "_source_views": ["top_right"],
                "brand": "TaylorMade",
                "location_category": "Player Apparel",
                "location_sub_category": "Hat Front",
                "bbox_1000": [501, 201, 530, 299],
            },
            {
                "view_id": "top_right",
                "_source_views": ["top_right"],
                "brand": "TaylorMade",
                "location_category": "Player Apparel",
                "location_sub_category": "Hat Right Side",
                "bbox_1000": [531, 200, 560, 300],
            },
            {
                "view_id": "top_right",
                "_source_views": ["top_right"],
                "brand": "TaylorMade",
                "location_category": "Player Apparel",
                "location_sub_category": "Hat Front",
                "bbox_1000": [700, 200, 740, 300],
            },
        ]

        result = remove_overlapping_view_duplicates(detections, views)

        self.assertEqual(len(result), 3)
        self.assertEqual(result[0]["bbox_1000"], [490, 200, 530, 300])
        self.assertEqual(
            [item["location_sub_category"] for item in result],
            ["Hat Front", "Hat Right Side", "Hat Front"],
        )


if __name__ == "__main__":
    unittest.main()
