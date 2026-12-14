import tempfile
import unittest
from pathlib import Path

from backend.app.annotation_service import (
    load_annotation_file,
    load_golf_prompt_and_taxonomy,
    normalize_taxonomy_category,
)


class AnnotationServiceTests(unittest.TestCase):
    def test_loads_annotations_and_preserves_filter_statistics(self):
        annotation_csv = (
            "Pictograph Name,Image Name,Hit Width,Hit Height,"
            "Hit Centre X,Hit Centre Y,Filtered,On-screen\n"
            "Visible,1,20,10,40,30,No,1\n"
            "Filtered,2,20,10,40,30,Yes,1\n"
            "Off-screen,3,20,10,40,30,No,0\n"
            "Invalid,,20,10,40,30,No,1\n"
        )

        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "annotations.csv"
            path.write_text(annotation_csv, encoding="utf-8")

            grouped, stats = load_annotation_file(
                path,
                include_filtered=False,
                image_name_base=1,
            )

        self.assertEqual(
            grouped,
            {
                1: [
                    {
                        "label": "Visible",
                        "width": 20.0,
                        "height": 10.0,
                        "center_x": 40.0,
                        "center_y": 30.0,
                    }
                ]
            },
        )
        self.assertEqual(
            stats,
            {
                "rows_total": 4,
                "rows_invalid": 1,
                "rows_filtered": 1,
                "rows_off_screen": 1,
                "boxes_used": 1,
            },
        )

    def test_normalizes_taxonomy_category_separators_and_case(self):
        self.assertEqual(
            normalize_taxonomy_category("Player_Apparel"),
            "player apparel",
        )
        self.assertEqual(
            normalize_taxonomy_category(" Physical-Location "),
            "physical location",
        )

    def test_markdown_taxonomy_is_complete_and_authoritative(self):
        taxonomy = load_golf_prompt_and_taxonomy()

        self.assertEqual(len(taxonomy["categories"]), 16)
        self.assertIn("Bag & Equipment", taxonomy["taxonomy_text_g"])
        self.assertEqual(len(taxonomy["location_to_category"]), 649)
        self.assertIn(
            "Caddie Bib",
            taxonomy["locations_by_category"]["Caddie"],
        )
        self.assertIn(
            "Hat Front",
            taxonomy["locations_by_category"]["Player Apparel"],
        )
        self.assertIn(
            "Bag Ball Pocket",
            taxonomy["locations_by_category"]["Bag & Equipment"],
        )
        self.assertIn(
            "Caddie Bib",
            taxonomy["locations_by_category"]["Caddie"],
        )


if __name__ == "__main__":
    unittest.main()
