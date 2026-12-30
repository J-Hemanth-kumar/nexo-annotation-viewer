from __future__ import annotations

import base64
from typing import Any

import cv2


def build_analysis_views(
    frame: Any,
    single_view: bool = False,
) -> list[dict[str, Any]]:
    height, width = frame.shape[:2]
    if single_view:
        # One region covering the whole frame (no tiling, no overlap).
        success, encoded = cv2.imencode(
            ".jpg",
            frame,
            [int(cv2.IMWRITE_JPEG_QUALITY), 92],
        )
        if not success:
            raise ValueError("Could not encode analysis view full.")
        return [
            {
                "view_id": "full",
                "bounds": (0, 0, width, height),
                "image_b64": base64.b64encode(encoded.tobytes()).decode("ascii"),
            }
        ]
    middle_x = width // 2
    middle_y = height // 2
    overlap_x = max(1, round(width * 0.08))
    overlap_y = max(1, round(height * 0.08))
    x_ranges = (
        (0, min(width, middle_x + overlap_x)),
        (max(0, middle_x - overlap_x), width),
    )
    y_ranges = (
        (0, min(height, middle_y + overlap_y)),
        (max(0, middle_y - overlap_y), height),
    )
    view_names = ("top_left", "top_right", "bottom_left", "bottom_right")

    views = []
    for view_id, (y_range, x_range) in enumerate(
        (y_range, x_range)
        for y_range in y_ranges
        for x_range in x_ranges
    ):
        x1, x2 = x_range
        y1, y2 = y_range
        crop = frame[y1:y2, x1:x2]
        success, encoded = cv2.imencode(
            ".jpg",
            crop,
            [int(cv2.IMWRITE_JPEG_QUALITY), 92],
        )
        if not success:
            raise ValueError(f"Could not encode analysis view {view_names[view_id]}.")

        views.append(
            {
                "view_id": view_names[view_id],
                "bounds": (x1, y1, x2, y2),
                "image_b64": base64.b64encode(encoded.tobytes()).decode("ascii"),
            }
        )

    return views


def map_view_box_to_frame(
    bbox: list[int],
    bounds: tuple[int, int, int, int],
    frame_width: int,
    frame_height: int,
) -> list[int]:
    x1, y1, x2, y2 = bounds
    view_width = x2 - x1
    view_height = y2 - y1
    local_x1, local_y1, local_x2, local_y2 = bbox

    return [
        max(
            0,
            min(
                1000,
                round((x1 + local_x1 * view_width / 1000) * 1000 / frame_width),
            ),
        ),
        max(
            0,
            min(
                1000,
                round((y1 + local_y1 * view_height / 1000) * 1000 / frame_height),
            ),
        ),
        max(
            0,
            min(
                1000,
                round((x1 + local_x2 * view_width / 1000) * 1000 / frame_width),
            ),
        ),
        max(
            0,
            min(
                1000,
                round((y1 + local_y2 * view_height / 1000) * 1000 / frame_height),
            ),
        ),
    ]


def _normalize_brand(brand: Any) -> str | None:
    if not isinstance(brand, str):
        return None

    return "".join(character.casefold() for character in brand if character.isalnum())


def remove_overlapping_view_duplicates(
    detections: list[dict[str, Any]],
    views_by_id: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    deduplicated = []
    frame_width = max(view["bounds"][2] for view in views_by_id.values())
    frame_height = max(view["bounds"][3] for view in views_by_id.values())

    for detection in detections:
        normalized_brand = _normalize_brand(detection.get("brand"))
        x1, y1, x2, y2 = detection["bbox_1000"]
        duplicate_index = None

        for index, existing in enumerate(deduplicated):
            normalized_existing_brand = _normalize_brand(existing.get("brand"))
            if (
                normalized_brand
                and normalized_existing_brand
                and normalized_brand != normalized_existing_brand
            ):
                continue

            location_compatible = all(
                not detection.get(field)
                or not existing.get(field)
                or detection[field].casefold() == existing[field].casefold()
                for field in ("location_category", "location_sub_category")
            )
            if not location_compatible:
                continue

            ex1, ey1, ex2, ey2 = existing["bbox_1000"]
            intersection = max(0, min(x2, ex2) - max(x1, ex1)) * max(
                0,
                min(y2, ey2) - max(y1, ey1),
            )
            area = (x2 - x1) * (y2 - y1)
            existing_area = (ex2 - ex1) * (ey2 - ey1)
            union = area + existing_area - intersection
            is_duplicate = bool(union and intersection / union >= 0.65)

            source_views = set(
                detection.get("_source_views", [detection.get("view_id")])
            )
            existing_views = set(
                existing.get("_source_views", [existing.get("view_id")])
            )
            view_intersection = None

            for source_view in source_views:
                for existing_view in existing_views:
                    if source_view == existing_view:
                        continue

                    source_bounds = views_by_id.get(source_view, {}).get("bounds")
                    existing_bounds = views_by_id.get(existing_view, {}).get(
                        "bounds"
                    )
                    if not source_bounds or not existing_bounds:
                        continue

                    overlap = (
                        max(source_bounds[0], existing_bounds[0]),
                        max(source_bounds[1], existing_bounds[1]),
                        min(source_bounds[2], existing_bounds[2]),
                        min(source_bounds[3], existing_bounds[3]),
                    )
                    if overlap[2] > overlap[0] and overlap[3] > overlap[1]:
                        view_intersection = overlap
                        break
                if view_intersection:
                    break

            same_identified_brand = (
                normalized_brand
                and normalized_brand == normalized_existing_brand
            )
            if (
                not is_duplicate
                and same_identified_brand
                and view_intersection
            ):
                min_width = min(x2 - x1, ex2 - ex1)
                min_height = min(y2 - y1, ey2 - ey1)
                overlap_width = max(0, min(x2, ex2) - max(x1, ex1))
                overlap_height = max(0, min(y2, ey2) - max(y1, ey1))
                gap_x = max(0, max(x1, ex1) - min(x2, ex2))
                gap_y = max(0, max(y1, ey1) - min(y2, ey2))
                overlap_area_ratio = (
                    intersection / min(area, existing_area)
                    if area and existing_area
                    else 0
                )
                overlap_left = view_intersection[0] * 1000 / frame_width
                overlap_top = view_intersection[1] * 1000 / frame_height
                overlap_right = view_intersection[2] * 1000 / frame_width
                overlap_bottom = view_intersection[3] * 1000 / frame_height
                shared_crop_contains_boxes = (
                    min(max(x2, ex2), overlap_right)
                    > max(min(x1, ex1), overlap_left)
                    and min(max(y2, ey2), overlap_bottom)
                    > max(min(y1, ey1), overlap_top)
                )
                joined_fragments = (
                    gap_x <= 8
                    and min_height
                    and overlap_height / min_height >= 0.8
                ) or (
                    gap_y <= 8
                    and min_width
                    and overlap_width / min_width >= 0.8
                )
                is_duplicate = bool(
                    shared_crop_contains_boxes
                    and (overlap_area_ratio >= 0.65 or joined_fragments)
                )

            if is_duplicate:
                duplicate_index = index
                break

        if duplicate_index is None:
            deduplicated.append(detection)
            continue

        existing = deduplicated[duplicate_index]
        merged = dict(existing)
        ex1, ey1, ex2, ey2 = existing["bbox_1000"]
        merged["bbox_1000"] = [
            min(x1, ex1),
            min(y1, ey1),
            max(x2, ex2),
            max(y2, ey2),
        ]
        for field in ("brand", "location_category", "location_sub_category"):
            if not merged.get(field) and detection.get(field):
                merged[field] = detection[field]

        merged["_source_views"] = sorted(
            set(existing.get("_source_views", [existing.get("view_id")]))
            | set(detection.get("_source_views", [detection.get("view_id")]))
        )
        deduplicated[duplicate_index] = merged

    return deduplicated
