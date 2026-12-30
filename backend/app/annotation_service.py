from __future__ import annotations

import math
import zlib
from pathlib import Path
from typing import Any

import cv2
import pandas as pd
from dotenv import load_dotenv
from fastapi import UploadFile


BACKEND_DIR = Path(__file__).resolve().parents[1]
load_dotenv(BACKEND_DIR / ".env")

GOLF_PROMPT_PATH = (
    Path(__file__).resolve().parent / "prompt" / "Prompt for Golf.txt"
)
GOLF_TAXONOMY_MD_PATH = (
    Path(__file__).resolve().parent / "taxonomy" / "taxonomy.md"
)

REQUIRED_COLUMNS = {
    "Pictograph Name",
    "Image Name",
    "Hit Width",
    "Hit Height",
    "Hit Centre X",
    "Hit Centre Y",
}


def normalize_taxonomy_category(category: str) -> str:
    return " ".join(
        category.casefold().replace("_", " ").replace("-", " ").split()
    )


# The taxonomy file lists the screen types once, in three categories (under any
# group). They are expanded into the two label groups below, so saved labels
# stay "Screen - X" (Screen Graphic) and "Screen Text - X" (Screen Text).
SCREEN_BOTH = "Screen (both)"
SCREEN_GRAPHIC_ONLY = "Screen (Screen Graphic only)"
SCREEN_TEXT_ONLY = "Screen (Screen Text only)"
SCREEN_LIST_CATEGORIES = (SCREEN_BOTH, SCREEN_GRAPHIC_ONLY, SCREEN_TEXT_ONLY)


def _check_screen_lists(screen_lists: dict[str, list[str]]) -> None:
    seen: dict[str, str] = {}
    for category in SCREEN_LIST_CATEGORIES:
        for name in screen_lists.get(category, []):
            if name in seen:
                raise ValueError(
                    f'Screen type "{name}" is listed in both '
                    f'"{seen[name]}" and "{category}" in the taxonomy.'
                )
            seen[name] = category


def _load_markdown_taxonomy() -> tuple[
    dict[str, list[str]],
    dict[str, str],
] | None:
    if not GOLF_TAXONOMY_MD_PATH.exists():
        return None

    markdown_locations: dict[str, list[str]] = {}
    raw_to_normalized: dict[str, str] = {}
    current_group: str | None = None
    current_prefix: str | None = None
    reading_subcategories = False

    lines = GOLF_TAXONOMY_MD_PATH.read_text(
        encoding="utf-8"
    ).splitlines()

    screen_lists: dict[str, list[str]] = {}

    for line in lines:
        stripped = line.strip()
        if stripped == "Part 1: Groups":
            reading_subcategories = False
            continue
        if stripped == "Part 2: Sub categories by Category by Group":
            reading_subcategories = True
            continue
        if not reading_subcategories:
            continue

        if stripped.startswith("# ") and not stripped.startswith("## "):
            current_group = stripped.removeprefix("# ").strip()
            current_prefix = None
            markdown_locations.setdefault(current_group, [])
        elif stripped.startswith("## "):
            current_prefix = stripped.removeprefix("## ").strip()
        elif current_prefix in SCREEN_LIST_CATEGORIES and stripped:
            if not stripped.startswith("#"):
                screen_lists.setdefault(current_prefix, []).append(stripped)
        elif current_group and current_prefix and stripped:
            if stripped == "_(no sub categories)_":
                markdown_locations[current_group].append(current_prefix)
            elif not stripped.startswith("#"):
                if (
                    current_group == "Screen Graphic"
                    and current_prefix == "Screen"
                ):
                    normalized_location = f"Screen - {stripped}".strip()
                elif (
                    current_group == "Screen Text"
                    and current_prefix == "Screen"
                ):
                    normalized_location = f"Screen Text - {stripped}".strip()
                else:
                    normalized_location = f"{current_prefix} {stripped}".strip()
                markdown_locations[current_group].append(normalized_location)

    _check_screen_lists(screen_lists)
    graphic_types = [
        *screen_lists.get(SCREEN_BOTH, []),
        *screen_lists.get(SCREEN_GRAPHIC_ONLY, []),
    ]
    text_types = [
        *screen_lists.get(SCREEN_BOTH, []),
        *screen_lists.get(SCREEN_TEXT_ONLY, []),
    ]
    if graphic_types:
        markdown_locations.setdefault("Screen Graphic", []).extend(
            f"Screen - {name}" for name in graphic_types
        )
    if text_types:
        markdown_locations.setdefault("Screen Text", []).extend(
            f"Screen Text - {name}" for name in text_types
        )

    if not markdown_locations:
        return None

    for locations in markdown_locations.values():
        for location in locations:
            raw_to_normalized.setdefault(location, location)

    return markdown_locations, raw_to_normalized


def _compact_taxonomy_text(subcategories_text: str) -> str:
    """Render Part 2 of the taxonomy as one line per category for the prompt.

    "# Group" becomes "[Group]", and each "## Category" with its sub
    categories becomes "Category: Sub, Sub" ("Category: -" when it has none).
    The three screen-type categories (see SCREEN_LIST_CATEGORIES) are printed
    as one "[Screen Graphic] / [Screen Text]" block right after the group that
    holds them. The full Markdown file is still used for validation and
    normalization.
    """
    groups: dict[str, dict[str, list[str]]] = {}
    group: dict[str, list[str]] | None = None
    subs: list[str] | None = None
    screen_group: str | None = None
    screen_lists: dict[str, list[str]] = {}
    group_name: str | None = None

    for line in subcategories_text.splitlines():
        stripped = line.strip()
        if not stripped or stripped == "_(no sub categories)_":
            continue
        if stripped.startswith("## "):
            category = stripped.removeprefix("## ").strip()
            if category in SCREEN_LIST_CATEGORIES:
                screen_group = group_name
                subs = screen_lists.setdefault(category, [])
            elif group is not None:
                subs = group.setdefault(category, [])
        elif stripped.startswith("# "):
            group_name = stripped.removeprefix("# ").strip()
            group = groups.setdefault(group_name, {})
            subs = None
        elif subs is not None:
            subs.append(stripped)

    _check_screen_lists(screen_lists)

    def category_line(category: str, items: list[str]) -> str:
        return f"{category}: {', '.join(items) if items else '-'}"

    lines: list[str] = []
    for name, categories in groups.items():
        lines.append(f"[{name}]")
        lines.extend(
            category_line(category, items)
            for category, items in categories.items()
        )
        if screen_lists and name == screen_group:
            lines.append("[Screen Graphic] / [Screen Text]")
            lines.extend(
                category_line(category, screen_lists.get(category, []))
                for category in SCREEN_LIST_CATEGORIES
            )
    return "\n".join(lines)


def load_golf_prompt_and_taxonomy() -> dict[str, Any]:
    if not GOLF_PROMPT_PATH.exists():
        raise FileNotFoundError(f"Golf prompt file not found: {GOLF_PROMPT_PATH}")

    if not GOLF_TAXONOMY_MD_PATH.exists():
        raise FileNotFoundError(
            f"Golf taxonomy Markdown file not found: {GOLF_TAXONOMY_MD_PATH}"
        )

    prompt = GOLF_PROMPT_PATH.read_text(encoding="utf-8")
    markdown_locations = _load_markdown_taxonomy()
    if markdown_locations is None:
        raise ValueError("Golf taxonomy Markdown contains no eligible locations.")

    locations_by_category, raw_to_normalized = markdown_locations
    location_to_category: dict[str, str] = {}
    for category, locations in locations_by_category.items():
        for location in locations:
            if location in location_to_category:
                if location_to_category[location] != category:
                    raise ValueError(
                        f"Conflicting categories for location: {location}"
                    )
            location_to_category[location] = category

    for raw, normalized in raw_to_normalized.items():
        if normalized not in location_to_category:
            raise ValueError(
                f"Markdown alias references unknown normalized location "
                f"{normalized}: {raw}"
            )

    categories = sorted(locations_by_category)
    if not categories or not location_to_category:
        raise ValueError(
            "Markdown taxonomy contains no eligible locations."
        )

    normalized_aliases = dict(raw_to_normalized)
    for location in location_to_category:
        normalized_aliases.setdefault(location, location)

    raw_to_normalized = normalized_aliases
    categories = sorted(locations_by_category)

    markdown_text = GOLF_TAXONOMY_MD_PATH.read_text(encoding="utf-8")
    if "Part 1: Groups" not in markdown_text:
        raise ValueError("Markdown taxonomy is missing the Groups section.")
    if "Part 2: Sub categories by Category by Group" not in markdown_text:
        raise ValueError("Markdown taxonomy is missing the sub-category section.")

    groups_text, subcategories_text = markdown_text.split(
        "Part 2: Sub categories by Category by Group",
        1,
    )
    # Groups already appear as "[Group]" headers in the compact text, so
    # Part 1 is reduced to a single comma-separated line.
    taxonomy_text_g = ", ".join(
        line.strip()
        for line in groups_text.split("Part 1: Groups", 1)[1].splitlines()
        if line.strip()
    )
    taxonomy_text_c = _compact_taxonomy_text(subcategories_text)

    return {
        "prompt": prompt,
        "taxonomy_text_g": taxonomy_text_g,
        "taxonomy_text_c": taxonomy_text_c,
        "categories": categories,
        "locations_by_category": locations_by_category,
        "location_to_category": location_to_category,
        "raw_to_normalized": raw_to_normalized,
    }


def load_annotation_file(
    source: Path | UploadFile,
    include_filtered: bool,
    image_name_base: int,
) -> tuple[dict[int, list[dict[str, Any]]], dict[str, int]]:
    if isinstance(source, Path):
        suffix = source.suffix.lower()
        input_source = source
    else:
        suffix = Path(source.filename or "").suffix.lower()
        source.file.seek(0)
        input_source = source.file

    if suffix == ".csv":
        dataframe = pd.read_csv(input_source)
    elif suffix in {".xlsx", ".xls"}:
        dataframe = pd.read_excel(input_source)
    else:
        raise ValueError(
            f"Unsupported annotation format: {suffix}. Use CSV or XLSX."
        )

    dataframe.columns = [str(column).strip() for column in dataframe.columns]
    missing_columns = REQUIRED_COLUMNS - set(dataframe.columns)
    if missing_columns:
        raise ValueError(
            f"Missing required columns: {', '.join(sorted(missing_columns))}"
        )

    numeric_columns = [
        "Image Name",
        "Hit Width",
        "Hit Height",
        "Hit Centre X",
        "Hit Centre Y",
    ]
    for column in numeric_columns:
        dataframe[column] = pd.to_numeric(dataframe[column], errors="coerce")

    stats = {
        "rows_total": int(len(dataframe)),
        "rows_invalid": 0,
        "rows_filtered": 0,
        "rows_off_screen": 0,
        "boxes_used": 0,
    }

    original_row_count = len(dataframe)
    dataframe = dataframe.dropna(
        subset=numeric_columns + ["Pictograph Name"],
    )
    stats["rows_invalid"] = int(original_row_count - len(dataframe))

    if "Filtered" in dataframe.columns and not include_filtered:
        filtered_rows = (
            dataframe["Filtered"]
            .astype(str)
            .str.strip()
            .str.lower()
            .isin({"yes", "true", "1"})
        )
        stats["rows_filtered"] = int(filtered_rows.sum())
        dataframe = dataframe[~filtered_rows]

    if "On-screen" in dataframe.columns:
        off_screen_rows = pd.to_numeric(
            dataframe["On-screen"],
            errors="coerce",
        ).eq(0)
        stats["rows_off_screen"] = int(off_screen_rows.sum())
        dataframe = dataframe[~off_screen_rows]

    grouped: dict[int, list[dict[str, Any]]] = {}
    for row in dataframe.to_dict(orient="records"):
        image_id = int(row["Image Name"])
        sample_number = image_id - image_name_base + 1
        if sample_number < 1:
            continue

        grouped.setdefault(sample_number, []).append(
            {
                "label": str(row["Pictograph Name"]).strip(),
                "width": float(row["Hit Width"]),
                "height": float(row["Hit Height"]),
                "center_x": float(row["Hit Centre X"]),
                "center_y": float(row["Hit Centre Y"]),
            }
        )

    stats["boxes_used"] = sum(map(len, grouped.values()))
    return grouped, stats


def stable_color(label: str) -> tuple[int, int, int]:
    value = zlib.crc32(label.encode("utf-8"))
    return (
        70 + (value & 0x7F),
        70 + ((value >> 8) & 0x7F),
        70 + ((value >> 16) & 0x7F),
    )


def draw_annotations(
    frame: Any,
    annotations: list[dict[str, Any]],
    coordinate_width: int,
    coordinate_height: int,
) -> Any:
    frame_height, frame_width = frame.shape[:2]
    scale_x = frame_width / coordinate_width
    scale_y = frame_height / coordinate_height

    for item in annotations:
        center_x = item["center_x"] * scale_x
        center_y = item["center_y"] * scale_y
        box_width = item["width"] * scale_x
        box_height = item["height"] * scale_y

        x1 = max(0, min(frame_width - 1, math.floor(center_x - box_width / 2)))
        y1 = max(0, min(frame_height - 1, math.floor(center_y - box_height / 2)))
        x2 = max(0, min(frame_width, math.ceil(center_x + box_width / 2)))
        y2 = max(0, min(frame_height, math.ceil(center_y + box_height / 2)))
        if x2 <= x1 or y2 <= y1:
            continue

        color = stable_color(item["label"])
        label = item["label"]
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = 0.48
        thickness = 1
        (text_width, text_height), baseline = cv2.getTextSize(
            label,
            font,
            scale,
            thickness,
        )
        if text_width > frame_width - 8:
            scale = max(0.25, scale * (frame_width - 8) / max(text_width, 1))
            (text_width, text_height), baseline = cv2.getTextSize(
                label,
                font,
                scale,
                thickness,
            )

        text_x = max(0, min(x1, frame_width - text_width - 6))
        text_y = y1 - 6
        if text_y - text_height - baseline < 0:
            text_y = min(frame_height - baseline - 2, y1 + text_height + 8)

        cv2.rectangle(
            frame,
            (text_x, max(0, text_y - text_height - baseline - 4)),
            (
                min(frame_width - 1, text_x + text_width + 6),
                min(frame_height - 1, text_y + baseline + 3),
            ),
            color,
            -1,
        )
        cv2.putText(
            frame,
            label,
            (text_x + 3, text_y),
            font,
            scale,
            (255, 255, 255),
            thickness,
            cv2.LINE_AA,
        )

    return frame
