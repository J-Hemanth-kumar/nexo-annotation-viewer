from __future__ import annotations

import math
import os
import zlib
from pathlib import Path
from typing import Any

import cv2
import pandas as pd
from dotenv import load_dotenv
from fastapi import UploadFile


BACKEND_DIR = Path(__file__).resolve().parents[1]
load_dotenv(BACKEND_DIR / ".env")

ELIGIBLE_LOCATION_CATEGORIES = {
    "equipment",
    "physical locations",
    "physical location",
    "player apparel",
}

GOLF_PROMPT_PATH = (
    Path(__file__).resolve().parent / "prompt" / "Prompt for Golf.txt"
)

_taxonomy_path = Path(
    os.getenv(
        "GOLF_TAXONOMY_PATH",
        str(BACKEND_DIR / "app" / "taxonomy" / "YouGov_Golf_Location_Taxonomy.xlsx"),
    )
)
TAXONOMY_PATH = (
    _taxonomy_path
    if _taxonomy_path.is_absolute()
    else BACKEND_DIR / _taxonomy_path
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


def load_golf_prompt_and_taxonomy() -> dict[str, Any]:
    if not GOLF_PROMPT_PATH.exists():
        raise FileNotFoundError(f"Golf prompt file not found: {GOLF_PROMPT_PATH}")

    if not TAXONOMY_PATH.exists():
        raise FileNotFoundError(
            f"Golf taxonomy workbook not found: {TAXONOMY_PATH}"
        )

    prompt = GOLF_PROMPT_PATH.read_text(encoding="utf-8")
    locations_df = pd.read_excel(
        TAXONOMY_PATH,
        sheet_name="Unique Locations",
    )
    mapping_df = pd.read_excel(TAXONOMY_PATH, sheet_name="Mapping")

    locations_df.columns = locations_df.columns.astype(str).str.strip()
    mapping_df.columns = mapping_df.columns.astype(str).str.strip()

    required_location_columns = {"Normalized Location", "Category"}
    required_mapping_columns = {
        "Raw Location",
        "Normalized Location",
        "Category",
    }

    if not required_location_columns.issubset(locations_df.columns):
        raise ValueError("Unique Locations sheet is missing required columns.")

    if not required_mapping_columns.issubset(mapping_df.columns):
        raise ValueError("Mapping sheet is missing required columns.")

    locations_df = locations_df.dropna(
        subset=["Normalized Location", "Category"],
    )
    mapping_df = mapping_df.dropna(
        subset=["Raw Location", "Normalized Location", "Category"],
    )

    for column in ["Normalized Location", "Category"]:
        locations_df[column] = locations_df[column].astype(str).str.strip()

    for column in ["Raw Location", "Normalized Location", "Category"]:
        mapping_df[column] = mapping_df[column].astype(str).str.strip()

    location_to_category: dict[str, str] = {}
    for _, row in locations_df.iterrows():
        location = row["Normalized Location"]
        category = row["Category"]
        if normalize_taxonomy_category(category) not in ELIGIBLE_LOCATION_CATEGORIES:
            continue

        if location in location_to_category:
            if location_to_category[location] != category:
                raise ValueError(f"Conflicting categories for location: {location}")

        location_to_category[location] = category

    locations_by_category: dict[str, list[str]] = {}
    for location, category in location_to_category.items():
        locations_by_category.setdefault(category, []).append(location)

    categories = sorted(locations_by_category)
    raw_to_normalized: dict[str, str] = {}
    for _, row in mapping_df.iterrows():
        raw = row["Raw Location"]
        normalized = row["Normalized Location"]
        category = row["Category"]
        if normalize_taxonomy_category(category) not in ELIGIBLE_LOCATION_CATEGORIES:
            continue

        if normalized not in location_to_category:
            raise ValueError(
                f"Mapping references unknown normalized location: {normalized}"
            )

        if location_to_category[normalized] != category:
            raise ValueError(f"Category mismatch in Mapping sheet for: {raw}")

        existing = raw_to_normalized.get(raw)
        if existing and existing != normalized:
            raise ValueError(
                f"Conflicting normalized locations for raw label: {raw}"
            )

        raw_to_normalized[raw] = normalized

    if not categories or not location_to_category:
        raise ValueError(
            "Excel taxonomy contains no locations in the eligible categories: "
            "Equipment, Physical Locations, Player Apparel."
        )

    return {
        "prompt": prompt,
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
