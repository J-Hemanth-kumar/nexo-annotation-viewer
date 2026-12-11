from __future__ import annotations

import base64
import json
import logging
import math
import os
import shutil
import tempfile
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from difflib import get_close_matches
from pathlib import Path
from threading import Lock
from typing import Any

import cv2
from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from .analysis_views import (
    build_analysis_views,
    map_view_box_to_frame,
    remove_overlapping_view_duplicates,
)
from .annotation_service import (
    draw_annotations,
    load_annotation_file,
    load_golf_prompt_and_taxonomy,
    normalize_taxonomy_category,
    stable_color,
)

logger = logging.getLogger("uvicorn.error")
BACKEND_DIR = Path(__file__).resolve().parents[1]

load_dotenv(BACKEND_DIR / ".env")

ROOT = Path(__file__).resolve().parents[2]

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "").strip()
OPENAI_VISION_MODEL = os.getenv("OPENAI_VISION_MODEL", "gpt-5.6").strip()
OPENAI_REASONING_EFFORT = os.getenv(
    "OPENAI_REASONING_EFFORT",
    "high",
).strip().lower()
UNIDENTIFIED_BRAND_LABELS = {
    "unknown",
    "unknown brand",
    "unidentified",
    "unidentified brand",
    "unidentified logo",
    "n/a",
    "null",
}

DATA_DIR = Path(os.getenv("DATA_DIR", str(ROOT / "data" / "sessions")))
DATA_DIR.mkdir(parents=True, exist_ok=True)

TEMP_SOURCE_DIR = Path(
    os.getenv(
        "TEMP_SOURCE_DIR",
        str(Path(tempfile.gettempdir()) / "golf_source_sessions"),
    )
)
TEMP_SOURCE_DIR.mkdir(parents=True, exist_ok=True)

OPENAI_USAGE_LOG_PATH = Path(
    os.getenv(
        "OPENAI_USAGE_LOG_PATH",
        str(DATA_DIR.parent / "openai_usage.jsonl"),
    )
)
OPENAI_USAGE_LOG_LOCK = Lock()
OPENAI_USAGE_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
OPENAI_USAGE_LOG_PATH.touch(exist_ok=True)
SESSIONS: dict[str, dict[str, Any]] = {}
VIDEO_LOCKS: dict[str, Lock] = {}


def append_openai_usage(record: dict[str, Any]) -> None:
    try:
        OPENAI_USAGE_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        with OPENAI_USAGE_LOG_LOCK:
            with OPENAI_USAGE_LOG_PATH.open("a", encoding="utf-8") as log_file:
                log_file.write(json.dumps(record, ensure_ascii=False) + "\n")
    except OSError:
        logger.exception(
            "Could not append OpenAI usage data to %s",
            OPENAI_USAGE_LOG_PATH,
        )


@asynccontextmanager
async def lifespan(app: FastAPI):
    TEMP_SOURCE_DIR.mkdir(parents=True, exist_ok=True)

    for item in TEMP_SOURCE_DIR.iterdir():
        if item.is_dir():
            shutil.rmtree(item, ignore_errors=True)
        elif item.is_file():
            item.unlink(missing_ok=True)

    yield

app = FastAPI(
    title="Nexo Annotation Comparison API",
    version="1.0.0",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv(
        "CORS_ORIGINS",
        "http://localhost:5173"
    ).split(","),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def save_upload(upload: UploadFile, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("wb") as out:
        shutil.copyfileobj(upload.file, out, length=1024 * 1024)

def save_frame_bytes(destination: Path, image_bytes: bytes) -> None:
    """
    Save generated frame bytes permanently.
    Uses a temporary write followed by an atomic replacement.
    """
    destination.parent.mkdir(parents=True, exist_ok=True)

    temporary_path = destination.with_name(
        f".{destination.stem}.{uuid.uuid4().hex}.tmp"
    )

    try:
        temporary_path.write_bytes(image_bytes)
        temporary_path.replace(destination)
    finally:
        if temporary_path.exists():
            temporary_path.unlink(missing_ok=True)


def encode_and_save_frame(
    frame: Any,
    destination: Path,
    quality: int = 90,
) -> bytes:
    """
    Encode a frame as JPEG, save it, and return its bytes.
    """
    success, encoded = cv2.imencode(
        ".jpg",
        frame,
        [int(cv2.IMWRITE_JPEG_QUALITY), quality]
    )

    if not success:
        raise HTTPException(
            status_code=500,
            detail="Could not encode generated frame."
        )

    image_bytes = encoded.tobytes()

    save_frame_bytes(destination, image_bytes)

    return image_bytes


def get_comparison_frames(session: dict[str, Any]) -> list[int]:
    sample_numbers = set(session.get("audited", {})) | set(
        session.get("unaudited", {})
    )
    return sorted(
        sample_number
        for sample_number in sample_numbers
        if isinstance(sample_number, int)
        and 1 <= sample_number <= session["total_samples"]
        and round(
            (sample_number - 1) * session["interval"] * session["fps"]
        ) < session["total_frames"]
    )


def build_metadata(session: dict[str, Any]) -> dict[str, Any]:
    return {
        "session_id": session["id"],
        "video": session["video_name"],
        "fps": round(session["fps"], 4),
        "duration_seconds": round(session["duration"], 3),
        "video_width": session["width"],
        "video_height": session["height"],
        "sample_interval_seconds": session["interval"],
        "total_sampled_frames": session["total_samples"],
        "comparison_frames": get_comparison_frames(session),
        "audited": {
            **session["audited_stats"],
            "annotated_frames": len(session["audited"]),
            "source_name": session["audited_name"],
        },
        "unaudited": {
            **session["unaudited_stats"],
            "annotated_frames": len(session["unaudited"]),
            "source_name": session["unaudited_name"],
        },
        "image_name_base": session["image_name_base"],
        "annotations_ready": session.get("annotations_ready", True),
        "coordinate_reference": {
            "width": session["coordinate_width"],
            "height": session["coordinate_height"],
        },
    }


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/api/video-sessions")
def create_video_session(
    video: UploadFile = File(...),
    sample_interval_seconds: float = Form(2.0),
):
    """Upload one shared video session for both comparison and AI analysis."""
    if sample_interval_seconds <= 0:
        raise HTTPException(400, "Sampling interval must be greater than zero.")
    if Path(video.filename or "").suffix.lower() not in {".mp4", ".mov", ".mkv", ".avi", ".m4v"}:
        raise HTTPException(400, "Upload a supported video file (MP4, MOV, MKV, AVI, M4V).")

    session_id = uuid.uuid4().hex

    # Permanent session directory: generated frames only
    folder = DATA_DIR / session_id
    folder.mkdir(parents=True, exist_ok=True)

    # Temporary session directory: original uploaded video
    source_folder = TEMP_SOURCE_DIR / session_id
    source_folder.mkdir(parents=True, exist_ok=True)

    video_path = (
        source_folder /
        f"source{Path(video.filename).suffix.lower()}"
    )
    try:
        save_upload(video, video_path)
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise ValueError("OpenCV could not open the uploaded video.")
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()
        if not math.isfinite(fps) or fps <= 0 or total_frames <= 0:
            raise ValueError("Could not read valid FPS/frame-count metadata from the video.")
        duration = total_frames / fps
        session = {
        "id": session_id,

        # Permanent frame storage
        "folder": folder,

        # Temporary source storage
        "source_folder": source_folder,
        "video_path": video_path,

        "video_name": Path(video.filename).name,
        "fps": fps,
        "total_frames": total_frames,
        "duration": duration,
        "width": width,
        "height": height,
        "interval": sample_interval_seconds,
        "total_samples": int(
            math.ceil(duration / sample_interval_seconds)
        ),

        "coordinate_width": 720,
        "coordinate_height": 576,
        "image_name_base": 1,

        "audited": {},
        "unaudited": {},

        "audited_stats": {
            "rows_total": 0,
            "rows_invalid": 0,
            "rows_filtered": 0,
            "rows_off_screen": 0,
            "boxes_used": 0
        },

        "unaudited_stats": {
            "rows_total": 0,
            "rows_invalid": 0,
            "rows_filtered": 0,
            "rows_off_screen": 0,
            "boxes_used": 0
        },

        "audited_name": "",
        "unaudited_name": "",
        "annotations_ready": False,
    }
        SESSIONS[session_id] = session
        VIDEO_LOCKS[session_id] = Lock()
        return {**build_metadata(session), "annotations_ready": False}
    except Exception as exc:
        shutil.rmtree(folder, ignore_errors=True)
        shutil.rmtree(source_folder, ignore_errors=True)

        if isinstance(exc, HTTPException):
            raise

        raise HTTPException(
            400,
            f"Could not process uploaded video: {exc}"
        ) from exc


@app.post("/api/sessions/{session_id}/annotations")
def attach_annotations(
    session_id: str,
    audited: UploadFile = File(...),
    unaudited: UploadFile = File(...),
    coordinate_width: int = Form(720),
    coordinate_height: int = Form(576),
    image_name_base: int = Form(1),
    include_filtered: bool = Form(False),
):
    """Attach comparison exports to an already uploaded shared video."""
    session = SESSIONS.get(session_id)
    if not session:
        raise HTTPException(404, "Video session not found. Upload the video again.")
    if coordinate_width <= 0 or coordinate_height <= 0:
        raise HTTPException(400, "Coordinate reference dimensions must be positive.")
    if image_name_base not in (0, 1):
        raise HTTPException(400, "Image Name base must be 0 or 1.")
    if Path(audited.filename or "").suffix.lower() != ".csv":
        raise HTTPException(400, "Audited annotations must be a CSV file.")
    if Path(unaudited.filename or "").suffix.lower() not in {".csv", ".xlsx", ".xls"}:
        raise HTTPException(400, "Unaudited annotations must be CSV or Excel (XLSX/XLS).")

    try:
        # Read both uploaded annotation files directly into memory.
        audited_map, audited_stats = load_annotation_file(
            audited,
            include_filtered,
            image_name_base
        )

        unaudited_map, unaudited_stats = load_annotation_file(
            unaudited,
            include_filtered,
            image_name_base
        )

        session.update({
            "coordinate_width": coordinate_width,
            "coordinate_height": coordinate_height,
            "image_name_base": image_name_base,

            "audited": audited_map,
            "unaudited": unaudited_map,

            "audited_stats": audited_stats,
            "unaudited_stats": unaudited_stats,

            "audited_name": Path(audited.filename).name,
            "unaudited_name": Path(unaudited.filename).name,

            "annotations_ready": True,
        })

        return {
            **build_metadata(session),
            "annotations_ready": True
        }

    except Exception as exc:
        if isinstance(exc, HTTPException):
            raise

        raise HTTPException(
            400,
            f"Could not process annotation files: {exc}"
        ) from exc


@app.post("/api/sessions")
def create_session(
    video: UploadFile = File(...),
    audited: UploadFile = File(...),
    unaudited: UploadFile = File(...),
    sample_interval_seconds: float = Form(2.0),
    coordinate_width: int = Form(720),
    coordinate_height: int = Form(576),
    image_name_base: int = Form(1),
    include_filtered: bool = Form(False),
):
    if sample_interval_seconds <= 0:
        raise HTTPException(400, "Sampling interval must be greater than zero.")
    if coordinate_width <= 0 or coordinate_height <= 0:
        raise HTTPException(400, "Coordinate reference dimensions must be positive.")
    if image_name_base not in (0, 1):
        raise HTTPException(400, "Image Name base must be 0 or 1.")
    if Path(video.filename or "").suffix.lower() not in {".mp4", ".mov", ".mkv", ".avi", ".m4v"}:
        raise HTTPException(400, "Upload a supported video file (MP4, MOV, MKV, AVI, M4V).")
    if Path(audited.filename or "").suffix.lower() not in {".csv"}:
        raise HTTPException(400, "Audited annotations must be a CSV file.")
    if Path(unaudited.filename or "").suffix.lower() not in {".csv", ".xlsx", ".xls"}:
        raise HTTPException(400, "Unaudited annotations must be CSV or Excel (XLSX/XLS).")

    session_id = uuid.uuid4().hex

    folder = DATA_DIR / session_id
    folder.mkdir(parents=True, exist_ok=True)

    source_folder = TEMP_SOURCE_DIR / session_id
    source_folder.mkdir(parents=True, exist_ok=True)

    video_path = (
        source_folder /
        f"source{Path(video.filename).suffix.lower()}"
    )
    try:
        save_upload(video, video_path)
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise ValueError("OpenCV could not open the uploaded video.")
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()
        if not math.isfinite(fps) or fps <= 0 or total_frames <= 0:
            raise ValueError("Could not read valid FPS/frame-count metadata from the video.")
        duration = total_frames / fps
        total_samples = int(math.ceil(duration / sample_interval_seconds))
        audited_map, audited_stats = load_annotation_file(
            audited,
            include_filtered,
            image_name_base
        )

        unaudited_map, unaudited_stats = load_annotation_file(
            unaudited,
            include_filtered,
            image_name_base
        )
        session = {
            "id": session_id, "folder": folder, "video_path": video_path,"source_folder": source_folder,
            "video_name": Path(video.filename).name, "fps": fps, "total_frames": total_frames,
            "duration": duration, "width": width, "height": height,
            "interval": sample_interval_seconds, "total_samples": total_samples,
            "coordinate_width": coordinate_width, "coordinate_height": coordinate_height,
            "image_name_base": image_name_base, "audited": audited_map, "unaudited": unaudited_map,
            "audited_stats": audited_stats, "unaudited_stats": unaudited_stats,
            "audited_name": Path(audited.filename).name, "unaudited_name": Path(unaudited.filename).name,
        }
        SESSIONS[session_id] = session
        VIDEO_LOCKS[session_id] = Lock()
        return build_metadata(session)
    except Exception as exc:
        shutil.rmtree(folder, ignore_errors=True)
        shutil.rmtree(source_folder, ignore_errors=True)

        if isinstance(exc, HTTPException):
            raise

        raise HTTPException(
            400,
            f"Could not process uploaded files: {exc}"
        ) from exc


@app.get("/api/sessions/{session_id}")
def get_metadata(session_id: str):
    session = SESSIONS.get(session_id)
    if not session:
        raise HTTPException(404, "Session not found. Upload the files again.")
    return build_metadata(session)


@app.get("/api/sessions/{session_id}/compare/{sample_number}")
def compare_frame(session_id: str, sample_number: int):
    session = SESSIONS.get(session_id)
    if not session:
        raise HTTPException(404, "Session not found. Upload the files again.")
    if not session.get("annotations_ready", True):
        raise HTTPException(409, "Upload audited and unaudited annotation files before comparison.")
    if sample_number not in get_comparison_frames(session):
        raise HTTPException(
            422,
            "The requested frame is not listed in either uploaded annotation file.",
        )
    source_index = int(round((sample_number - 1) * session["interval"] * session["fps"]))
    if source_index >= session["total_frames"]:
        raise HTTPException(404, "The selected sample falls outside the readable video frames.")

    with VIDEO_LOCKS[session_id]:
        cap = cv2.VideoCapture(str(session["video_path"]))
        if not cap.isOpened():
            raise HTTPException(500, "Could not reopen the uploaded video.")
        cap.set(cv2.CAP_PROP_POS_FRAMES, source_index)
        ok, frame = cap.read()
        cap.release()
    if not ok:
        raise HTTPException(404, "Could not decode the requested video sample.")

    timestamp = (sample_number - 1) * session["interval"]
    results = {}
    for key in ("unaudited", "audited"):

        annotations = session[key].get(sample_number, [])

        # Draw the existing CSV/XLSX annotations.
        annotated = draw_annotations(
            frame.copy(),
            annotations,
            session["coordinate_width"],
            session["coordinate_height"]
        )

        # Save each comparison frame separately.
        frame_path = (
            session["folder"]
            / "frames"
            / "compare"
            / f"sample_{sample_number}_{key}.jpg"
        )

        image_bytes = encode_and_save_frame(
            annotated,
            frame_path,
            quality=88
        )

        results[key] = {
            "image": base64.b64encode(image_bytes).decode("ascii"),
            "box_count": len(annotations),
            "labels": [a["label"] for a in annotations],
        }
    return {"sample_number": sample_number, "timestamp_seconds": round(timestamp, 3),
            "source_frame_index": source_index, "unaudited": results["unaudited"],
            "audited": results["audited"]}


def read_source_sample(session_id: str, session: dict[str, Any], sample_number: int):
    if sample_number < 1 or sample_number > session["total_samples"]:
        raise HTTPException(422, f"Frame number must be between 1 and {session['total_samples']}.")
    source_index = int(round((sample_number - 1) * session["interval"] * session["fps"]))
    if source_index >= session["total_frames"]:
        raise HTTPException(404, "The selected sample falls outside the readable video frames.")
    with VIDEO_LOCKS[session_id]:
        cap = cv2.VideoCapture(str(session["video_path"]))
        if not cap.isOpened():
            raise HTTPException(500, "Could not reopen the uploaded video.")
        cap.set(cv2.CAP_PROP_POS_FRAMES, source_index)
        ok, frame = cap.read()
        cap.release()
    if not ok:
        raise HTTPException(404, "Could not decode the requested video sample.")
    return frame, source_index


@app.get("/api/sessions/{session_id}/frame/{sample_number}")
def get_ai_frame(session_id: str, sample_number: int):
    session = SESSIONS.get(session_id)
    if not session:
        raise HTTPException(404, "Video session not found. Upload the video again.")
    frame, source_index = read_source_sample(session_id, session, sample_number)
    success, encoded = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    if not success:
        raise HTTPException(500, "Could not encode the requested frame.")
    return {
        "sample_number": sample_number,
        "timestamp_seconds": round((sample_number - 1) * session["interval"], 3),
        "source_frame_index": source_index,
        "image": base64.b64encode(encoded.tobytes()).decode("ascii"),
        "width": int(frame.shape[1]), "height": int(frame.shape[0]),
    }


@app.post("/api/sessions/{session_id}/analyze/{sample_number}")
def analyze_ai_frame(session_id: str, sample_number: int):

    # 1. Validate backend OpenAI configuration
    if not OPENAI_API_KEY:
        raise HTTPException(
            status_code=503,
            detail=(
                "OpenAI API key is not configured. "
                "Set OPENAI_API_KEY in backend/.env."
            )
        )

    # 2. Validate video session
    session = SESSIONS.get(session_id)

    if not session:
        raise HTTPException(
            status_code=404,
            detail="Video session not found. Upload the video again."
        )

    # 3. Read the selected original video frame
    frame, source_index = read_source_sample(
        session_id,
        session,
        sample_number
    )

    frame_height, frame_width = frame.shape[:2]

    logger.info(
        "Frame resolution | Video metadata: %sx%s | "
        "Decoded frame: %sx%s | Sample: %s",
        session["width"],
        session["height"],
        frame_width,
        frame_height,
        sample_number
    )

    success, encoded = cv2.imencode(
        ".jpg",
        frame,
        [int(cv2.IMWRITE_JPEG_QUALITY), 92]
    )

    if not success:
        raise HTTPException(
            status_code=500,
            detail="Could not encode the requested video frame."
        )

    try:
        analysis_views = build_analysis_views(frame)
    except ValueError as exc:
        raise HTTPException(
            status_code=500,
            detail="Could not encode the frame regions for analysis.",
        ) from exc

    try:
        from openai import OpenAI

        # 4. Load detection prompt and authoritative Excel taxonomy
        taxonomy = load_golf_prompt_and_taxonomy()

        golf_prompt = taxonomy["prompt"]

        allowed_categories = taxonomy["categories"]

        locations_by_category = taxonomy["locations_by_category"]

        location_to_category = taxonomy["location_to_category"]

        raw_to_normalized = taxonomy["raw_to_normalized"]

        allowed_subcategories = list(location_to_category.keys())

        # 5. Create OpenAI client using backend API key
        client = OpenAI(
            api_key=OPENAI_API_KEY,
            timeout=90.0,
            max_retries=1
        )

        # 6. Structured response schema
        schema = {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "brand_list": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "additionalProperties": False,
                        "properties": {
                            "view_id": {
                                "type": "string",
                                "enum": [
                                    view["view_id"] for view in analysis_views
                                ],
                            },
                            "brand": {
                                "type": ["string", "null"]
                            },
                            "location_category": {
                                "type": ["string", "null"],
                                "enum": [*allowed_categories, None]
                            },
                            "location_sub_category": {
                                "type": ["string", "null"],
                                "enum": [*allowed_subcategories, None]
                            },
                            "bbox_1000": {
                                "type": "array",
                                "items": {
                                    "type": "integer",
                                    "minimum": 0,
                                    "maximum": 1000
                                },
                                "minItems": 4,
                                "maxItems": 4
                            }
                        },
                        "required": [
                            "view_id",
                            "brand",
                            "location_category",
                            "location_sub_category",
                            "bbox_1000"
                        ]
                    }
                }
            },
            "required": ["brand_list"]
        }

        # 7. Build the brand-only visual detection instructions.
        taxonomy_instructions = []

        for category, locations in locations_by_category.items():
            taxonomy_instructions.append(
                f"\nCATEGORY: {category}\n"
                + "\n".join(f"- {location}" for location in locations)
            )

        taxonomy_text = "\n".join(taxonomy_instructions)

        technical_prompt = f"""
Brand-only task: identify all visible real-world brands in the whole frame,
regardless of subject. Inspect foreground and background, including areas
behind players and near the image edges. Search apparel, hats, equipment,
bags, caddies, buildings, course structures, physical sponsor boards, media
backdrops, banners, walls, and all other visible physical venue surfaces.

Perform a separate foreground-object sweep in every region. Inspect trophies,
cups, awards, plaques, medals, presentation props, products, packaging, and
objects held or displayed by players. Read printed or engraved sponsor and
brand marks on those objects, even when small, angled, or partly occluded.
Do not treat physical object branding as broadcast graphics.

Assess every logo occurrence independently. Identify a brand only when its
wordmark is legible or its distinctive logo uniquely identifies it. Do not
transfer a brand from another mark on the same hat, shirt, person, object, or
nearby scene. A confirmed brand elsewhere in the frame is not evidence that an
ambiguous mark is the same brand. If a partial or abstract mark could
reasonably belong to multiple brands, set brand to null. Prefer an unlabeled
box over a plausible guess.

Do not stop after finding foreground apparel brands. Search the background
systematically across the full width and height. Include each distinct visible
logo or brand-name occurrence, including repeats on sponsor walls. Use a
separate box for each distinct occurrence and do not duplicate the same logo.
The request contains four overlapping image regions. Inspect every region
independently, and set view_id to the image region containing the detection.
Coordinates in bbox_1000 must be normalized relative to that region. A logo
visible in two overlapping regions should be returned from both; the backend
will merge duplicate boxes. Box the whole logo in each region instead of
splitting one logo into crop-edge fragments. Keep separate boxes for distinct
placements of the same brand, such as on a hat and a trophy.

Exclude only non-scene broadcast overlays and informational content such as
hole or player information, scores, leaderboards, rankings, statistics,
captions, and broadcast UI. Do not mistake physical sponsor backdrops or
signage in the golf scene for broadcast overlays. Keep physical brand logos
in scope when they are behind a player or partly occluded.

Use only the eligible Excel taxonomy below. Identify a visible brand
independently of its location: do not omit a clearly identifiable brand because
its object has no matching taxonomy entry. Use the best matching category and
sub-location when available; set either unmatched location field to null.
Never invent taxonomy values.

{taxonomy_text}

For each visible eligible logo or brand name, return its tight bounding box using
[x_min, y_min, x_max, y_max] integer coordinates normalized from 0 to 1000.
If the brand is identifiable, return its actual name even when its location
cannot be matched to the taxonomy; use null for unmatched location fields.
If the logo is visible but unidentified, set brand and both location fields
to null, retain its box, and do not provide any placeholder label.

Return only the supplied JSON schema fields.
"""

        # 8. Send frame to OpenAI Vision and record usage for this API key.
        openai_started_at = datetime.now(timezone.utc)
        openai_started = time.perf_counter()
        try:
            response = client.chat.completions.create(
                model=OPENAI_VISION_MODEL,
                reasoning_effort=OPENAI_REASONING_EFFORT,
                response_format={
                    "type": "json_schema",
                    "json_schema": {
                        "name": "golf_advertisement_analysis",
                        "strict": True,
                        "schema": schema
                    }
                },
                messages=[
                    {
                        "role": "system",
                        "content": golf_prompt + "\n\n" + technical_prompt
                    },
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "text",
                                "text": (
                                    "Identify every eligible brand in every "
                                    "region, including background signage and "
                                    "branding on trophies, awards, and other "
                                    "held objects. Identify a readable brand "
                                    "even if no taxonomy location fits. Return "
                                    "brand=null for an ambiguous mark; do not "
                                    "infer it from nearby logos. "
                                    "coordinates relative to each region and "
                                    "preserve unidentified-logo boxes."
                                ),
                            },
                            *[
                                content_part
                                for view in analysis_views
                                for content_part in (
                                    {
                                        "type": "text",
                                        "text": (
                                            f"Image region {view['view_id']}. "
                                            "Detect brands in this region and "
                                            f"set view_id to {view['view_id']}."
                                        ),
                                    },
                                    {
                                        "type": "image_url",
                                        "image_url": {
                                            "url": (
                                                "data:image/jpeg;base64,"
                                                f"{view['image_b64']}"
                                            ),
                                            "detail": "high",
                                        },
                                    },
                                )
                            ],
                        ],
                    }
                ]
            )
        except Exception as exc:
            append_openai_usage({
                "timestamp_utc": openai_started_at.isoformat(),
                "session_id": session_id,
                "sample_number": sample_number,
                "model": OPENAI_VISION_MODEL,
                "reasoning_effort": OPENAI_REASONING_EFFORT,
                "status": "error",
                "response_time_ms": round(
                    (time.perf_counter() - openai_started) * 1000,
                    2,
                ),
                "input_tokens": None,
                "output_tokens": None,
                "total_tokens": None,
                "error_type": type(exc).__name__,
                "error_status_code": getattr(exc, "status_code", None),
            })
            raise

        usage = response.usage
        prompt_details = getattr(usage, "prompt_tokens_details", None)
        completion_details = getattr(usage, "completion_tokens_details", None)
        append_openai_usage({
            "timestamp_utc": openai_started_at.isoformat(),
            "session_id": session_id,
            "sample_number": sample_number,
            "model": OPENAI_VISION_MODEL,
            "reasoning_effort": OPENAI_REASONING_EFFORT,
            "status": "success",
            "response_time_ms": round(
                (time.perf_counter() - openai_started) * 1000,
                2,
            ),
            "input_tokens": getattr(usage, "prompt_tokens", None),
            "output_tokens": getattr(usage, "completion_tokens", None),
            "total_tokens": getattr(usage, "total_tokens", None),
            "cached_input_tokens": getattr(prompt_details, "cached_tokens", None),
            "reasoning_output_tokens": getattr(
                completion_details,
                "reasoning_tokens",
                None,
            ),
            "request_id": response.id,
        })

        # 9. Parse structured response
        result = json.loads(
            response.choices[0].message.content or "{}"
        )
        logger.info(
            "AI model raw detections (pre-dedup) | sample=%s | count=%s | detections=%s",
            sample_number,
            len(result.get("brand_list", [])),
            json.dumps(result.get("brand_list", []), ensure_ascii=False)
        )

        views_by_id = {
            view["view_id"]: view
            for view in analysis_views
        }
        mapped_detections = []
        for item in result.get("brand_list", []):
            view = views_by_id.get(item.get("view_id"))
            box = item.get("bbox_1000", [])
            if view is None or not isinstance(box, list) or len(box) != 4:
                continue
            try:
                local_box = [
                    max(0, min(1000, int(value)))
                    for value in box
                ]
            except (TypeError, ValueError, OverflowError):
                continue
            if local_box[2] <= local_box[0] or local_box[3] <= local_box[1]:
                continue

            mapped_item = dict(item)
            mapped_item["bbox_1000"] = map_view_box_to_frame(
                local_box,
                view["bounds"],
                frame_width,
                frame_height,
            )
            mapped_item["_source_views"] = [view["view_id"]]
            mapped_detections.append(mapped_item)

        model_detection_count = len(mapped_detections)
        mapped_detections = remove_overlapping_view_duplicates(
            mapped_detections,
            views_by_id,
        )
        logger.info(
            "AI view mapping | sample=%s | mapped=%s | after_overlap_dedup=%s",
            sample_number,
            model_detection_count,
            len(mapped_detections),
        )
        logger.info(
            "AI consolidated detections | sample=%s | count=%s | detections=%s",
            sample_number,
            len(mapped_detections),
            json.dumps(
                [
                    {
                        "brand": item.get("brand"),
                        "location_category": item.get("location_category"),
                        "location_sub_category": item.get(
                            "location_sub_category"
                        ),
                        "bbox_1000": item["bbox_1000"],
                    }
                    for item in mapped_detections
                ],
                ensure_ascii=False,
            ),
        )

        # 10. Validate and normalize AI taxonomy against Excel

        def normalize_location(value):

            value = str(value or "").strip()

            if not value:
                return None

            # First: exact normalized location
            for location in allowed_subcategories:
                if location.casefold() == value.casefold():
                    return location

            # Second: resolve historical/raw labels using Mapping sheet
            for raw_label, normalized in raw_to_normalized.items():
                if raw_label.casefold() == value.casefold():
                    return normalized

            # Third: fuzzy matching against normalized locations
            matches = get_close_matches(
                value,
                allowed_subcategories,
                n=1,
                cutoff=0.80
            )

            if matches:
                return matches[0]

            return None


        cleaned = []
        missing_taxonomy_count = 0

        for item in mapped_detections:

            box = item.get("bbox_1000", [])

            if not isinstance(box, list) or len(box) != 4:
                continue

            try:
                x1, y1, x2, y2 = [
                    max(0, min(1000, int(v)))
                    for v in box
                ]
            except (TypeError, ValueError, OverflowError):
                continue

            if x2 <= x1 or y2 <= y1:
                continue

            brand_value = item.get("brand")
            brand = (
                brand_value.strip()
                if isinstance(brand_value, str) and brand_value.strip()
                else None
            )
            if brand and brand.casefold() in UNIDENTIFIED_BRAND_LABELS:
                brand = None

            if brand is None:
                # Preserve the logo box without adding a guessed location/label.
                category = None
                normalized_location = None
            else:
                normalized_location = normalize_location(
                    item.get("location_sub_category")
                )
                if normalized_location is not None:
                    category = location_to_category[normalized_location]
                else:
                    raw_category = normalize_taxonomy_category(
                        str(item.get("location_category") or "").strip()
                    )
                    category = next(
                        (
                            allowed_category
                            for allowed_category in allowed_categories
                            if normalize_taxonomy_category(allowed_category)
                            == raw_category
                        ),
                        None,
                    )
                    if category is None:
                        missing_taxonomy_count += 1

            cleaned.append({
                "brand": brand,
                "location_category": category,
                "location_sub_category": normalized_location,
                "bbox_1000": [x1, y1, x2, y2],
            })

        if missing_taxonomy_count:
            logger.warning(
                "%s identified brands had no valid taxonomy location "
                "for session=%s sample=%s",
                missing_taxonomy_count,
                session_id,
                sample_number,
            )

        logger.info(
            "AI brand validation | sample=%s | raw=%s | retained=%s",
            sample_number,
            len(result.get("brand_list", [])),
            len(cleaned),
        )

        # 11. Save the original extracted frame after successful AI analysis.
        # The frontend continues to render AI bounding boxes and labels as overlays.

        analyzed_frame_path = (
            session["folder"]
            / "frames"
            / "analyzed"
            / f"sample_{sample_number}.jpg"
        )

        save_frame_bytes(
            analyzed_frame_path,
            encoded.tobytes()
        )

        # 12. Return only brand detections and shared frame metadata.
        return {
            "sample_number": sample_number,
            "timestamp_seconds": round(
                (sample_number - 1) * session["interval"],
                3
            ),
            "source_frame_index": source_index,
            "brand_list": cleaned,
            "model": OPENAI_VISION_MODEL
        }

    except HTTPException:
        raise

    except Exception as exc:

        status = getattr(exc, "status_code", None)
        logger.exception(
            "OpenAI frame analysis failed for session=%s sample=%s "
            "(status=%s, error=%s)",
            session_id,
            sample_number,
            status,
            type(exc).__name__,
        )

        if status == 401:
            raise HTTPException(
                status_code=500,
                detail="Backend OpenAI API key was rejected. Check backend/.env."
            ) from exc

        if status == 403:
            raise HTTPException(
                status_code=403,
                detail=(
                    "OpenAI denied access to this API key or model. "
                    "Check the project permissions and model access."
                )
            ) from exc

        if status == 404:
            raise HTTPException(
                status_code=404,
                detail=(
                    f"OpenAI model '{OPENAI_VISION_MODEL}' was not found or "
                    "is unavailable to this API key."
                )
            ) from exc

        if status in (400, 422):
            raise HTTPException(
                status_code=502,
                detail=(
                    "OpenAI rejected the frame-analysis request. "
                    "Check the model and vision request configuration."
                )
            ) from exc

        if status == 429:
            raise HTTPException(
                status_code=429,
                detail=(
                    "OpenAI rate limit or quota reached. "
                    "Check API usage and billing."
                )
            ) from exc

        if status == 529 or type(exc).__name__ in (
            "APITimeoutError",
            "APIConnectionError",
        ):
            raise HTTPException(
                status_code=502,
                detail=(
                    "Could not reach OpenAI. Check backend network access "
                    "and try the analysis again."
                )
            ) from exc

        raise HTTPException(
            status_code=502,
            detail=(
                "OpenAI frame analysis failed. Check backend network "
                "access, model availability and API usage limits."
            )
        ) from exc


@app.delete("/api/sessions/{session_id}")
def delete_session(session_id: str):

    session = SESSIONS.pop(session_id, None)
    VIDEO_LOCKS.pop(session_id, None)

    if not session:
        raise HTTPException(404, "Session not found.")

    # Delete permanently stored generated frames.
    shutil.rmtree(
        session["folder"],
        ignore_errors=True
    )

    # Delete temporary uploaded video.
    source_folder = session.get("source_folder")

    if source_folder:
        shutil.rmtree(
            source_folder,
            ignore_errors=True
        )

    return {
        "deleted": True,
        "session_id": session_id
    }
