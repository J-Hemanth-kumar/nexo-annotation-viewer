from __future__ import annotations

import asyncio
import base64
import json
import logging
import math
import os
import shutil
import tempfile
import time
import uuid
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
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
from pydantic import BaseModel, Field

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
)

logger = logging.getLogger("uvicorn.error")
BACKEND_DIR = Path(__file__).resolve().parents[1]
V2_PROMPT_PATH = (
    BACKEND_DIR / "app" / "prompt" / "Prompt for Golf V2.txt"
)
V3_PROMPT_PATH = (
    BACKEND_DIR / "app" / "prompt" / "Prompt for Golf V3.txt"
)
V2_BRAND_LIST_START = "<!-- TARGET_BRANDS_START -->"
V2_BRAND_LIST_END = "<!-- TARGET_BRANDS_END -->"

load_dotenv(BACKEND_DIR / ".env")

ROOT = Path(__file__).resolve().parents[2]

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "").strip()
OPENAI_VISION_MODELS = {
    "gpt-6.2-sol": "6.2 sol",
    "gpt-6.1-terra": "6.1 terra",
    "gpt-6-luna": "6 luna",
}
OPENAI_REASONING_EFFORTS = ("low", "medium", "high", "xhigh", "max")
DEFAULT_OPENAI_VISION_MODEL = "gpt-6.2-sol"
OPENAI_REASONING_EFFORT = os.getenv(
    "OPENAI_REASONING_EFFORT",
    "high",
).strip().lower()
# A brand (full or partial) is kept only when its confidence (0-100) reaches
# this threshold (V1 and V2). PARTIAL_BRAND_MIN_CONFIDENCE is the old env name.
BRAND_MIN_CONFIDENCE = int(
    os.getenv(
        "BRAND_MIN_CONFIDENCE",
        os.getenv("PARTIAL_BRAND_MIN_CONFIDENCE", "60"),
    )
)
# Brand boxes this many pixels or smaller (both sides, original frame) are
# dropped as unreadable.
BRAND_MIN_BOX_PX = int(os.getenv("BRAND_MIN_BOX_PX", "15"))

UNIDENTIFIED_BRAND_LABELS = {
    "unknown",
    "unknown brand",
    "unidentified",
    "unidentified brand",
    "unidentified logo",
    "n/a",
    "null",
}
AI_DETECTION_BOX_COLOR_BGR = (248, 189, 56)
AI_DETECTION_LABEL_COLOR_BGR = (56, 35, 16)

DATA_DIR = Path(os.getenv("DATA_DIR", str(ROOT / "data" / "sessions")))
DATA_DIR.mkdir(parents=True, exist_ok=True)

TEMP_SOURCE_DIR = Path(
    os.getenv(
        "TEMP_SOURCE_DIR",
        str(Path(tempfile.gettempdir()) / "golf_source_sessions"),
    )
)
TEMP_SOURCE_DIR.mkdir(parents=True, exist_ok=True)

DEFAULT_VIDEO_PATH = Path(os.getenv(
    "DEFAULT_VIDEO_PATH",
    str(Path.home() / "Downloads" / "videoplayback (2).mp4"),
))
DEFAULT_AUDITED_PATH = Path(os.getenv(
    "DEFAULT_AUDITED_PATH",
    str(Path.home() / "Downloads" / "Nexo Championship D1 Audited.csv"),
))
DEFAULT_UNAUDITED_PATH = Path(os.getenv(
    "DEFAULT_UNAUDITED_PATH",
    str(Path.home() / "Downloads" / "unaudited Nexo Output.xlsx"),
))
DEFAULT_SESSION_ID = "nexo-championship-d1"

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

# Bulk analysis: an asyncio job runner schedules frames onto a shared thread
# pool, so up to BULK_ANALYSIS_CONCURRENCY OpenAI requests run in parallel
# across all bulk jobs. Job state is only mutated on the event loop thread.
BULK_ANALYSIS_CONCURRENCY = max(
    1,
    min(32, int(os.getenv("BULK_ANALYSIS_CONCURRENCY", "8"))),
)
BULK_ANALYSIS_MAX_FRAMES = 500
BULK_RETRY_STATUS_CODES = {429, 502, 503}
BULK_RETRY_DELAYS_SECONDS = (5, 15)
BULK_JOB_RETENTION = 20
BULK_EXECUTOR = ThreadPoolExecutor(
    max_workers=BULK_ANALYSIS_CONCURRENCY,
    thread_name_prefix="bulk-analysis",
)
BULK_JOBS: dict[str, dict[str, Any]] = {}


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

    bootstrap_default_session()

    yield

    for job in BULK_JOBS.values():
        job["cancel_requested"] = True
    BULK_EXECUTOR.shutdown(wait=False, cancel_futures=True)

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


def save_json_file(destination: Path, data: dict[str, Any]) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = destination.with_name(
        f".{destination.stem}.{uuid.uuid4().hex}.tmp"
    )

    try:
        temporary_path.write_text(
            json.dumps(data, ensure_ascii=False),
            encoding="utf-8",
        )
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
        "default_reasoning_effort": OPENAI_REASONING_EFFORT,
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


def bootstrap_default_session() -> dict[str, Any] | None:
    if DEFAULT_SESSION_ID in SESSIONS:
        return SESSIONS[DEFAULT_SESSION_ID]

    missing_paths = [
        path
        for path in (
            DEFAULT_VIDEO_PATH,
            DEFAULT_AUDITED_PATH,
            DEFAULT_UNAUDITED_PATH,
        )
        if not path.is_file()
    ]
    if missing_paths:
        logger.warning(
            "Default Nexo session unavailable; missing files: %s",
            ", ".join(str(path) for path in missing_paths),
        )
        return None

    folder = DATA_DIR / DEFAULT_SESSION_ID
    folder.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(DEFAULT_VIDEO_PATH))
    if not cap.isOpened():
        logger.warning(
            "Default Nexo session unavailable; could not open video: %s",
            DEFAULT_VIDEO_PATH,
        )
        return None

    fps = float(cap.get(cv2.CAP_PROP_FPS))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()

    if not math.isfinite(fps) or fps <= 0 or total_frames <= 0:
        logger.warning(
            "Default Nexo session unavailable; invalid video metadata."
        )
        return None

    interval = 2.0
    try:
        audited, audited_stats = load_annotation_file(
            DEFAULT_AUDITED_PATH,
            include_filtered=False,
            image_name_base=1,
        )
        unaudited, unaudited_stats = load_annotation_file(
            DEFAULT_UNAUDITED_PATH,
            include_filtered=False,
            image_name_base=1,
        )
    except Exception as exc:
        logger.exception(
            "Could not load default Nexo annotation sources: %s",
            exc,
        )
        return None

    session = {
        "id": DEFAULT_SESSION_ID,
        "folder": folder,
        "source_folder": None,
        "video_path": DEFAULT_VIDEO_PATH,
        "video_name": DEFAULT_VIDEO_PATH.name,
        "fps": fps,
        "total_frames": total_frames,
        "duration": total_frames / fps,
        "width": width,
        "height": height,
        "interval": interval,
        "total_samples": int(
            math.ceil((total_frames / fps) / interval)
        ),
        "coordinate_width": 720,
        "coordinate_height": 576,
        "image_name_base": 1,
        "audited": audited,
        "unaudited": unaudited,
        "audited_stats": audited_stats,
        "unaudited_stats": unaudited_stats,
        "audited_name": DEFAULT_AUDITED_PATH.name,
        "unaudited_name": DEFAULT_UNAUDITED_PATH.name,
        "annotations_ready": True,
    }

    SESSIONS[DEFAULT_SESSION_ID] = session
    VIDEO_LOCKS[DEFAULT_SESSION_ID] = Lock()
    logger.info(
        "Default Nexo session loaded | video=%s | audited=%s | unaudited=%s",
        DEFAULT_VIDEO_PATH,
        DEFAULT_AUDITED_PATH,
        DEFAULT_UNAUDITED_PATH,
    )
    return session


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/default-session")
def get_default_session() -> dict[str, Any]:
    session = SESSIONS.get(DEFAULT_SESSION_ID)
    if not session:
        session = bootstrap_default_session()
    if not session:
        raise HTTPException(
            503,
            "Default Nexo session files are unavailable. Check the configured paths.",
        )
    return build_metadata(session)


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


def _render_annotation_sides(
    session: dict[str, Any],
    sample_number: int,
    frame: Any,
) -> dict[str, dict[str, Any]]:
    results = {}
    for key in ("unaudited", "audited"):
        annotations = session.get(key, {}).get(sample_number, [])
        annotated = draw_annotations(
            frame.copy(),
            annotations,
            session["coordinate_width"],
            session["coordinate_height"],
        )
        frame_path = (
            session["folder"]
            / "frames"
            / "compare"
            / f"sample_{sample_number}_{key}.jpg"
        )
        image_bytes = encode_and_save_frame(
            annotated,
            frame_path,
            quality=88,
        )
        results[key] = {
            "image": base64.b64encode(image_bytes).decode("ascii"),
            "box_count": len(annotations),
            "labels": [annotation["label"] for annotation in annotations],
        }
    return results


def _map_view_detections(
    detections: list[Any],
    views_by_id: dict[str, dict[str, Any]],
    frame_width: int,
    frame_height: int,
) -> list[dict[str, Any]]:
    mapped_detections = []
    for item in detections:
        if not isinstance(item, dict):
            continue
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
    return mapped_detections


def _draw_ai_detections(
    frame: Any,
    detections: list[dict[str, Any]],
    hole_numbers: list[dict[str, Any]] | None = None,
) -> Any:
    frame_height, frame_width = frame.shape[:2]

    labeled_detections = [
        (
            detection["bbox_1000"],
            "-".join(
                value.strip()
                for value in (
                    detection.get("brand"),
                    detection.get("location_category"),
                    detection.get("location_sub_category"),
                )
                if isinstance(value, str) and value.strip()
            ),
        )
        for detection in detections
    ]
    labeled_detections.extend(
        (
            detection["bbox_1000"],
            f"Hole number {detection['hole_number']}",
        )
        for detection in hole_numbers or []
    )

    for box, label in labeled_detections:
        x1, y1, x2, y2 = box
        x1 = max(0, min(frame_width - 1, math.floor(x1 * frame_width / 1000)))
        y1 = max(0, min(frame_height - 1, math.floor(y1 * frame_height / 1000)))
        x2 = max(0, min(frame_width - 1, math.ceil(x2 * frame_width / 1000)))
        y2 = max(0, min(frame_height - 1, math.ceil(y2 * frame_height / 1000)))
        if x2 <= x1 or y2 <= y1:
            continue

        cv2.rectangle(
            frame,
            (x1, y1),
            (x2, y2),
            AI_DETECTION_BOX_COLOR_BGR,
            2,
        )

        if not label:
            continue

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
            AI_DETECTION_LABEL_COLOR_BGR,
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
    results = _render_annotation_sides(session, sample_number, frame)
    return {"sample_number": sample_number, "timestamp_seconds": round(timestamp, 3),
            "source_frame_index": source_index, "unaudited": results["unaudited"],
            "audited": results["audited"]}


def read_source_sample(session_id: str, session: dict[str, Any], sample_number: int):
    source_index = int(round((sample_number - 1) * session["interval"] * session["fps"]))
    validate_sample_number(session, sample_number, source_index)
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


def validate_sample_number(
    session: dict[str, Any],
    sample_number: int,
    source_index: int | None = None,
) -> int:
    if sample_number < 1 or sample_number > session["total_samples"]:
        raise HTTPException(
            422,
            f"Frame number must be between 1 and {session['total_samples']}.",
        )
    if source_index is None:
        source_index = int(
            round((sample_number - 1) * session["interval"] * session["fps"])
        )
    if source_index >= session["total_frames"]:
        raise HTTPException(
            404,
            "The selected sample falls outside the readable video frames.",
        )
    return source_index


def read_matching_saved_analysis(
    session: dict[str, Any],
    sample_number: int,
    version: int,
    model: str,
    reasoning_effort: str,
) -> dict[str, Any] | None:
    """Return valid metadata from this version/model/reasoning cache folder."""
    metadata_path = (
        ai_analysis_directory(session, version, model, reasoning_effort)
        / f"sample_{sample_number}.json"
    )
    if not metadata_path.is_file():
        return None
    try:
        result = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    if (
        not isinstance(result, dict)
        or result.get("sample_number") != sample_number
        or result.get("analysis_version", version) != version
        or result.get("model", model) != model
        or result.get("reasoning_effort", reasoning_effort) != reasoning_effort
        or not isinstance(result.get("brand_list"), list)
        or not isinstance(result.get("hole_number_list", []), list)
    ):
        return None
    result["analysis_version"] = version
    result["model"] = model
    result["reasoning_effort"] = reasoning_effort
    result.setdefault("hole_number_list", [])
    return result


def load_cached_ai_analysis(
    session: dict[str, Any],
    sample_number: int,
    source_index: int,
    version: int = 1,
    model: str = DEFAULT_OPENAI_VISION_MODEL,
    reasoning_effort: str = OPENAI_REASONING_EFFORT,
) -> dict[str, Any] | None:
    cached_result = read_matching_saved_analysis(
        session,
        sample_number,
        version,
        model,
        reasoning_effort,
    )
    if cached_result is None:
        return None
    cached_result["cached_image_only"] = False

    image_path = (
        ai_analysis_directory(session, version, model, reasoning_effort)
        / f"sample_{sample_number}.jpg"
    )
    if image_path.is_file():
        try:
            cached_result["annotated_image"] = base64.b64encode(
                image_path.read_bytes()
            ).decode("ascii")
        except OSError:
            pass  # The frontend draws the saved boxes over the frame instead.

    return cached_result


def ai_analysis_directory(
    session: dict[str, Any],
    version: int,
    model: str = DEFAULT_OPENAI_VISION_MODEL,
    reasoning_effort: str = OPENAI_REASONING_EFFORT,
) -> Path:
    if version not in (1, 2, 3):
        raise ValueError(f"Unsupported AI analysis version: {version}")
    if model not in OPENAI_VISION_MODELS:
        raise ValueError(f"Unsupported OpenAI vision model: {model}")
    if reasoning_effort not in OPENAI_REASONING_EFFORTS:
        raise ValueError(
            f"Unsupported OpenAI reasoning effort: {reasoning_effort}"
        )

    version_folder = {1: "analyzed", 2: "analyzed_v2", 3: "analyzed_v3"}[version]
    model_folder = model.replace(".", "_").replace("-", "_")
    folder_name = f"{version_folder}_{model_folder}"
    if reasoning_effort != OPENAI_REASONING_EFFORT:
        folder_name = f"{folder_name}_{reasoning_effort}"
    return session["folder"] / "frames" / folder_name


def load_v2_prompt(version: int = 2) -> tuple[str, list[str]]:
    """Load the focused (target-brand) prompt for version 2 or 3."""
    prompt_path = V3_PROMPT_PATH if version == 3 else V2_PROMPT_PATH
    try:
        prompt = prompt_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise HTTPException(
            500,
            f"Could not read the Version {version} AI prompt configuration.",
        ) from exc

    start_index = prompt.find(V2_BRAND_LIST_START)
    end_index = prompt.find(V2_BRAND_LIST_END)
    if start_index < 0 or end_index <= start_index:
        raise HTTPException(
            500,
            f"The Version {version} prompt is missing its target-brand list markers.",
        )

    list_start = start_index + len(V2_BRAND_LIST_START)
    brand_section = prompt[list_start:end_index]
    brand_names = []
    for line in brand_section.splitlines():
        name = line.strip()
        if not name or name.startswith("#") or name.startswith("<!--"):
            continue
        if name.startswith("- "):
            name = name[2:].strip()
        if name:
            brand_names.append(name)

    if not brand_names:
        raise HTTPException(
            400,
            (
                "Add at least one target brand between TARGET_BRANDS_START "
                f"and TARGET_BRANDS_END in {prompt_path.relative_to(BACKEND_DIR).as_posix()}."
            ),
        )

    configured_prompt = (
        prompt[:list_start]
        + "\n"
        + "\n".join(f"- {name}" for name in brand_names)
        + "\n"
        + prompt[end_index:]
    )
    return configured_prompt, brand_names


@app.get("/api/sessions/{session_id}/review/{sample_number}")
def get_review_frame(session_id: str, sample_number: int):
    session = SESSIONS.get(session_id)
    if not session:
        raise HTTPException(404, "Video session not found. Upload the video again.")

    frame, source_index = read_source_sample(session_id, session, sample_number)
    success, encoded = cv2.imencode(
        ".jpg",
        frame,
        [int(cv2.IMWRITE_JPEG_QUALITY), 90],
    )
    if not success:
        raise HTTPException(500, "Could not encode the requested video frame.")

    if (
        session.get("annotations_ready", False)
        and sample_number in get_comparison_frames(session)
    ):
        sides = _render_annotation_sides(session, sample_number, frame)
    else:
        sides = {
            key: {"image": "", "box_count": 0, "labels": []}
            for key in ("unaudited", "audited")
        }
    return {
        "sample_number": sample_number,
        "timestamp_seconds": round((sample_number - 1) * session["interval"], 3),
        "source_frame_index": source_index,
        "image": base64.b64encode(encoded.tobytes()).decode("ascii"),
        "width": int(frame.shape[1]),
        "height": int(frame.shape[0]),
        "unaudited": sides["unaudited"],
        "audited": sides["audited"],
    }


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


def _log_llm_input(
    sample_number: Any,
    version: Any,
    model: str,
    reasoning_effort: Any,
    messages: list[dict[str, Any]],
) -> None:
    """Log the exact LLM input; base64 image data is replaced by its size."""
    lines: list[str] = []
    for message in messages:
        content = message["content"]
        if isinstance(content, str):
            lines.append(f"[{message['role']}]\n{content}")
            continue
        for part in content:
            if part.get("type") == "image_url":
                url = part["image_url"]["url"]
                lines.append(
                    f"[{message['role']}] <image detail="
                    f"{part['image_url'].get('detail')} base64_chars={len(url)}>"
                )
            else:
                lines.append(f"[{message['role']}] {part.get('text')}")
    logger.info(
        "LLM RAW INPUT | sample=%s | version=%s | model=%s | effort=%s\n%s",
        sample_number,
        version,
        model,
        reasoning_effort,
        "\n".join(lines),
    )


@app.get("/api/sessions/{session_id}/analysis/{sample_number}")
def get_saved_ai_analysis(
    session_id: str,
    sample_number: int,
    version: int = 1,
    model: str = DEFAULT_OPENAI_VISION_MODEL,
    reasoning_effort: str = OPENAI_REASONING_EFFORT,
):
    if version not in (1, 2, 3):
        raise HTTPException(422, "Analysis version must be 1, 2 or 3.")
    if model not in OPENAI_VISION_MODELS:
        raise HTTPException(422, "Unsupported OpenAI vision model.")
    if reasoning_effort not in OPENAI_REASONING_EFFORTS:
        raise HTTPException(422, "Unsupported OpenAI reasoning effort.")

    session = SESSIONS.get(session_id)
    if not session:
        raise HTTPException(404, "Video session not found. Upload the video again.")

    source_index = validate_sample_number(session, sample_number)
    cached_result = load_cached_ai_analysis(
        session,
        sample_number,
        source_index,
        version,
        model,
        reasoning_effort,
    )
    if cached_result is not None:
        return cached_result

    analysis_dir = ai_analysis_directory(session, version, model, reasoning_effort)
    metadata_path = analysis_dir / f"sample_{sample_number}.json"
    image_path = analysis_dir / f"sample_{sample_number}.jpg"
    if metadata_path.is_file() or not image_path.is_file():
        raise HTTPException(404, "No saved AI analysis for this frame.")
    try:
        image_bytes = image_path.read_bytes()
    except OSError as exc:
        raise HTTPException(500, "Could not read the saved AI frame image.") from exc

    return {
        "sample_number": sample_number,
        "analysis_version": version,
        "timestamp_seconds": round((sample_number - 1) * session["interval"], 3),
        "source_frame_index": source_index,
        "brand_list": [],
        "hole_number_list": [],
        "model": model,
        "reasoning_effort": reasoning_effort,
        "annotated_image": base64.b64encode(image_bytes).decode("ascii"),
        "cached_image_only": True,
    }


@app.post("/api/sessions/{session_id}/analyze/{sample_number}")
def analyze_ai_frame(
    session_id: str,
    sample_number: int,
    version: int = 1,
    model: str = DEFAULT_OPENAI_VISION_MODEL,
    reasoning_effort: str = OPENAI_REASONING_EFFORT,
):
    if version not in (1, 2, 3):
        raise HTTPException(422, "Analysis version must be 1, 2 or 3.")
    if model not in OPENAI_VISION_MODELS:
        raise HTTPException(422, "Unsupported OpenAI vision model.")
    if reasoning_effort not in OPENAI_REASONING_EFFORTS:
        raise HTTPException(422, "Unsupported OpenAI reasoning effort.")

    session = SESSIONS.get(session_id)
    if not session:
        raise HTTPException(
            status_code=404,
            detail="Video session not found. Upload the video again."
        )

    source_index = validate_sample_number(session, sample_number)

    focused_prompt = None
    target_brand_names: list[str] = []
    if version in (2, 3):
        focused_prompt, target_brand_names = load_v2_prompt(version)

    if not OPENAI_API_KEY:
        raise HTTPException(
            status_code=503,
            detail=(
                "OpenAI API key is not configured. "
                "Set OPENAI_API_KEY in backend/.env."
            )
        )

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

    try:
        analysis_views = build_analysis_views(frame, single_view=version == 3)
    except ValueError as exc:
        raise HTTPException(
            status_code=500,
            detail="Could not encode the frame regions for analysis.",
        ) from exc

    try:
        from openai import OpenAI

        # 4. Load the detection prompt and authoritative Markdown taxonomy
        taxonomy = load_golf_prompt_and_taxonomy()

        golf_prompt = focused_prompt if version in (2, 3) else taxonomy["prompt"]

        allowed_categories = taxonomy["categories"]

        locations_by_category = taxonomy["locations_by_category"]

        location_to_category = taxonomy["location_to_category"]

        raw_to_normalized = taxonomy["raw_to_normalized"]

        allowed_subcategories = list(location_to_category.keys())

        # 5. Create OpenAI client using backend API key
        client = OpenAI(
            api_key=OPENAI_API_KEY,
            timeout=90.0,
            max_retries=3,
        )

        brand_schema: dict[str, Any] = {
            "type": ["string", "null"]
        }
        if version in (2, 3):
            brand_schema["enum"] = [*target_brand_names, None]

        # 6. Structured response schema
        brand_item_properties: dict[str, Any] = {
            "confidence": {
                "type": "integer",
                "minimum": 0,
                "maximum": 100,
            },
        }
        brand_item_required = ["confidence"]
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
                            "brand": brand_schema,
                            **brand_item_properties,
                            "location_category": {
                                "type": ["string", "null"],
                                "enum": [*allowed_categories, None]
                            },
                            "location_sub_category": {
                                "type": ["string", "null"]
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
                            *brand_item_required,
                            "location_category",
                            "location_sub_category",
                            "bbox_1000"
                        ]
                    }
                },
                "hole_number_list": {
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
                            "hole_number": {
                                "type": "integer",
                                "minimum": 1,
                                "maximum": 18,
                            },
                            "bbox_1000": {
                                "type": "array",
                                "items": {
                                    "type": "integer",
                                    "minimum": 0,
                                    "maximum": 1000,
                                },
                                "minItems": 4,
                                "maxItems": 4,
                            },
                        },
                        "required": [
                            "view_id",
                            "hole_number",
                            "bbox_1000",
                        ],
                    },
                },
            },
            "required": ["brand_list", "hole_number_list"],
        }

        # 7. Insert taxonomy sections (both versions) and the response example.
        golf_prompt = golf_prompt.replace(
            "{taxonomy_text_g}",
            taxonomy["taxonomy_text_g"],
        ).replace(
            "{taxonomy_text_c}",
            taxonomy["taxonomy_text_c"],
        )
        golf_prompt = golf_prompt.replace(
            "{json_schema}",
            (
                '{"brand_list":[{"view_id":"top_left","brand":"Example Brand",'
                + '"confidence":95,'
                + '"location_category":"Player Apparel",'
                '"location_sub_category":"Hat Front",'
                '"bbox_1000":[100,100,200,200]},'
                '{"view_id":"top_right","brand":null,'
                + '"confidence":40,'
                + '"location_category":null,"location_sub_category":null,'
                '"bbox_1000":[300,300,350,350]}],'
                '"hole_number_list":[{"view_id":"top_left",'
                '"hole_number":9,"bbox_1000":[50,20,80,80]}]}'
            ),
        )

        # 8. Send frame to OpenAI Vision and record usage for this API key.
        openai_started_at = datetime.now(timezone.utc)
        openai_started = time.perf_counter()
        request_messages = [
            {
                "role": "system",
                "content": golf_prompt
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": (
                            "Detect all eligible brands and any explicit "
                            "current-hole number in these regions. Use "
                            "region-relative coordinates and preserve "
                            "unidentified-logo boxes."
                        ),
                    },
                    *[
                        content_part
                        for view in analysis_views
                        for content_part in (
                            {
                                "type": "text",
                                "text": (
                                    f"Region {view['view_id']} "
                                    f"(view_id={view['view_id']})."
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
        _log_llm_input(
            sample_number, version, model, reasoning_effort, request_messages
        )
        try:
            response = client.chat.completions.create(
                model=model,
                reasoning_effort=reasoning_effort,
                response_format={
                    "type": "json_schema",
                    "json_schema": {
                        "name": "golf_advertisement_analysis",
                        "strict": True,
                        "schema": schema
                    }
                },
                messages=request_messages,
            )
        except Exception as exc:
            append_openai_usage({
                "timestamp_utc": openai_started_at.isoformat(),
                "session_id": session_id,
                "sample_number": sample_number,
                "analysis_version": version,
                "model": model,
                "reasoning_effort": reasoning_effort,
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
            "analysis_version": version,
            "model": model,
            "reasoning_effort": reasoning_effort,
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
        raw_output = response.choices[0].message.content or ""
        logger.info(
            "LLM RAW OUTPUT | sample=%s | finish_reason=%s | request_id=%s\n%s",
            sample_number,
            response.choices[0].finish_reason,
            response.id,
            raw_output,
        )
        result = json.loads(raw_output or "{}")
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
        mapped_detections = _map_view_detections(
            result.get("brand_list", []),
            views_by_id,
            frame_width,
            frame_height,
        )

        confident_detections = []
        for item in mapped_detections:
            confidence = item.get("confidence")
            valid_confidence = (
                not isinstance(confidence, bool)
                and isinstance(confidence, (int, float))
            )
            if not valid_confidence or confidence < BRAND_MIN_CONFIDENCE:
                logger.info(
                    "Dropped low-confidence brand | sample=%s | "
                    "brand=%s | confidence=%s | min=%s",
                    sample_number,
                    item.get("brand"),
                    confidence,
                    BRAND_MIN_CONFIDENCE,
                )
                continue
            # bbox_1000 is frame-normalised (0-1000) after view mapping.
            x1, y1, x2, y2 = item["bbox_1000"]
            box_w_px = (x2 - x1) * frame_width / 1000
            box_h_px = (y2 - y1) * frame_height / 1000
            if (
                box_w_px <= BRAND_MIN_BOX_PX
                and box_h_px <= BRAND_MIN_BOX_PX
            ):
                logger.info(
                    "Dropped tiny brand box | sample=%s | brand=%s | "
                    "size=%.1fx%.1f px | max=%s",
                    sample_number,
                    item.get("brand"),
                    box_w_px,
                    box_h_px,
                    BRAND_MIN_BOX_PX,
                )
                continue
            confident_detections.append(item)
        mapped_detections = confident_detections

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
        mapped_hole_numbers = []
        for item in _map_view_detections(
            result.get("hole_number_list", []),
            views_by_id,
            frame_width,
            frame_height,
        ):
            hole_number = item.get("hole_number")
            if (
                isinstance(hole_number, bool)
                or not isinstance(hole_number, int)
                or not 1 <= hole_number <= 18
            ):
                continue
            item["brand"] = f"Hole number {hole_number}"
            item["location_category"] = None
            item["location_sub_category"] = None
            mapped_hole_numbers.append(item)

        mapped_hole_numbers = remove_overlapping_view_duplicates(
            mapped_hole_numbers,
            views_by_id,
        )
        cleaned_hole_numbers = [
            {
                "hole_number": item["hole_number"],
                "bbox_1000": item["bbox_1000"],
            }
            for item in mapped_hole_numbers
        ]
        logger.info(
            "AI consolidated detections | sample=%s | count=%s | detections=%s",
            sample_number,
            len(mapped_detections) + len(cleaned_hole_numbers),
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
                ] + [
                    {
                        "hole_number": item["hole_number"],
                        "bbox_1000": item["bbox_1000"],
                    }
                    for item in cleaned_hole_numbers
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

            # Second: resolve raw-label variants from the Markdown alias section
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

            cleaned_item = {
                "brand": brand,
                "location_category": category,
                "location_sub_category": normalized_location,
                "bbox_1000": [x1, y1, x2, y2],
            }
            if "confidence" in item:
                cleaned_item["confidence"] = item["confidence"]
            cleaned.append(cleaned_item)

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

        # 11. Save the extracted frame with the validated AI boxes and labels.
        analyzed_frame_path = (
            ai_analysis_directory(session, version, model, reasoning_effort)
            / f"sample_{sample_number}.jpg"
        )
        analysis_result = {
            "sample_number": sample_number,
            "analysis_version": version,
            "reasoning_effort": reasoning_effort,
            "timestamp_seconds": round(
                (sample_number - 1) * session["interval"],
                3
            ),
            "source_frame_index": source_index,
            "brand_list": cleaned,
            "hole_number_list": cleaned_hole_numbers,
            "model": model,
        }
        save_json_file(
            analyzed_frame_path.with_suffix(".json"),
            analysis_result,
        )
        annotated_frame = _draw_ai_detections(
            frame.copy(),
            cleaned,
            cleaned_hole_numbers,
        )
        annotated_image = encode_and_save_frame(
            annotated_frame,
            analyzed_frame_path,
            quality=92,
        )

        return {
            **analysis_result,
            "annotated_image": base64.b64encode(annotated_image).decode("ascii"),
            "cached_image_only": False,
        }

    except HTTPException:
        raise

    except Exception as exc:

        status = getattr(exc, "status_code", None)
        logger.exception(
            "OpenAI frame analysis failed for session=%s sample=%s version=%s "
            "(status=%s, error=%s)",
            session_id,
            sample_number,
            version,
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
                    f"OpenAI model '{model}' was not found or "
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


class BulkAnalysisRequest(BaseModel):
    sample_numbers: list[int] = Field(min_length=1)
    version: int = 1
    model: str = DEFAULT_OPENAI_VISION_MODEL
    reasoning_effort: str = OPENAI_REASONING_EFFORT


def _bulk_analyze_one(
    session_id: str,
    sample_number: int,
    version: int,
    model: str,
    reasoning_effort: str,
) -> dict[str, Any]:
    """Analyze one frame on a worker thread; reuse a saved result if present."""
    session = SESSIONS.get(session_id)
    if not session:
        raise HTTPException(404, "Video session not found. Upload the video again.")

    saved = read_matching_saved_analysis(
        session,
        sample_number,
        version,
        model,
        reasoning_effort,
    )
    if saved is not None:
        return {
            "cached": True,
            "brand_count": len(saved["brand_list"]),
            "hole_count": len(saved["hole_number_list"]),
        }

    result = analyze_ai_frame(
        session_id,
        sample_number,
        version,
        model,
        reasoning_effort,
    )
    return {
        "cached": False,
        "brand_count": len(result.get("brand_list") or []),
        "hole_count": len(result.get("hole_number_list") or []),
    }


async def _run_bulk_job(job: dict[str, Any]) -> None:
    loop = asyncio.get_running_loop()
    semaphore = asyncio.Semaphore(BULK_ANALYSIS_CONCURRENCY)

    async def process(item: dict[str, Any]) -> None:
        async with semaphore:
            if job["cancel_requested"]:
                item["status"] = "cancelled"
                return
            item["status"] = "running"
            started = time.perf_counter()
            for attempt in range(len(BULK_RETRY_DELAYS_SECONDS) + 1):
                try:
                    outcome = await loop.run_in_executor(
                        BULK_EXECUTOR,
                        _bulk_analyze_one,
                        job["session_id"],
                        item["sample_number"],
                        job["version"],
                        job["model"],
                        job["reasoning_effort"],
                    )
                except HTTPException as exc:
                    retryable = (
                        exc.status_code in BULK_RETRY_STATUS_CODES
                        and attempt < len(BULK_RETRY_DELAYS_SECONDS)
                        and not job["cancel_requested"]
                    )
                    if retryable:
                        item["retries"] = attempt + 1
                        await asyncio.sleep(BULK_RETRY_DELAYS_SECONDS[attempt])
                        continue
                    item["status"] = "failed"
                    item["error"] = str(exc.detail)
                    break
                except Exception:
                    logger.exception(
                        "Bulk analysis failed | job=%s | sample=%s",
                        job["job_id"],
                        item["sample_number"],
                    )
                    item["status"] = "failed"
                    item["error"] = "Unexpected error while analyzing this frame."
                    break
                else:
                    item["status"] = "cached" if outcome["cached"] else "done"
                    item["brand_count"] = outcome["brand_count"]
                    item["hole_count"] = outcome["hole_count"]
                    item["error"] = None
                    break
            item["seconds"] = round(time.perf_counter() - started, 2)

    try:
        await asyncio.gather(*(process(item) for item in job["items"]))
    finally:
        job["status"] = "cancelled" if job["cancel_requested"] else "completed"
        job["finished_at"] = time.time()
        logger.info(
            "Bulk analysis finished | job=%s | status=%s | frames=%s | %.1fs",
            job["job_id"],
            job["status"],
            len(job["items"]),
            job["finished_at"] - job["started_at"],
        )


def _bulk_job_snapshot(
    job: dict[str, Any],
    include_items: bool = True,
) -> dict[str, Any]:
    counts = Counter(item["status"] for item in job["items"])
    end_time = job["finished_at"] or time.time()
    snapshot = {
        "job_id": job["job_id"],
        "session_id": job["session_id"],
        "version": job["version"],
        "model": job["model"],
        "reasoning_effort": job["reasoning_effort"],
        "status": job["status"],
        "concurrency": BULK_ANALYSIS_CONCURRENCY,
        "total": len(job["items"]),
        "counts": {
            status: counts.get(status, 0)
            for status in (
                "queued", "running", "done", "cached", "failed", "cancelled",
            )
        },
        "elapsed_seconds": round(end_time - job["started_at"], 1),
    }
    if include_items:
        snapshot["items"] = [
            {
                key: item.get(key)
                for key in (
                    "sample_number", "status", "brand_count", "hole_count",
                    "error", "retries", "seconds",
                )
            }
            for item in job["items"]
        ]
    return snapshot


def _prune_bulk_jobs() -> None:
    """Forget the oldest finished jobs once more than the retention limit exist."""
    finished = sorted(
        (job for job in BULK_JOBS.values() if job["status"] != "running"),
        key=lambda job: job["started_at"],
    )
    excess = len(BULK_JOBS) - BULK_JOB_RETENTION
    for job in finished[:max(0, excess)]:
        BULK_JOBS.pop(job["job_id"], None)


@app.post("/api/sessions/{session_id}/analyze-bulk")
async def start_bulk_analysis(session_id: str, request: BulkAnalysisRequest):
    if request.version not in (1, 2, 3):
        raise HTTPException(422, "Analysis version must be 1, 2 or 3.")
    if request.model not in OPENAI_VISION_MODELS:
        raise HTTPException(422, "Unsupported OpenAI vision model.")
    if request.reasoning_effort not in OPENAI_REASONING_EFFORTS:
        raise HTTPException(422, "Unsupported OpenAI reasoning effort.")
    session = SESSIONS.get(session_id)
    if not session:
        raise HTTPException(404, "Video session not found. Upload the video again.")
    if not OPENAI_API_KEY:
        raise HTTPException(
            503,
            "OpenAI API key is not configured. Set OPENAI_API_KEY in backend/.env.",
        )
    if request.version in (2, 3):
        load_v2_prompt(request.version)  # Fail fast on a broken prompt config.

    sample_numbers = list(dict.fromkeys(request.sample_numbers))
    if len(sample_numbers) > BULK_ANALYSIS_MAX_FRAMES:
        raise HTTPException(
            422,
            f"A bulk job can contain at most {BULK_ANALYSIS_MAX_FRAMES} frames.",
        )
    invalid: list[int] = []
    for sample_number in sample_numbers:
        try:
            validate_sample_number(session, sample_number)
        except HTTPException:
            invalid.append(sample_number)
    if invalid:
        shown = ", ".join(str(number) for number in invalid[:10])
        more = f" and {len(invalid) - 10} more" if len(invalid) > 10 else ""
        raise HTTPException(
            422,
            f"Frame numbers outside 1-{session['total_samples']} or the "
            f"readable video: {shown}{more}.",
        )

    for job in BULK_JOBS.values():
        if (
            job["status"] == "running"
            and job["session_id"] == session_id
            and job["version"] == request.version
            and job["model"] == request.model
            and job["reasoning_effort"] == request.reasoning_effort
        ):
            raise HTTPException(
                409,
                "A bulk analysis with this version, model, and reasoning "
                "effort is already running. Wait for it to finish or cancel it.",
            )

    job_id = uuid.uuid4().hex
    job = {
        "job_id": job_id,
        "session_id": session_id,
        "version": request.version,
        "model": request.model,
        "reasoning_effort": request.reasoning_effort,
        "status": "running",
        "cancel_requested": False,
        "started_at": time.time(),
        "finished_at": None,
        "items": [
            {"sample_number": number, "status": "queued"}
            for number in sample_numbers
        ],
    }
    BULK_JOBS[job_id] = job
    _prune_bulk_jobs()
    job["task"] = asyncio.create_task(_run_bulk_job(job))
    logger.info(
        "Bulk analysis started | job=%s | session=%s | version=%s | model=%s "
        "| reasoning_effort=%s | frames=%s | concurrency=%s",
        job_id,
        session_id,
        request.version,
        request.model,
        request.reasoning_effort,
        len(sample_numbers),
        BULK_ANALYSIS_CONCURRENCY,
    )
    return _bulk_job_snapshot(job)


@app.get("/api/sessions/{session_id}/bulk-jobs")
async def list_bulk_jobs(session_id: str):
    jobs = sorted(
        (job for job in BULK_JOBS.values() if job["session_id"] == session_id),
        key=lambda job: job["started_at"],
        reverse=True,
    )
    return [_bulk_job_snapshot(job, include_items=False) for job in jobs]


@app.get("/api/bulk-jobs/{job_id}")
async def get_bulk_job(job_id: str):
    job = BULK_JOBS.get(job_id)
    if not job:
        raise HTTPException(404, "Bulk analysis job not found.")
    return _bulk_job_snapshot(job)


@app.post("/api/bulk-jobs/{job_id}/cancel")
async def cancel_bulk_job(job_id: str):
    job = BULK_JOBS.get(job_id)
    if not job:
        raise HTTPException(404, "Bulk analysis job not found.")
    job["cancel_requested"] = True
    return _bulk_job_snapshot(job)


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
