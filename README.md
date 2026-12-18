# Nexo Annotation Comparison Viewer

A local web application for comparing the same sampled video frame across annotation and AI-detection sources:

- **Unaudited**: annotations before human correction (CSV or XLSX/XLS)
- **Audited**: annotations after human correction (CSV)

The viewer reuses the existing annotation pipeline's mapping, coordinate conversion and label drawing conventions. A shared review workspace can show **Unaudited | Audited**, **Unaudited | AI detected**, **Audited | AI detected**, or all three panels. The AI panel analyzes the original video frame with OpenAI vision and does not require either annotation file.

## Existing project assumptions retained

- `Image Name` is a 1-based sampled-image number by default.
- Sample 1 maps to 0 seconds, sample 2 to 2 seconds, sample 3 to 4 seconds when interval is 2 seconds.
- Source frame index is `round((sample_number - 1) * interval_seconds * video_fps)`.
- Required columns: `Pictograph Name`, `Image Name`, `Hit Width`, `Hit Height`, `Hit Centre X`, `Hit Centre Y`.
- `Hit Width`/`Hit Height` and centre coordinates are interpreted against a 720x576 reference canvas by default, scaled to the uploaded video's resolution.
- `Filtered=Yes` rows and `On-screen=0` rows are excluded by default. The upload screen offers an option to include filtered rows; off-screen rows remain excluded, matching the previous script.
- Multiple annotation rows with the same Image Name are all drawn on the selected sample.
- Annotation comparisons navigate the sorted union of valid sample numbers listed in the audited or unaudited file. If a number appears in only one file, the other annotation panel shows no annotations for that sample. When an AI panel is selected, any sampled video frame can be loaded. The horizontal frame-information bar can be collapsed to give the panels more room; frame selection stays beside the view buttons, with previous/next navigation below.

**Important:** This preserves the previous two-second sampling formula that matched your Image Name 36 check. It does not use the alternate “every two raw video frames” interpretation.

## Run locally (Windows PowerShell)

### Backend

```powershell
cd backend
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

Backend health: http://localhost:8000/api/health
API docs: http://localhost:8000/docs

### Frontend (new terminal)

```powershell
cd frontend
npm install
npm run dev
```

Open http://localhost:5173.

## Project structure and verification

- `backend/app/main.py` configures the FastAPI application and HTTP routes.
- `backend/app/annotation_service.py` loads and validates the Markdown taxonomy, parses uploaded annotations, and renders annotation boxes.
- `backend/app/analysis_views.py` creates the overlapping AI image regions, maps detections to frame coordinates, and merges crop duplicates.
- `frontend/src/App.tsx` owns the shared video-upload shell; `frontend/src/components/ComparisonPage.tsx` provides the unified comparison workspace and `AIDetectionPage.tsx` renders its AI panel. Shared API types, configuration, and formatting live in `frontend/src/types.ts`, `frontend/src/config.ts`, and `frontend/src/format.ts`.
- `data/` contains runtime data and usage logs; do not commit uploaded videos or generated session files.

Run the backend regression tests from the project root after creating the backend virtual environment:

```powershell
.\backend\.venv\Scripts\python.exe -m unittest discover -s backend\tests
```

Run the frontend type-check and production build with:

```powershell
npm --prefix frontend run build
```

VS Code tasks provide **Start backend**, **Run backend tests**, and **Build frontend** using the project-local backend environment rather than a developer-specific Python installation.

The refactoring keeps API routes, payloads, sampling, coordinate mapping, and AI request settings intact. AI detections are model-generated and can vary between requests; the refactoring does not promise identical detections or latency.

## AI Advertisement Detection

The **source video is uploaded once** in the shared **Upload your source file** section. The annotation and AI panels use the same video session and sampling interval.

1. Upload the video once in **Upload your source file**.
2. Select an AI comparison layout using the view buttons: **Unaudited | AI detected**, **Audited | AI detected**, or **All three**.
3. Choose a sampled frame number using the control beside the view buttons. Use the previous/next controls below the views to step through annotation samples.
4. Choose **Version 1** or **Version 2** in the AI panel, then select **Analyze**. Version 1 keeps the existing broad detection prompt. Version 2 detects only configured brands plus current-hole numbers; add one target brand per line between the markers in `backend/app/prompt/Prompt for Golf V2.txt`. The backend uses the `OPENAI_API_KEY` configured in `backend/.env`.
5. Review the AI-generated brand bounding boxes on the original frame. Below the Previous/Next controls, review box counts for the visible panels and the identified brands and taxonomy labels.
6. Click any displayed frame to open a zoomable preview; use the zoom controls to inspect details.

The backend sends the selected original frame to OpenAI using the configured vision model (defaults to `gpt-5.6`) and reasoning effort (defaults to `high`). Configure `OPENAI_VISION_MODEL` and `OPENAI_REASONING_EFFORT` in `backend/.env` if needed. The key stays on the backend and is never written to the usage log.

Each OpenAI analysis appends a JSON record to `data/openai_usage.jsonl`, including the configured model, input/output token counts, response time in milliseconds, and request status. The file does not contain the API key, prompt, or image. In Docker, it is stored at `/data/openai_usage.jsonl` in the persistent `nexo_data` volume. Token counts and elapsed time help monitor usage but do not show the account's remaining credit or exact billed cost; check the OpenAI usage dashboard for billing and limits.

Detection scans four overlapping frame regions. Version 1 retains the existing broad brand-detection behavior and explicit current-hole detection. Version 2 restricts brand detections to names configured in `backend/app/prompt/Prompt for Golf V2.txt`, including those names as screen text, while continuing to detect explicit current-hole numbers. Scores, par, yardage, and leaderboard numbers are excluded as hole numbers. Each version has an independent cache: Version 1 uses `data/sessions/{session_id}/frames/analyzed/`, while Version 2 uses `data/sessions/{session_id}/frames/analyzed_v2/`. Reanalyzing a sample reuses only the cache for the selected version; a sample cached in Version 1 is analyzed by OpenAI the first time Version 2 is selected. The OpenAI client retries transient connection errors, rate limits, and server errors up to three times. Version 1 continues to use the Markdown taxonomy at `backend/app/taxonomy/Golf_Location_Taxonomy.md`; brand identification is independent of taxonomy matching, and unmatched locations remain null. The backend maps region-relative detections to original-frame coordinates normalized independently to 0–1000 on the image axes.

## Run with Docker Compose

From the project root:

```powershell
docker compose up --build
```

Open http://localhost:5173. Uploaded files are stored in the `nexo_data` Docker volume.

## Upload workflow

For local startup, the application automatically loads the Nexo Championship
defaults:

- Video: `~/Downloads/videoplayback (2).mp4`
- Audited CSV: `~/Downloads/Nexo Championship D1 Audited.csv`
- Unaudited XLSX: `~/Downloads/unaudited Nexo Output.xlsx`

These paths can be overridden with `DEFAULT_VIDEO_PATH`,
`DEFAULT_AUDITED_PATH`, and `DEFAULT_UNAUDITED_PATH` in `backend/.env`.
Startup does not copy the video; it reads the configured source file directly.
The manual upload and replace-video workflows remain available.

1. Upload the source video (`.mp4`, `.mov`, `.mkv`, `.avi`, `.m4v`) once in the shared **Upload your source file** section.
2. The uploaded video is available to all panels for the lifetime of the session.
3. Attach the audited CSV and unaudited CSV/Excel files in the annotation setup section. AI detection can be used without annotation exports.

The sampling interval defaults to 2 seconds and is shared by both workflows. Coordinate reference defaults to 720x576. `Image Name` base defaults to 1 to match the existing script.

## API

- `GET /api/health` — backend health
- `POST /api/video-sessions` — upload one shared video and create a video session
- `POST /api/sessions/{session_id}/annotations` — attach audited and unaudited files to the existing video session
- `GET /api/sessions/{session_id}/review/{sample_number}` — original sampled frame and both annotation overlays, decoded from the video once for synchronized review
- `GET /api/sessions/{session_id}/frame/{sample_number}` — original sampled frame (base64 JPEG), retained for compatibility
- `POST /api/sessions/{session_id}/analyze/{sample_number}?version=1|2` — OpenAI vision analysis on the shared video; `version` defaults to 1. Uses the backend `OPENAI_API_KEY` and saves frame images plus JSON metadata under the version-specific `frames/analyzed/` or `frames/analyzed_v2/` folder. Repeated requests reuse only the selected version's cached sample, so a frame analyzed in Version 1 is independently analyzed the first time it is requested in Version 2. Version 2 requires target brand names between the markers in `backend/app/prompt/Prompt for Golf V2.txt`.
- `POST /api/sessions` — legacy combined upload endpoint retained for compatibility
- `GET /api/sessions/{session_id}` — dataset/video summary
- `GET /api/sessions/{session_id}/compare/{sample_number}` — legacy comparison response with two JPEGs (base64) and annotation counts
- `DELETE /api/sessions/{session_id}` — delete a session and its uploaded files

## Notes / limitations

- The in-memory session registry is intended for a single local/demo backend process. Restarting the backend clears active sessions; re-upload the files after restart. For multi-user production use, persist session metadata and use a managed object store/database.
- Large video uploads are streamed to disk. Configure reverse-proxy upload limits/timeouts if deploying behind a proxy.
- OpenCV's FPS/frame-count metadata is used for sampling. Variable-frame-rate videos may need timestamp-based validation against the original extraction workflow.
- This application visualizes supplied labels and bounding boxes only. It does not infer missing labels or score annotation quality automatically.
