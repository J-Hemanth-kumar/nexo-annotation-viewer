# Nexo Annotation Comparison Viewer

A local web application for comparing the same sampled video frame with two annotation sources:

- **Unaudited**: annotations before human correction (CSV or XLSX/XLS)
- **Audited**: annotations after human correction (CSV)

The viewer reuses the existing annotation pipeline's mapping, coordinate conversion and label drawing conventions. The separate AI Advertisement Detection page analyzes a selected original video frame with OpenAI vision and does not use either annotation file.

## Existing project assumptions retained

- `Image Name` is a 1-based sampled-image number by default.
- Sample 1 maps to 0 seconds, sample 2 to 2 seconds, sample 3 to 4 seconds when interval is 2 seconds.
- Source frame index is `round((sample_number - 1) * interval_seconds * video_fps)`.
- Required columns: `Pictograph Name`, `Image Name`, `Hit Width`, `Hit Height`, `Hit Centre X`, `Hit Centre Y`.
- `Hit Width`/`Hit Height` and centre coordinates are interpreted against a 720x576 reference canvas by default, scaled to the uploaded video's resolution.
- `Filtered=Yes` rows and `On-screen=0` rows are excluded by default. The upload screen offers an option to include filtered rows; off-screen rows remain excluded, matching the previous script.
- Multiple annotation rows with the same Image Name are all drawn on the selected sample.
- Annotation Comparison navigates the sorted union of valid sample numbers listed in the audited or unaudited file. If a number appears in only one file, the other panel shows no annotations for that sample. AI Advertisement Detection continues to use every sampled video frame.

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
- `frontend/src/App.tsx` owns the shared video-upload shell; `frontend/src/components/` contains the comparison and AI-detection screens. Shared API types, configuration, and formatting live in `frontend/src/types.ts`, `frontend/src/config.ts`, and `frontend/src/format.ts`.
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

The **source video is uploaded once** in the shared **Upload your source file** section. Both tabs use the same video session and sampling interval.

1. Upload the video once in **Upload your source file**.
2. Open **AI Advertisement Detection**. The page automatically uses the already-uploaded video; no second upload is required.
3. Select a sampled frame number.
4. Select **Analyze frame**. The backend uses the `OPENAI_API_KEY` configured in `backend/.env`.
5. Review the AI-generated brand bounding boxes on the original frame and the identified brands.

The backend sends the selected original frame to OpenAI using the configured vision model (defaults to `gpt-5.6`) and reasoning effort (defaults to `high`). Configure `OPENAI_VISION_MODEL` and `OPENAI_REASONING_EFFORT` in `backend/.env` if needed. The key stays on the backend and is never written to the usage log.

Each OpenAI analysis appends a JSON record to `data/openai_usage.jsonl`, including the configured model, input/output token counts, response time in milliseconds, and request status. The file does not contain the API key, prompt, or image. In Docker, it is stored at `/data/openai_usage.jsonl` in the persistent `nexo_data` volume. Token counts and elapsed time help monitor usage but do not show the account's remaining credit or exact billed cost; check the OpenAI usage dashboard for billing and limits.

Detection scans four overlapping frame regions to improve foreground and background coverage for brands on any visible subject: apparel, equipment, trophies, awards, plaques, medals, held props, caddies, physical sponsor boards, interview backdrops, banners, buildings, and venue surfaces. This uses one API request per analysis, with somewhat higher image-token usage than sending a single frame. Each distinct logo occurrence receives its own box, including repeated logos on sponsor walls; duplicates caused by the overlapping crops are merged, while separate physical placements are preserved. Non-scene broadcast UI and informational content are excluded, but physical sponsor signage remains in scope even when behind a player. Compact Markdown taxonomy values are restricted to Equipment, Physical Locations, and Player Apparel. The source is `backend/app/taxonomy/Golf_Location_Taxonomy.md`; it contains 154 normalized locations grouped by repeated prefixes, such as `Bag` with `Ball Pocket, Base, Belly...` and `Caddie` with `Bib, Hat, Left Sleeve...`. It also contains only meaningful raw-label variants; exact duplicates, course codes, and hole numbers are omitted. This avoids repeated words and course/hole context in the model prompt while making Markdown the sole runtime taxonomy authority. Brand identification is independent of taxonomy matching: identified brands are retained even if no eligible location fits, in which case the unmatched location field is null. Image labels show the brand and available taxonomy location/sub-location. Visible but unidentified logos retain a bounding box without a label. The backend maps region-relative detections back to original-frame coordinates, returned as `[x_min, y_min, x_max, y_max]` normalized independently to 0–1000 on the image axes.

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
2. The uploaded video is available to both tabs for the lifetime of the session.
3. For **Annotation Comparison**, attach the audited CSV and unaudited CSV/Excel files in that tab.
4. For **AI Advertisement Detection**, select a sampled frame and run the OpenAI vision prompt; no annotation exports are required.

The sampling interval defaults to 2 seconds and is shared by both workflows. Coordinate reference defaults to 720x576. `Image Name` base defaults to 1 to match the existing script.

## API

- `GET /api/health` — backend health
- `POST /api/video-sessions` — upload one shared video and create a video session
- `POST /api/sessions/{session_id}/annotations` — attach audited and unaudited files to the existing video session
- `GET /api/sessions/{session_id}/frame/{sample_number}` — original sampled frame (base64 JPEG), used by AI detection
- `POST /api/sessions/{session_id}/analyze/{sample_number}` — OpenAI vision analysis on the shared video; uses the backend `OPENAI_API_KEY` environment variable
- `POST /api/sessions` — legacy combined upload endpoint retained for compatibility
- `GET /api/sessions/{session_id}` — dataset/video summary
- `GET /api/sessions/{session_id}/compare/{sample_number}` — two JPEGs (base64) and annotation counts for the same sample
- `DELETE /api/sessions/{session_id}` — delete a session and its uploaded files

## Notes / limitations

- The in-memory session registry is intended for a single local/demo backend process. Restarting the backend clears active sessions; re-upload the files after restart. For multi-user production use, persist session metadata and use a managed object store/database.
- Large video uploads are streamed to disk. Configure reverse-proxy upload limits/timeouts if deploying behind a proxy.
- OpenCV's FPS/frame-count metadata is used for sampling. Variable-frame-rate videos may need timestamp-based validation against the original extraction workflow.
- This application visualizes supplied labels and bounding boxes only. It does not infer missing labels or score annotation quality automatically.
