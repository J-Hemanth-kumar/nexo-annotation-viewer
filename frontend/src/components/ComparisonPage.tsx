import { useEffect, useMemo, useState } from "react";
import {
  ArrowLeft,
  ArrowRight,
  CheckCircle2,
  FileSpreadsheet,
  Film,
  Gauge,
  Layers3,
  UploadCloud,
} from "lucide-react";
import { API_URL } from "../config";
import { formatNumber, formatTimestamp } from "../format";
import type { Comparison, Metadata } from "../types";

type ComparisonPageProps = {
  metadata: Metadata;
  onReady: (metadata: Metadata) => void;
};

export function ComparisonPage({
  metadata,
  onReady,
}: ComparisonPageProps) {
  const [audited, setAudited] = useState<File | null>(null);
  const [unaudited, setUnaudited] = useState<File | null>(null);
  const [coordinateWidth, setCoordinateWidth] = useState("720");
  const [coordinateHeight, setCoordinateHeight] = useState("576");
  const [includeFiltered, setIncludeFiltered] = useState(false);
  const [comparison, setComparison] = useState<Comparison | null>(null);
  const [frameInput, setFrameInput] = useState("1");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");

  const canAttach = Boolean(audited && unaudited && !busy);
  const comparisonIndex = comparison
    ? metadata.comparison_frames.indexOf(comparison.sample_number)
    : -1;
  const progress = useMemo(
    () =>
      comparisonIndex >= 0
        ? `${Math.round(
            ((comparisonIndex + 1) / metadata.comparison_frames.length) * 100,
          )}%`
        : null,
    [comparisonIndex, metadata.comparison_frames.length],
  );

  useEffect(() => {
    if (
      !comparison &&
      metadata.comparison_frames.length > 0
    ) {
      void loadFrame(
        metadata.comparison_frames[0],
        metadata.comparison_frames,
      );
    }
  }, []);

  async function attach(event: React.FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!canAttach || !audited || !unaudited) return;

    setBusy(true);
    setError("");

    const body = new FormData();
    body.append("audited", audited);
    body.append("unaudited", unaudited);
    body.append("coordinate_width", coordinateWidth);
    body.append("coordinate_height", coordinateHeight);
    body.append("image_name_base", "1");
    body.append("include_filtered", String(includeFiltered));

    try {
      const response = await fetch(
        `${API_URL}/api/sessions/${metadata.session_id}/annotations`,
        { method: "POST", body },
      );
      const data = await response.json();
      if (!response.ok) {
        throw new Error(data.detail || "Could not attach annotation files");
      }

      onReady(data);
      if (data.comparison_frames.length) {
        await loadFrame(data.comparison_frames[0], data.comparison_frames);
      } else {
        setComparison(null);
        setFrameInput("");
        setError(
          "No valid Image Name frame numbers from either annotation file match this video.",
        );
      }
    } catch (requestError) {
      setError(
        requestError instanceof Error
          ? requestError.message
          : "Could not attach annotation files",
      );
    } finally {
      setBusy(false);
    }
  }

  async function loadFrame(
    sampleNumber: number,
    availableFrames = metadata.comparison_frames,
  ) {
    if (
      !Number.isInteger(sampleNumber) ||
      !availableFrames.includes(sampleNumber)
    ) {
      setError("Enter a frame number listed in either annotation file.");
      return;
    }

    setBusy(true);
    setError("");
    try {
      const response = await fetch(
        `${API_URL}/api/sessions/${metadata.session_id}/compare/${sampleNumber}`,
      );
      const data = await response.json();
      if (!response.ok) {
        throw new Error(data.detail || "Could not load comparison frame");
      }

      setComparison(data);
      setFrameInput(String(sampleNumber));
    } catch (requestError) {
      setError(
        requestError instanceof Error
          ? requestError.message
          : "Could not load comparison frame",
      );
    } finally {
      setBusy(false);
    }
  }

  function fileField(
    label: string,
    accept: string,
    file: File | null,
    setFile: (value: File | null) => void,
    description: string,
  ) {
    return (
      <label className="file-field">
        <span className="field-title">{label}</span>
        <span className={`dropzone ${file ? "selected" : ""}`}>
          <UploadCloud size={22} />
          <strong>{file ? file.name : "Choose a file"}</strong>
          <small>{description}</small>
          <input
            type="file"
            accept={accept}
            onChange={(event) => setFile(event.target.files?.[0] || null)}
          />
        </span>
      </label>
    );
  }

  if (!metadata.annotations_ready) {
    return (
      <section className="setup-card">
        <div className="section-heading">
          <div>
            <span className="step">02 / ANNOTATION FILES</span>
            <h2>Set up Annotation Comparison</h2>
            <p>
              The shared video is already uploaded. Add the audited and
              unaudited exports to compare sample numbers listed in either
              file; if one file lacks annotations for a sample, its panel will
              be blank. These files are not needed for AI Advertisement
              Detection.
            </p>
          </div>
          <FileSpreadsheet size={25} />
        </div>

        <form onSubmit={attach}>
          <div className="upload-grid">
            {fileField(
              "AUDITED · AFTER HUMAN REVIEW",
              ".csv",
              audited,
              setAudited,
              "CSV annotation export",
            )}
            {fileField(
              "UNAUDITED · BEFORE HUMAN REVIEW",
              ".csv,.xlsx,.xls",
              unaudited,
              setUnaudited,
              "CSV or Excel annotation export",
            )}
          </div>
          <div className="settings-row">
            <div className="setting">
              <label>Coordinate canvas width</label>
              <input
                value={coordinateWidth}
                onChange={(event) => setCoordinateWidth(event.target.value)}
                type="number"
                min="1"
              />
            </div>
            <div className="setting">
              <label>Coordinate canvas height</label>
              <input
                value={coordinateHeight}
                onChange={(event) => setCoordinateHeight(event.target.value)}
                type="number"
                min="1"
              />
            </div>
            <label className="check-setting">
              <input
                type="checkbox"
                checked={includeFiltered}
                onChange={(event) => setIncludeFiltered(event.target.checked)}
              />
              Include rows marked Filtered=Yes
            </label>
          </div>
          <div className="form-footer">
            <span>Image Name is treated as a 1-based sampled-image number.</span>
            <button className="primary" disabled={!canAttach}>
              {busy ? "Processing annotations…" : "Attach annotation files"}
              <ArrowRight size={17} />
            </button>
          </div>
        </form>
        {error && <div className="error-banner">{error}</div>}
      </section>
    );
  }

  return (
    <section className="comparison-workspace">
      <aside className="workspace-info-panel comparison-info-panel">
        <div className="viewer-toolbar comparison-toolbar">
          <div>
            <span className="step">03 / ANNOTATION COMPARISON</span>
            <h2>Inspect a sampled frame</h2>
            <p className="subtle-note">
              Review the original annotations before and after human
              correction.
            </p>
          </div>
          <form
            className="frame-form"
            onSubmit={(event) => {
              event.preventDefault();
              void loadFrame(Number(frameInput));
            }}
          >
            <label htmlFor="frame-number">FRAME NUMBER</label>
            <input
              id="frame-number"
              type="number"
              min="1"
              max={metadata.total_sampled_frames}
              value={frameInput}
              onChange={(event) => setFrameInput(event.target.value)}
            />
            <span className="range">
              {formatNumber(metadata.comparison_frames.length)} listed
            </span>
            <button
              className="primary"
              disabled={busy || metadata.comparison_frames.length === 0}
            >
              Compare
            </button>
          </form>
        </div>

        <div className="comparison-stats-grid">
          <div className="stat-card highlight">
            <span>
              <Film size={17} /> COMPARISON FRAMES
            </span>
            <strong>{formatNumber(metadata.comparison_frames.length)}</strong>
            <small>Listed in either annotation file</small>
          </div>
          <div className="stat-card">
            <span>
              <Layers3 size={17} /> UNAUDITED
            </span>
            <strong>{formatNumber(metadata.unaudited.annotated_frames)}</strong>
            <small>
              {formatNumber(metadata.unaudited.boxes_used)} bounding boxes
            </small>
          </div>
          <div className="stat-card">
            <span>
              <CheckCircle2 size={17} /> AUDITED
            </span>
            <strong>{formatNumber(metadata.audited.annotated_frames)}</strong>
            <small>
              {formatNumber(metadata.audited.boxes_used)} bounding boxes
            </small>
          </div>
          <div className="stat-card">
            <span>
              <Gauge size={17} /> VIDEO
            </span>
            <strong>
              {metadata.fps.toFixed(2)} <small>FPS</small>
            </strong>
            <small>
              {metadata.video_width} × {metadata.video_height}
            </small>
          </div>
        </div>

        {comparison && (
          <div className="frame-meta comparison-frame-meta">
            <div>
              <b>Sample {formatNumber(comparison.sample_number)}</b>
              <span>
                Video time {formatTimestamp(comparison.timestamp_seconds)}
              </span>
              <span>
                Source frame index {formatNumber(comparison.source_frame_index)}
              </span>
            </div>
            <span className="progress-label">
              {comparisonIndex + 1} OF{" "}
              {formatNumber(metadata.comparison_frames.length)} COMPARISON
              FRAMES
            </span>
          </div>
        )}

        <div className="navigation comparison-navigation">
          <button
            className="secondary"
            disabled={busy || comparisonIndex <= 0}
            onClick={() => {
              if (comparisonIndex > 0) {
                void loadFrame(metadata.comparison_frames[comparisonIndex - 1]);
              }
            }}
          >
            <ArrowLeft size={16} /> Previous
          </button>
          <div className="nav-track">
            <div style={{ width: progress || "0%" }} />
          </div>
          <button
            className="secondary"
            disabled={
              busy ||
              comparisonIndex < 0 ||
              comparisonIndex >= metadata.comparison_frames.length - 1
            }
            onClick={() => {
              if (
                comparisonIndex >= 0 &&
                comparisonIndex < metadata.comparison_frames.length - 1
              ) {
                void loadFrame(metadata.comparison_frames[comparisonIndex + 1]);
              }
            }}
          >
            Next <ArrowRight size={16} />
          </button>
        </div>

        <p className="mapping-note">
          Both panels use the shared uploaded video. Mapping:{" "}
          <code>
            source frame = round((sample number − 1) × interval × FPS)
          </code>
          .
        </p>
        {error && <div className="error-banner">{error}</div>}
      </aside>

      <div className="workspace-visual-panel comparison-visual-panel">
        {comparison ? (
          <div className="comparison-stack">
            <article className="image-panel unaudited">
              <div className="panel-heading">
                <div>
                  <span className="status-dot orange" />
                  <h3>Unaudited</h3>
                </div>
                <span className="state-label">BEFORE HUMAN CORRECTION</span>
              </div>
              <div className="image-wrap">
                <img
                  src={`data:image/jpeg;base64,${comparison.unaudited.image}`}
                  alt="Unaudited annotation overlay"
                />
              </div>
              <div className="panel-footer">
                <strong>
                  {formatNumber(comparison.unaudited.box_count)}{" "}
                  <small>BOXES</small>
                </strong>
                <span>
                  {comparison.unaudited.box_count
                    ? "Original annotation labels"
                    : "No annotations for this sample"}
                </span>
              </div>
            </article>
            <article className="image-panel audited">
              <div className="panel-heading">
                <div>
                  <span className="status-dot green" />
                  <h3>Audited</h3>
                </div>
                <span className="state-label">AFTER HUMAN CORRECTION</span>
              </div>
              <div className="image-wrap">
                <img
                  src={`data:image/jpeg;base64,${comparison.audited.image}`}
                  alt="Audited annotation overlay"
                />
              </div>
              <div className="panel-footer">
                <strong>
                  {formatNumber(comparison.audited.box_count)}{" "}
                  <small>BOXES</small>
                </strong>
                <span>
                  {comparison.audited.box_count
                    ? "Human-reviewed annotation labels"
                    : "No annotations for this sample"}
                </span>
              </div>
            </article>
          </div>
        ) : (
          <div className="empty-view">
            <Film size={36} />
            <p>
              {metadata.comparison_frames.length
                ? "Choose a frame number to compare its annotations."
                : "No valid Image Name frame numbers from either annotation file match this video."}
            </p>
          </div>
        )}
      </div>
    </section>
  );
}
