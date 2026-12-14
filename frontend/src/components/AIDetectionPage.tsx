import { useState } from "react";
import {
  Film,
  ScanSearch,
  Sparkles,
} from "lucide-react";
import { API_URL } from "../config";
import { formatNumber, formatTimestamp } from "../format";
import type { AIFrame, AIResult, Metadata } from "../types";

type AIDetectionPageProps = {
  session: Metadata;
};

export function AIDetectionPage({ session }: AIDetectionPageProps) {
  const [frameNumber, setFrameNumber] = useState("1");
  const [frame, setFrame] = useState<AIFrame | null>(null);
  const [result, setResult] = useState<AIResult | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const identifiedBrands =
    result?.brand_list.filter((detection) => detection.brand?.trim()) ?? [];

  async function loadFrame(sampleNumber = Number(frameNumber)) {
    if (
      !Number.isInteger(sampleNumber) ||
      sampleNumber < 1 ||
      sampleNumber > session.total_sampled_frames
    ) {
      setError(
        `Enter a frame number from 1 to ${session.total_sampled_frames}.`,
      );
      return;
    }

    setBusy(true);
    setError("");
    setResult(null);
    try {
      const response = await fetch(
        `${API_URL}/api/sessions/${session.session_id}/frame/${sampleNumber}`,
      );
      const data = await response.json();
      if (!response.ok) throw new Error(data.detail || "Could not load frame");

      setFrame(data);
      setFrameNumber(String(sampleNumber));
    } catch (requestError) {
      setError(
        requestError instanceof Error
          ? requestError.message
          : "Could not load frame",
      );
    } finally {
      setBusy(false);
    }
  }

  async function analyze() {
    if (!frame) return;

    setBusy(true);
    setError("");
    setResult(null);
    try {
      const response = await fetch(
        `${API_URL}/api/sessions/${session.session_id}/analyze/${frame.sample_number}`,
        { method: "POST" },
      );
      const data = await response.json();
      if (!response.ok) throw new Error(data.detail || "AI analysis failed");

      setResult(data);
    } catch (requestError) {
      setError(
        requestError instanceof Error
          ? requestError.message
          : "AI analysis failed",
      );
    } finally {
      setBusy(false);
    }
  }

  return (
    <section className="ai-workspace">
      <aside className="workspace-info-panel ai-info-panel">
        <div className="viewer-toolbar ai-toolbar">
          <div>
            <span className="step">02 / BRAND DETECTION</span>
            <h2>Inspect visible golf brands</h2>
            <p className="subtle-note">
              Scans overlapping frame regions for brands on any visible
              subject, including background sponsor signage and backdrops.
              Informational broadcast overlays are excluded.
            </p>
          </div>
          <form
            className="frame-form"
            onSubmit={(event) => {
              event.preventDefault();
              void loadFrame();
            }}
          >
            <label htmlFor="ai-frame-number">FRAME NUMBER</label>
            <input
              id="ai-frame-number"
              type="number"
              min="1"
              max={session.total_sampled_frames}
              value={frameNumber}
              onChange={(event) => setFrameNumber(event.target.value)}
            />
            <span className="range">
              / {formatNumber(session.total_sampled_frames)}
            </span>
            <button className="primary" disabled={busy}>
              Load frame
            </button>
          </form>
        </div>

        {frame && (
          <div className="frame-meta ai-frame-meta">
            <div>
              <b>Sample {formatNumber(frame.sample_number)}</b>
              <span>Video time {formatTimestamp(frame.timestamp_seconds)}</span>
              <span>Source frame {formatNumber(frame.source_frame_index)}</span>
            </div>
          </div>
        )}

        <div className="ai-run-row">
          <div>
            <strong>Brand-only analysis</strong>
            <p>
              Identified brand labels include eligible location and
              sub-location when available. Unidentified logos keep their
              bounding boxes without a label.
            </p>
          </div>
          <button
            type="button"
            className="primary"
            disabled={busy || !frame}
            onClick={() => void analyze()}
          >
            <Sparkles size={15} />
            {busy ? "Analyzing…" : "Analyze frame"}
          </button>
        </div>

        {result && (
          <>
            <div className="ai-context-grid">
              <div className="ai-context-card">
                <span>VISION MODEL</span>
                <strong>{result.model}</strong>
              </div>
            </div>
            <div className="ai-detections">
              <div className="ai-detections-heading">
                <h3>Identified brands</h3>
                <span>
                  {identifiedBrands.length} identified ·{" "}
                  {result.brand_list.length} logo boxes
                </span>
              </div>
              {result.brand_list.length === 0 ? (
                <div className="empty-view ai-empty">
                  <ScanSearch size={30} />
                  <p>No eligible brand logos were detected in this frame.</p>
                </div>
              ) : identifiedBrands.length === 0 ? (
                <div className="empty-view ai-empty">
                  <ScanSearch size={30} />
                  <p>
                    Visible logos were detected, but their brand names could
                    not be identified. Their boxes remain visible on the frame.
                  </p>
                </div>
              ) : (
                identifiedBrands.map((detection, index) => (
                  <article
                    className="ai-detection-row"
                    key={`${detection.brand}-${index}`}
                  >
                    <div className="ai-detection-number">
                      {String(index + 1).padStart(2, "0")}
                    </div>
                    <div className="ai-detection-copy">
                      <strong>{detection.brand}</strong>
                      {detection.location_category && (
                        <span>{detection.location_category}</span>
                      )}
                      {detection.location_sub_category && (
                        <span>{detection.location_sub_category}</span>
                      )}
                      <small>
                        Bounding Box: [{detection.bbox_1000.join(", ")}]
                      </small>
                    </div>
                  </article>
                ))
              )}
            </div>
            <p className="mapping-note">
              Bounding boxes use normalized image-relative coordinates from
              0–1000 on each axis. Boxes without a brand label indicate visible
              logos that could not be identified.
            </p>
          </>
        )}

        {!frame && (
          <div className="empty-view ai-info-empty">
            <Film size={30} />
            <p>Choose a frame number to load the original video image.</p>
          </div>
        )}
        {error && <div className="error-banner">{error}</div>}
      </aside>

      <div className="workspace-visual-panel ai-visual-panel">
        {frame ? (
          <div className="ai-image-panel">
            <div className="panel-heading">
              <div>
                <span className="status-dot blue" />
                <h3>Original video frame</h3>
              </div>
              <span className="state-label">
                SAMPLE {formatNumber(frame.sample_number)}
              </span>
            </div>
            <div className="ai-image-stage">
              <div
                className="ai-image-canvas"
                style={{ aspectRatio: `${frame.width} / ${frame.height}` }}
              >
                <img
                  src={`data:image/jpeg;base64,${frame.image}`}
                  alt={`Golf broadcast frame ${frame.sample_number}`}
                />
                {result && (
                  <svg
                    className="ai-box-overlay"
                    viewBox="0 0 1000 1000"
                    preserveAspectRatio="none"
                    aria-label="AI detected brand bounding boxes"
                  >
                  {result.brand_list.map((detection, index) => {
                    const coordinates = detection.bbox_1000.map((value) =>
                      Number.isFinite(value)
                        ? Math.max(0, Math.min(1000, value))
                        : 0,
                    );
                    const x1 = coordinates[0] ?? 0;
                    const y1 = coordinates[1] ?? 0;
                    const x2 = Math.max(x1, coordinates[2] ?? x1);
                    const y2 = Math.max(y1, coordinates[3] ?? y1);
                    const label = detection.brand?.trim() || null;
                    const labelLines = label
                      ? [
                          label,
                          ...(detection.location_category
                            ? [detection.location_category]
                            : []),
                          ...(detection.location_sub_category
                            ? [detection.location_sub_category]
                            : []),
                        ]
                      : [];
                    const longestLabelLine = Math.max(
                      0,
                      ...labelLines.map((line) => line.length),
                    );
                    const labelWidth = label
                      ? Math.min(
                          480,
                          Math.max(110, longestLabelLine * 5.2 + 14),
                        )
                      : 0;
                    const labelHeight = label ? labelLines.length * 11 + 8 : 0;
                    const labelX = Math.max(
                      0,
                      Math.min(x1, 1000 - labelWidth),
                    );
                    const labelY =
                      y1 >= labelHeight + 5
                        ? y1 - labelHeight - 4
                        : Math.min(1000 - labelHeight, y2 + 4);

                    return (
                      <g
                        key={`${index}-${detection.brand || `${x1}-${y1}-${x2}-${y2}`}`}
                      >
                        <rect
                          x={x1}
                          y={y1}
                          width={x2 - x1}
                          height={y2 - y1}
                          fill="rgba(56, 189, 248, 0.06)"
                          stroke="#38BDF8"
                          strokeWidth="1.3"
                          vectorEffect="non-scaling-stroke"
                        />
                        {label && (
                          <g>
                            <rect
                              x={labelX}
                              y={labelY}
                              width={labelWidth}
                              height={labelHeight}
                              rx="3"
                              fill="#102338"
                              fillOpacity="0.94"
                            />
                            <text
                              x={labelX + 7}
                              y={labelY + 11}
                              fill="#FFFFFF"
                              fontFamily="Arial, Helvetica, sans-serif"
                              fontSize="8.5"
                              fontWeight="500"
                            >
                              {labelLines.map((line, lineIndex) => (
                                <tspan
                                  key={`${index}-${lineIndex}`}
                                  x={labelX + 7}
                                  dy={lineIndex === 0 ? 0 : 11}
                                >
                                  {line}
                                </tspan>
                              ))}
                            </text>
                          </g>
                        )}
                      </g>
                    );
                  })}
                </svg>
              )}
              </div>
            </div>
            <div className="panel-footer">
              <strong>
                {frame.width} × {frame.height}
              </strong>
              <span>
                {result
                  ? "AI-generated boxes are overlaid on the original frame"
                  : "Load a frame and run AI analysis"}
              </span>
            </div>
          </div>
        ) : (
          <div className="empty-view">
            <Film size={36} />
            <p>Load a frame to display the original video image here.</p>
          </div>
        )}
      </div>
    </section>
  );
}
