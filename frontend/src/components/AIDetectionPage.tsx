import { useEffect, useRef, useState } from "react";
import { Film, Sparkles } from "lucide-react";
import { API_URL } from "../config";
import type {
  AIResult,
  Metadata,
  OpenAIReasoningEffort,
  OpenAIVisionModel,
  ReviewFrame,
} from "../types";
import {
  MODEL_OPTIONS,
  REASONING_EFFORT_OPTIONS,
  VERSION_OPTIONS,
  isReasoningEffort,
  isVisionModel,
  parseVersion,
} from "../aiOptions";
import { FramePreview } from "./FramePreview";

type AIDetectionPageProps = {
  session: Metadata;
  frame: ReviewFrame | null;
  loading: boolean;
  analysisVersion: 1 | 2 | 3;
  onAnalysisVersionChange: (version: 1 | 2 | 3) => void;
  visionModel: OpenAIVisionModel;
  onVisionModelChange: (model: OpenAIVisionModel) => void;
  reasoningEffort: OpenAIReasoningEffort;
  onReasoningEffortChange: (effort: OpenAIReasoningEffort) => void;
  onResultChange: (result: AIResult | null) => void;
  /** Frame opened from the bulk list: load its saved result once. */
  savedAnalysisRequest?: { sample: number; id: number } | null;
};

export function AIDetectionPage({
  session,
  frame,
  loading,
  analysisVersion,
  onAnalysisVersionChange,
  visionModel,
  onVisionModelChange,
  reasoningEffort,
  onReasoningEffortChange,
  onResultChange,
  savedAnalysisRequest = null,
}: AIDetectionPageProps) {
  const [result, setResult] = useState<AIResult | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");

  // Loading a frame reads the matching saved result from disk (GET, no
  // OpenAI request); changing version/model/reasoning re-reads it for those
  // settings. Only the "Analyze" button calls OpenAI.
  const requestSeq = useRef(0);
  useEffect(() => {
    requestSeq.current += 1;
    setBusy(false);
    setError("");
    setResult(null);
    onResultChange(null);
    if (
      savedAnalysisRequest &&
      frame?.sample_number === savedAnalysisRequest.sample
    ) {
      void analyze(true);
    }
  }, [
    frame?.sample_number,
    savedAnalysisRequest,
    analysisVersion,
    visionModel,
    reasoningEffort,
    onResultChange,
  ]);

  const currentResult =
    result !== null &&
    result.sample_number === frame?.sample_number &&
    result.analysis_version === analysisVersion &&
    result.model === visionModel &&
    result.reasoning_effort === reasoningEffort
      ? result
      : null;
  const overlayDetections = currentResult
    ? [
        ...currentResult.brand_list.map((detection, index) => ({
          key: `brand-${index}-${detection.brand ?? "unknown"}`,
          bbox_1000: detection.bbox_1000,
          labelLines: detection.brand?.trim()
            ? [
                detection.brand.trim(),
                ...(detection.location_category
                  ? [detection.location_category]
                  : []),
                ...(detection.location_sub_category
                  ? [detection.location_sub_category]
                  : []),
              ]
            : [],
        })),
        ...currentResult.hole_number_list.map((detection, index) => ({
          key: `hole-${index}-${detection.hole_number}`,
          bbox_1000: detection.bbox_1000,
          labelLines: [`Hole number ${detection.hole_number}`],
        })),
      ]
    : [];

  async function analyze(savedOnly = false) {
    if (!frame) return;

    const seq = ++requestSeq.current;
    setBusy(true);
    setError("");
    setResult(null);
    onResultChange(null);
    try {
      const query = `version=${analysisVersion}&model=${encodeURIComponent(visionModel)}&reasoning_effort=${reasoningEffort}`;
      const response = await fetch(
        savedOnly
          ? `${API_URL}/api/sessions/${session.session_id}/analysis/${frame.sample_number}?${query}`
          : `${API_URL}/api/sessions/${session.session_id}/analyze/${frame.sample_number}?${query}`,
        { method: savedOnly ? "GET" : "POST" },
      );
      if (seq !== requestSeq.current) return;
      if (savedOnly && response.status === 404) return;
      const data = await response.json();
      if (seq !== requestSeq.current) return;
      if (!response.ok) throw new Error(data.detail || "AI analysis failed");
      setResult(data);
      onResultChange(data);
    } catch (requestError) {
      if (seq !== requestSeq.current) return;
      setError(
        requestError instanceof Error
          ? requestError.message
          : "AI analysis failed",
      );
    } finally {
      if (seq === requestSeq.current) setBusy(false);
    }
  }

  return (
    <article className="image-panel ai-detection-panel">
      <div className="panel-heading">
        <div>
          <span className="status-dot blue" />
          <h3>AI detected</h3>
        </div>
        <div className="ai-panel-actions">
          <label className="ai-version-control">
            <span>VERSION</span>
            <select
              aria-label="AI analysis version"
              value={analysisVersion}
              disabled={busy}
              onChange={(event) =>
                onAnalysisVersionChange(parseVersion(event.target.value))
              }
            >
              {VERSION_OPTIONS.map((option) => (
                <option key={option.value} value={option.value}>
                  {option.label}
                </option>
              ))}
            </select>
          </label>
          <label className="ai-version-control">
            <span>MODEL</span>
            <select
              aria-label="OpenAI vision model"
              value={visionModel}
              disabled={busy}
              onChange={(event) => {
                if (isVisionModel(event.target.value)) {
                  onVisionModelChange(event.target.value);
                }
              }}
            >
              {MODEL_OPTIONS.map((option) => (
                <option key={option.value} value={option.value}>
                  {option.label}
                </option>
              ))}
            </select>
          </label>
          <label className="ai-version-control">
            <span>REASONING</span>
            <select
              aria-label="OpenAI reasoning effort"
              value={reasoningEffort}
              disabled={busy}
              onChange={(event) => {
                if (isReasoningEffort(event.target.value)) {
                  onReasoningEffortChange(event.target.value);
                }
              }}
            >
              {REASONING_EFFORT_OPTIONS.map((option) => (
                <option key={option.value} value={option.value}>
                  {option.label}
                </option>
              ))}
            </select>
          </label>
          <button
            type="button"
            className="ai-analyze-button"
            disabled={busy || loading || !frame}
            onClick={() => void analyze()}
          >
            <Sparkles size={14} />
            {busy ? "Working…" : "Analyze"}
          </button>
        </div>
      </div>
      <div
        className="ai-image-stage"
        style={frame ? { aspectRatio: `${frame.width} / ${frame.height}` } : undefined}
      >
        {frame ? (
          <FramePreview
            title={`AI detected · Sample ${frame.sample_number}`}
            width={frame.width}
            height={frame.height}
          >
            <div
              className="ai-image-canvas"
              style={{ aspectRatio: `${frame.width} / ${frame.height}` }}
            >
              <img
                src={`data:image/jpeg;base64,${currentResult?.annotated_image ?? frame.image}`}
                alt={`Golf broadcast frame ${frame.sample_number}`}
              />
              {currentResult && !currentResult.annotated_image && (
                <svg
                  className="ai-box-overlay"
                  viewBox="0 0 1000 1000"
                  preserveAspectRatio="none"
                  aria-label="AI detected brand bounding boxes"
                >
                  {overlayDetections.map((detection) => {
                    const coordinates = detection.bbox_1000.map((value) =>
                      Number.isFinite(value)
                        ? Math.max(0, Math.min(1000, value))
                        : 0,
                    );
                    const x1 = coordinates[0] ?? 0;
                    const y1 = coordinates[1] ?? 0;
                    const x2 = Math.max(x1, coordinates[2] ?? x1);
                    const y2 = Math.max(y1, coordinates[3] ?? y1);
                    const labelLines = detection.labelLines;
                    const hasLabel = labelLines.length > 0;
                    const longestLabelLine = Math.max(
                      0,
                      ...labelLines.map((line) => line.length),
                    );
                    const labelWidth = hasLabel
                      ? Math.min(
                          480,
                          Math.max(110, longestLabelLine * 5.2 + 14),
                        )
                      : 0;
                    const labelHeight = hasLabel
                      ? labelLines.length * 11 + 8
                      : 0;
                    const labelX = Math.max(
                      0,
                      Math.min(x1, 1000 - labelWidth),
                    );
                    const labelY =
                      y1 >= labelHeight + 5
                        ? y1 - labelHeight - 4
                        : Math.min(1000 - labelHeight, y2 + 4);

                    return (
                      <g key={detection.key}>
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
                        {hasLabel && (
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
                                  key={`${detection.key}-${lineIndex}`}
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
          </FramePreview>
        ) : (
          <div className="empty-view">
            <Film size={28} />
            <p>{loading ? "Loading frame…" : "Frame could not be loaded."}</p>
          </div>
        )}
      </div>
      {error && <div className="error-banner ai-panel-error">{error}</div>}
    </article>
  );
}
