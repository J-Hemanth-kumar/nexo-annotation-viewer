import { useCallback, useEffect, useMemo, useState } from "react";
import {
  ArrowLeft,
  ArrowRight,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  FileSpreadsheet,
  Film,
  Gauge,
  Layers3,
  UploadCloud,
} from "lucide-react";
import { API_URL } from "../config";
import { formatNumber, formatTimestamp } from "../format";
import type {
  AIResult,
  Metadata,
  OpenAIReasoningEffort,
  OpenAIVisionModel,
  ReviewFrame,
} from "../types";
import { AIDetectionPage } from "./AIDetectionPage";
import { BulkAnalysisPanel } from "./BulkAnalysisPanel";
import { FramePreview } from "./FramePreview";

type ComparisonView =
  | "unaudited-audited"
  | "unaudited-ai"
  | "audited-ai"
  | "all";

type ReviewPanel = "unaudited" | "audited" | "ai";

const VIEW_OPTIONS: {
  value: ComparisonView;
  label: string;
  panels: ReviewPanel[];
}[] = [
  {
    value: "unaudited-audited",
    label: "Unaudited | Audited",
    panels: ["unaudited", "audited"],
  },
  {
    value: "unaudited-ai",
    label: "Unaudited | AI detected",
    panels: ["unaudited", "ai"],
  },
  {
    value: "audited-ai",
    label: "Audited | AI detected",
    panels: ["audited", "ai"],
  },
  {
    value: "all",
    label: "Unaudited | Audited | AI detected",
    panels: ["unaudited", "audited", "ai"],
  },
];

const PANEL_STATUS_COLOR: Record<ReviewPanel, string> = {
  unaudited: "orange",
  audited: "green",
  ai: "blue",
};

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
  const [comparison, setComparison] = useState<ReviewFrame | null>(null);
  const [aiResult, setAiResult] = useState<AIResult | null>(null);
  const [analysisVersion, setAnalysisVersion] = useState<1 | 2 | 3>(2);
  const [visionModel, setVisionModel] =
    useState<OpenAIVisionModel>("gpt-6.1-terra");
  const [reasoningEffort, setReasoningEffort] =
    useState<OpenAIReasoningEffort>("medium");
  const [frameInput, setFrameInput] = useState("1");
  const [selectedSample, setSelectedSample] = useState(1);
  // Load a matching saved AI result whenever a frame is loaded (Compare /
  // Load frame / bulk list). Only the Analyze button calls OpenAI.
  const [savedAnalysisRequest, setSavedAnalysisRequest] = useState<{
    sample: number;
    id: number;
  } | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [frameInfoCollapsed, setFrameInfoCollapsed] = useState(false);
  const [view, setView] = useState<ComparisonView>("unaudited-audited");

  const canAttach = Boolean(audited && unaudited && !busy);
  const visiblePanels: ReviewPanel[] =
    view === "all"
      ? ["unaudited", "audited", "ai"] as const
      : view === "unaudited-audited"
        ? ["unaudited", "audited"] as const
        : view === "unaudited-ai"
          ? ["unaudited", "ai"] as const
          : ["audited", "ai"] as const;
  const hasAi = view !== "unaudited-audited";
  const currentComparison =
    comparison?.sample_number === selectedSample ? comparison : null;
  const currentAiResult =
    aiResult?.sample_number === selectedSample &&
    aiResult.analysis_version === analysisVersion &&
    aiResult.model === visionModel &&
    aiResult.reasoning_effort === reasoningEffort
      ? aiResult
      : null;
  const identifiedBrands =
    currentAiResult?.brand_list.filter((detection) => detection.brand?.trim()) ??
    [];
  const updateAIResult = useCallback((result: AIResult | null) => {
    setAiResult(result);
  }, []);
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
        await loadFrame(data.comparison_frames[0], data.comparison_frames, true);
      } else {
        setComparison(null);
        setFrameInput("1");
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
    annotationsReady = metadata.annotations_ready,
  ) {
    if (
      !Number.isInteger(sampleNumber) ||
      sampleNumber < 1 ||
      sampleNumber > metadata.total_sampled_frames
    ) {
      setError(
        `Enter a frame number from 1 to ${metadata.total_sampled_frames}.`,
      );
      return;
    }
    if (
      annotationsReady &&
      !availableFrames.includes(sampleNumber) &&
      !hasAi
    ) {
      setError("Enter a frame number listed in either annotation file.");
      return;
    }

    setFrameInput(String(sampleNumber));
    setSelectedSample(sampleNumber);
    setSavedAnalysisRequest(null);
    setComparison(null);
    if (sampleNumber !== selectedSample) {
      setAiResult(null);
    }
    setError("");

    setBusy(true);
    setError("");
    try {
      const response = await fetch(
        `${API_URL}/api/sessions/${metadata.session_id}/review/${sampleNumber}`,
      );
      const data = await response.json();
      if (!response.ok) {
        throw new Error(data.detail || "Could not load review frame");
      }

      setComparison(data);
      setFrameInput(String(sampleNumber));
      setSavedAnalysisRequest({ sample: sampleNumber, id: Date.now() });
    } catch (requestError) {
      setError(
        requestError instanceof Error
          ? requestError.message
          : "Could not load review frame",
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

  const annotationSetup = !metadata.annotations_ready && (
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
      </section>
  );

  return (
    <>
      {annotationSetup}
      <section
        className={`frame-info-bar ${frameInfoCollapsed ? "collapsed" : ""}`}
      >
        <button
          type="button"
          className="frame-info-toggle"
          aria-expanded={!frameInfoCollapsed}
          aria-label={
            frameInfoCollapsed
              ? "Expand frame information"
              : "Collapse frame information"
          }
          onClick={() => setFrameInfoCollapsed((collapsed) => !collapsed)}
        >
          <span>
            <span className="step">FRAME INFORMATION</span>
            <strong>Sample {formatNumber(selectedSample)}</strong>
          </span>
          {frameInfoCollapsed ? (
            <ChevronDown size={18} />
          ) : (
            <ChevronUp size={18} />
          )}
        </button>
        {!frameInfoCollapsed && (
          <div className="frame-info-content" id="frame-info-content">
            <div className="frame-info-toolbar">
              <div>
                <span className="step">03 / SHARED REVIEW</span>
                <h2>Inspect a sampled frame</h2>
              </div>
            </div>

            <div className="comparison-stats-grid">
              <div className="stat-card highlight">
                <span>
                  <Film size={17} /> COMPARISON FRAMES
                </span>
                <strong>
                  {formatNumber(metadata.comparison_frames.length)}
                </strong>
                <small>Listed in either annotation file</small>
              </div>
              <div className="stat-card">
                <span>
                  <Layers3 size={17} /> UNAUDITED
                </span>
                <strong>
                  {formatNumber(metadata.unaudited.annotated_frames)}
                </strong>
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
                    Source frame index{" "}
                    {formatNumber(comparison.source_frame_index)}
                  </span>
                </div>
                {comparisonIndex >= 0 && (
                  <span className="progress-label">
                    {comparisonIndex + 1} OF{" "}
                    {formatNumber(metadata.comparison_frames.length)}{" "}
                    COMPARISON FRAMES
                  </span>
                )}
              </div>
            )}

            {error && <div className="error-banner">{error}</div>}
          </div>
        )}
      </section>
      <div
        className="review-view-switcher"
        role="group"
        aria-label="Comparison layout"
      >
        <span>VIEW</span>
        {VIEW_OPTIONS.map((option) => (
          <button
            type="button"
            className={`view-layout-button ${view === option.value ? "active" : ""}`}
            aria-label={option.label}
            aria-pressed={view === option.value}
            title={option.label}
            onClick={() => setView(option.value)}
            key={option.value}
          >
            <span
              className={`view-layout-icon panel-count-${option.panels.length}`}
              aria-hidden="true"
            >
              {option.panels.map((panel) => (
                <span
                  className={`view-layout-pane ${PANEL_STATUS_COLOR[panel]}`}
                  key={panel}
                />
              ))}
            </span>
          </button>
        ))}
        <form
          className="frame-form review-frame-form"
          onSubmit={(event) => {
            event.preventDefault();
            void loadFrame(Number(frameInput));
          }}
        >
          <label htmlFor="frame-number">FRAME</label>
          <input
            id="frame-number"
            type="number"
            min="1"
            max={metadata.total_sampled_frames}
            value={frameInput}
            onChange={(event) => setFrameInput(event.target.value)}
          />
          <span className="range">
            {metadata.annotations_ready
              ? `${formatNumber(metadata.comparison_frames.length)} listed`
              : `${formatNumber(metadata.total_sampled_frames)} total`}
          </span>
          <button
            className="primary"
            disabled={
              busy ||
              (metadata.annotations_ready &&
                !hasAi &&
                metadata.comparison_frames.length === 0)
            }
          >
            {hasAi ? "Load frame" : "Compare"}
          </button>
        </form>
      </div>
      <section className="comparison-workspace">
      <div
        className={`workspace-visual-panel comparison-visual-panel panel-count-${visiblePanels.length}`}
      >
        {comparison || hasAi ? (
          <div className="comparison-stack">
            {visiblePanels.map((panel) => {
              if (panel === "ai") {
                return (
                  <AIDetectionPage
                    key="ai"
                    session={metadata}
                    frame={currentComparison}
                    loading={busy}
                    analysisVersion={analysisVersion}
                    onAnalysisVersionChange={setAnalysisVersion}
                    visionModel={visionModel}
                    onVisionModelChange={setVisionModel}
                    reasoningEffort={reasoningEffort}
                    onReasoningEffortChange={setReasoningEffort}
                    onResultChange={updateAIResult}
                    savedAnalysisRequest={savedAnalysisRequest}
                  />
                );
              }

              const hasAnnotationSample =
                metadata.annotations_ready &&
                metadata.comparison_frames.includes(selectedSample);
              const side = hasAnnotationSample
                ? currentComparison?.[panel]
                : null;
              const title = panel === "unaudited" ? "Unaudited" : "Audited";
              const color = panel === "unaudited" ? "orange" : "green";
              const description =
                panel === "unaudited"
                  ? "BEFORE HUMAN CORRECTION"
                  : "AFTER HUMAN CORRECTION";
              return (
                <article className={`image-panel ${panel}`} key={panel}>
                  <div className="panel-heading">
                    <div>
                      <span className={`status-dot ${color}`} />
                      <h3>{title}</h3>
                    </div>
                    <span className="state-label">{description}</span>
                  </div>
                  <div className="image-wrap">
                    {side?.image ? (
                      <FramePreview
                        title={`${title} · Sample ${selectedSample}`}
                        width={metadata.video_width}
                        height={metadata.video_height}
                      >
                        <img
                          src={`data:image/jpeg;base64,${side.image}`}
                          alt={`${title} annotation overlay`}
                        />
                      </FramePreview>
                    ) : (
                      <div className="empty-view">
                        <Film size={28} />
                        <p>
                          {!metadata.annotations_ready
                            ? "Attach annotation files to display this source."
                            : hasAnnotationSample
                              ? "Loading annotation frame…"
                              : "No annotation data for this sample."}
                        </p>
                      </div>
                    )}
                  </div>
                </article>
              );
            })}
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
      <div className="navigation comparison-navigation review-navigation">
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
      <section className="review-results">
        {hasAi && (
          <BulkAnalysisPanel
            sessionId={metadata.session_id}
            totalFrames={metadata.total_sampled_frames}
            listedFrames={metadata.comparison_frames}
            initialSettings={{
              version: analysisVersion,
              model: visionModel,
              reasoningEffort,
            }}
            onOpenFrame={(sampleNumber, settings) => {
              // Switch the AI panel to the job's settings so the frame's
              // saved result is shown without a new OpenAI request.
              setAnalysisVersion(settings.version);
              setVisionModel(settings.model);
              setReasoningEffort(settings.reasoningEffort);
              void loadFrame(sampleNumber);
            }}
          />
        )}
        <div
          className={`review-box-counts panel-count-${visiblePanels.length}`}
        >
          {visiblePanels.map((panel) => {
            const count =
              panel === "ai"
                ? currentAiResult?.cached_image_only
                  ? undefined
                  : currentAiResult
                    ? currentAiResult.brand_list.length +
                      currentAiResult.hole_number_list.length
                    : undefined
                : currentComparison?.[panel].box_count ??
                  (metadata.comparison_frames.includes(selectedSample)
                    ? undefined
                    : 0);
            const label =
              panel === "unaudited"
                ? "Unaudited"
                : panel === "audited"
                  ? "Audited"
                  : "AI detected";
            const labels =
              panel === "ai"
                ? [
                    ...identifiedBrands.map((detection) =>
                      [
                        detection.brand?.trim(),
                        detection.location_category?.trim(),
                        detection.location_sub_category?.trim(),
                      ]
                        .filter(Boolean)
                        .join("-"),
                    ),
                    ...(currentAiResult?.hole_number_list ?? []).map(
                      ({ hole_number }) => `Hole number ${hole_number}`,
                    ),
                  ]
                : currentComparison?.[panel].labels ?? [];
            const emptyLabelsMessage =
              panel === "ai"
                ? !currentAiResult
                  ? "Analyze this frame to identify brands and labels."
                  : currentAiResult.cached_image_only
                    ? "This saved frame contains its labels, but detection details are unavailable."
                  : currentAiResult.brand_list.length
                    ? "Logos were detected, but their brand names could not be identified."
                    : "No eligible brand logos were detected in this frame."
                : currentComparison
                  ? "No labels identified for this frame."
                  : "Load a frame to show its labels.";
            return (
              <div
                className={`review-box-count-card ${panel}`}
                key={`${panel}-box-count`}
              >
                <span>{label} boxes</span>
                <strong>
                  {count === undefined ? "—" : formatNumber(count)}
                </strong>
                {panel === "ai" && (
                  <small>
                    {currentAiResult?.cached_image_only
                      ? "Saved analyzed frame"
                      : currentAiResult
                        ? "Detected boxes"
                        : "Analyze to count logos"}
                  </small>
                )}
                <div className="review-box-identifications">
                  <span>Identified brands and labels</span>
                  {labels.length ? (
                    <div className="review-box-labels">
                      {labels.map((item, index) => (
                        <span key={`${item}-${index}`}>{item}</span>
                      ))}
                    </div>
                  ) : (
                    <small>{emptyLabelsMessage}</small>
                  )}
                </div>
              </div>
            );
          })}
        </div>
      </section>
    </>
  );
}
