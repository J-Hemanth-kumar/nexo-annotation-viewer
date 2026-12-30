import { useEffect, useMemo, useRef, useState } from "react";
import { Layers3, Square } from "lucide-react";
import { API_URL } from "../config";
import {
  MODEL_OPTIONS,
  REASONING_EFFORT_OPTIONS,
  VERSION_OPTIONS,
  isReasoningEffort,
  isVisionModel,
  parseVersion,
  type AnalysisSettings,
} from "../aiOptions";
import type {
  BulkJob,
  BulkItemStatus,
  OpenAIReasoningEffort,
  OpenAIVisionModel,
} from "../types";

const MAX_BULK_FRAMES = 500;
const POLL_INTERVAL_MS = 1500;

type BulkAnalysisPanelProps = {
  sessionId: string;
  totalFrames: number;
  listedFrames: number[];
  /** Starting selection only: the bulk panel keeps its own settings. */
  initialSettings: AnalysisSettings;
  /** Open a finished frame with the settings its bulk job used. */
  onOpenFrame: (sampleNumber: number, settings: AnalysisSettings) => void;
};

type ParsedFrames = { frames: number[]; error: string };

/** Parse "120-180, 200 305" (commas, spaces, new lines, ranges) into frames. */
function parseFrameList(text: string, totalFrames: number): ParsedFrames {
  const frames: number[] = [];
  const seen = new Set<number>();
  const add = (value: number) => {
    if (!seen.has(value)) {
      seen.add(value);
      frames.push(value);
    }
  };

  for (const token of text.split(/[\s,;]+/).filter(Boolean)) {
    const range = token.match(/^(\d+)\s*[-–]\s*(\d+)$/);
    if (range) {
      const start = Number(range[1]);
      const end = Number(range[2]);
      if (end < start) return { frames, error: `Invalid range "${token}".` };
      if (end - start + 1 > MAX_BULK_FRAMES) {
        return { frames, error: `Range "${token}" is too large.` };
      }
      for (let value = start; value <= end; value += 1) add(value);
    } else if (/^\d+$/.test(token)) {
      add(Number(token));
    } else {
      return { frames, error: `"${token}" is not a frame number or range.` };
    }
  }

  const outOfRange = frames.find((value) => value < 1 || value > totalFrames);
  if (outOfRange !== undefined) {
    return {
      frames,
      error: `Frame ${outOfRange} is outside 1–${totalFrames}.`,
    };
  }
  if (frames.length > MAX_BULK_FRAMES) {
    return {
      frames,
      error: `At most ${MAX_BULK_FRAMES} frames per bulk run (${frames.length} entered).`,
    };
  }
  return { frames, error: "" };
}

function formatDuration(seconds: number) {
  const minutes = Math.floor(seconds / 60);
  const rest = Math.round(seconds % 60);
  return minutes ? `${minutes}m ${rest}s` : `${rest}s`;
}

const STATUS_LABEL: Record<BulkItemStatus, string> = {
  queued: "Queued",
  running: "Running",
  done: "Analyzed",
  cached: "Already saved",
  failed: "Failed",
  cancelled: "Cancelled",
};

export function BulkAnalysisPanel({
  sessionId,
  totalFrames,
  listedFrames,
  initialSettings,
  onOpenFrame,
}: BulkAnalysisPanelProps) {
  const [frameText, setFrameText] = useState("");
  const [analysisVersion, setAnalysisVersion] = useState<1 | 2 | 3>(
    initialSettings.version,
  );
  const [visionModel, setVisionModel] = useState<OpenAIVisionModel>(
    initialSettings.model,
  );
  const [reasoningEffort, setReasoningEffort] =
    useState<OpenAIReasoningEffort>(initialSettings.reasoningEffort);
  const [job, setJob] = useState<BulkJob | null>(null);
  const [error, setError] = useState("");
  const [starting, setStarting] = useState(false);
  const pollRef = useRef<number | null>(null);

  const parsed = useMemo(
    () => parseFrameList(frameText, totalFrames),
    [frameText, totalFrames],
  );
  const running = job?.status === "running";

  function stopPolling() {
    if (pollRef.current !== null) {
      window.clearTimeout(pollRef.current);
      pollRef.current = null;
    }
  }

  async function poll(jobId: string) {
    try {
      const response = await fetch(`${API_URL}/api/bulk-jobs/${jobId}`);
      const data = await response.json();
      if (!response.ok) throw new Error(data.detail || "Lost the bulk job.");
      setJob(data);
      if (data.status === "running") {
        pollRef.current = window.setTimeout(
          () => void poll(jobId),
          POLL_INTERVAL_MS,
        );
      }
    } catch (requestError) {
      setError(
        requestError instanceof Error
          ? requestError.message
          : "Could not read bulk progress.",
      );
    }
  }

  // Resume a job that is still running, e.g. after a page reload.
  useEffect(() => {
    let active = true;
    void (async () => {
      try {
        const response = await fetch(
          `${API_URL}/api/sessions/${sessionId}/bulk-jobs`,
        );
        if (!response.ok) return;
        const jobs: BulkJob[] = await response.json();
        const latest = jobs[0];
        if (active && latest) {
          setJob(latest);
          if (latest.status === "running") {
            setAnalysisVersion(latest.version);
            if (isVisionModel(latest.model)) setVisionModel(latest.model);
            setReasoningEffort(latest.reasoning_effort);
          }
          void poll(latest.job_id);
        }
      } catch {
        // No previous job to resume.
      }
    })();
    return () => {
      active = false;
      stopPolling();
    };
  }, [sessionId]);

  async function start() {
    if (!parsed.frames.length || parsed.error) return;
    setStarting(true);
    setError("");
    stopPolling();
    try {
      const response = await fetch(
        `${API_URL}/api/sessions/${sessionId}/analyze-bulk`,
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            sample_numbers: parsed.frames,
            version: analysisVersion,
            model: visionModel,
            reasoning_effort: reasoningEffort,
          }),
        },
      );
      const data = await response.json();
      if (!response.ok) {
        throw new Error(
          typeof data.detail === "string"
            ? data.detail
            : "Could not start bulk analysis.",
        );
      }
      setJob(data);
      pollRef.current = window.setTimeout(
        () => void poll(data.job_id),
        POLL_INTERVAL_MS,
      );
    } catch (requestError) {
      setError(
        requestError instanceof Error
          ? requestError.message
          : "Could not start bulk analysis.",
      );
    } finally {
      setStarting(false);
    }
  }

  async function cancel() {
    if (!job) return;
    try {
      await fetch(`${API_URL}/api/bulk-jobs/${job.job_id}/cancel`, {
        method: "POST",
      });
    } catch {
      setError("Could not cancel the bulk job.");
    }
  }

  const processed = job
    ? job.counts.done + job.counts.cached + job.counts.failed + job.counts.cancelled
    : 0;
  const percent = job && job.total ? Math.round((processed / job.total) * 100) : 0;
  const analyzedPerMinute =
    job && job.elapsed_seconds > 0
      ? (job.counts.done / job.elapsed_seconds) * 60
      : 0;

  return (
    <section className="bulk-analysis-card">
      <div className="bulk-analysis-heading">
        <div>
          <span className="status-dot blue" />
          <h3>Bulk AI analysis</h3>
        </div>
        <div className="ai-panel-actions">
          <label className="ai-version-control">
            <span>VERSION</span>
            <select
              aria-label="Bulk analysis version"
              value={analysisVersion}
              disabled={running}
              onChange={(event) =>
                setAnalysisVersion(parseVersion(event.target.value))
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
              aria-label="Bulk analysis model"
              value={visionModel}
              disabled={running}
              onChange={(event) => {
                if (isVisionModel(event.target.value)) {
                  setVisionModel(event.target.value);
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
              aria-label="Bulk analysis reasoning effort"
              value={reasoningEffort}
              disabled={running}
              onChange={(event) => {
                if (isReasoningEffort(event.target.value)) {
                  setReasoningEffort(event.target.value);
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
        </div>
      </div>

      <div className="bulk-analysis-input">
        <textarea
          aria-label="Frame numbers for bulk analysis"
          placeholder="Frame numbers or ranges, e.g. 120-180, 200, 305"
          value={frameText}
          disabled={running}
          rows={2}
          onChange={(event) => setFrameText(event.target.value)}
        />
        <div className="bulk-analysis-actions">
          <small className={parsed.error ? "bulk-parse-error" : undefined}>
            {parsed.error ||
              `${parsed.frames.length} frame${parsed.frames.length === 1 ? "" : "s"}`}
          </small>
          {listedFrames.length > 0 && (
            <button
              type="button"
              className="ai-analyze-button"
              disabled={running}
              onClick={() => setFrameText(listedFrames.join(", "))}
            >
              Use listed frames ({listedFrames.length})
            </button>
          )}
          {running ? (
            <button
              type="button"
              className="ai-analyze-button"
              onClick={() => void cancel()}
            >
              <Square size={12} /> Cancel
            </button>
          ) : (
            <button
              type="button"
              className="ai-analyze-button"
              disabled={starting || !parsed.frames.length || Boolean(parsed.error)}
              onClick={() => void start()}
            >
              <Layers3 size={14} />
              {starting ? "Starting…" : `Analyze ${parsed.frames.length || ""} frames`}
            </button>
          )}
        </div>
      </div>

      {error && <div className="error-banner ai-panel-error">{error}</div>}

      {job && (
        <div className="bulk-analysis-progress">
          <div className="bulk-progress-summary">
            <strong>
              {processed} / {job.total} · {percent}%
            </strong>
            <span>
              {job.status === "running"
                ? `Running ${job.concurrency} in parallel`
                : job.status === "cancelled"
                  ? "Cancelled"
                  : "Completed"}{" "}
              · Version {job.version} · {job.model} · {job.reasoning_effort}
              {" "}· {formatDuration(job.elapsed_seconds)}
              {analyzedPerMinute > 0 &&
                ` · ${analyzedPerMinute.toFixed(1)} frames/min`}
            </span>
          </div>
          <div className="nav-track bulk-progress-track">
            <div style={{ width: `${percent}%` }} />
          </div>
          <div className="bulk-status-counts">
            <span>Analyzed {job.counts.done}</span>
            <span>Already saved {job.counts.cached}</span>
            <span>Running {job.counts.running}</span>
            <span>Queued {job.counts.queued}</span>
            {job.counts.failed > 0 && (
              <span className="failed">Failed {job.counts.failed}</span>
            )}
            {job.counts.cancelled > 0 && (
              <span>Cancelled {job.counts.cancelled}</span>
            )}
          </div>
          {job.items && (
            <div className="bulk-item-grid">
              {job.items.map((item) => {
                const clickable = item.status === "done" || item.status === "cached";
                const detail =
                  item.status === "failed"
                    ? item.error ?? "Failed"
                    : clickable
                      ? `${item.brand_count ?? 0} brands, ${item.hole_count ?? 0} hole numbers${
                          item.seconds ? ` · ${item.seconds}s` : ""
                        }${item.retries ? ` · ${item.retries} retries` : ""}`
                      : STATUS_LABEL[item.status];
                return (
                  <button
                    type="button"
                    key={item.sample_number}
                    className={`bulk-item ${item.status}`}
                    title={`Frame ${item.sample_number}: ${detail}`}
                    disabled={!clickable}
                    onClick={() => {
                      if (isVisionModel(job.model)) {
                        onOpenFrame(item.sample_number, {
                          version: job.version,
                          model: job.model,
                          reasoningEffort: job.reasoning_effort,
                        });
                      }
                    }}
                  >
                    {item.sample_number}
                  </button>
                );
              })}
            </div>
          )}
        </div>
      )}
    </section>
  );
}
