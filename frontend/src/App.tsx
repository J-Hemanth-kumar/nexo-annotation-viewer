import { useEffect, useState } from "react";
import {
  ArrowLeft,
  ArrowRight,
  Film,
  Layers3,
  Sparkles,
  UploadCloud,
} from "lucide-react";
import { AIDetectionPage } from "./components/AIDetectionPage";
import { ComparisonPage } from "./components/ComparisonPage";
import { API_URL } from "./config";
import type { Metadata } from "./types";

type ActiveTab = "comparison" | "ai";

export default function App() {
  const [activeTab, setActiveTab] = useState<ActiveTab>("comparison");
  const [video, setVideo] = useState<File | null>(null);
  const [interval, setInterval] = useState("2");
  const [metadata, setMetadata] = useState<Metadata | null>(null);
  const [uploadBusy, setUploadBusy] = useState(false);
  const [uploadError, setUploadError] = useState("");

  useEffect(() => {
    let cancelled = false;

    async function loadDefaultSession() {
      try {
        const response = await fetch(`${API_URL}/api/default-session`);
        const data = await response.json();
        if (!response.ok) return;
        if (!cancelled) {
          setMetadata(data);
          setInterval(String(data.sample_interval_seconds));
        }
      } catch {
        // The existing manual upload workflow remains available as fallback.
      }
    }

    void loadDefaultSession();
    return () => {
      cancelled = true;
    };
  }, []);

  async function uploadVideo(event: React.FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!video) return;

    setUploadBusy(true);
    setUploadError("");

    const body = new FormData();
    body.append("video", video);
    body.append("sample_interval_seconds", interval);

    try {
      const response = await fetch(`${API_URL}/api/video-sessions`, {
        method: "POST",
        body,
      });
      const data = await response.json();
      if (!response.ok) throw new Error(data.detail || "Video upload failed");

      setMetadata(data);
    } catch (requestError) {
      setUploadError(
        requestError instanceof Error
          ? requestError.message
          : "Video upload failed",
      );
    } finally {
      setUploadBusy(false);
    }
  }

  async function replaceVideo() {
    if (metadata) {
      try {
        const response = await fetch(
          `${API_URL}/api/sessions/${metadata.session_id}`,
          { method: "DELETE" },
        );
        if (!response.ok && response.status !== 404) {
          const data = await response.json();
          throw new Error(data.detail || "Could not delete the video session");
        }
      } catch (requestError) {
        setUploadError(
          requestError instanceof Error
            ? requestError.message
            : "Could not delete the video session",
        );
        return;
      }
    }

    setMetadata(null);
    setVideo(null);
    setUploadError("");
    setActiveTab("comparison");
  }

  return (
    <main className="shell">
      <section className="setup-card shared-video-card">
        <div className="section-heading">
          <div>
            <span className="step">01 / SHARED VIDEO SOURCE</span>
            <h2>Upload your source file</h2>
            <p>
              Upload the video once. Both Annotation Comparison and AI
              Advertisement Detection will use this same video session.
            </p>
          </div>
          <Film size={26} />
        </div>

        {!metadata ? (
          <form onSubmit={uploadVideo}>
            <div className="upload-grid ai-upload-grid">
              <label className="file-field">
                <span className="field-title">SOURCE VIDEO</span>
                <span className={`dropzone ${video ? "selected" : ""}`}>
                  <UploadCloud size={22} />
                  <strong>{video ? video.name : "Choose a video"}</strong>
                  <small>MP4, MOV, MKV, AVI or M4V</small>
                  <input
                    type="file"
                    accept=".mp4,.mov,.mkv,.avi,.m4v"
                    onChange={(event) =>
                      setVideo(event.target.files?.[0] || null)
                    }
                  />
                </span>
              </label>
              <div className="setting">
                <label>Sampling interval (seconds)</label>
                <input
                  value={interval}
                  onChange={(event) => setInterval(event.target.value)}
                  type="number"
                  min="0.01"
                  step="0.01"
                />
              </div>
            </div>
            <div className="form-footer">
              <span>Frame samples are shared across both workflows.</span>
              <button
                className="primary"
                disabled={!video || uploadBusy}
              >
                {uploadBusy ? "Uploading video…" : "Upload video & continue"}
                <ArrowRight size={17} />
              </button>
            </div>
          </form>
        ) : (
          <div className="shared-video-ready">
            <div className="dataset-file">
              <Film size={19} />
              <span>
                <small>SHARED VIDEO SOURCE</small>
                <b>{metadata.video}</b>
              </span>
            </div>
            <div className="shared-video-stats">
              <span>
                {metadata.total_sampled_frames.toLocaleString()} sampled frames
              </span>
              <span>
                {metadata.video_width} × {metadata.video_height}
              </span>
              <span>{metadata.fps.toFixed(2)} FPS</span>
              <span>Every {metadata.sample_interval_seconds}s</span>
            </div>
            <button className="text-button" onClick={replaceVideo}>
              <ArrowLeft size={15} /> Replace video
            </button>
          </div>
        )}

        {uploadError && <div className="error-banner">{uploadError}</div>}
      </section>

      {metadata && (
        <>
          <nav className="app-tabs">
            <button
              className={activeTab === "comparison" ? "active" : ""}
              onClick={() => setActiveTab("comparison")}
            >
              <Layers3 size={16} /> Annotation Comparison
            </button>
            <button
              className={activeTab === "ai" ? "active" : ""}
              onClick={() => setActiveTab("ai")}
            >
              <Sparkles size={16} /> AI Advertisement Detection
            </button>
          </nav>
          {activeTab === "comparison" ? (
            <ComparisonPage
              key={metadata.session_id}
              metadata={metadata}
              onReady={setMetadata}
            />
          ) : (
            <AIDetectionPage
              key={metadata.session_id}
              session={metadata}
            />
          )}
        </>
      )}

      <footer>
        NEXO ANNOTATION REVIEW <span>•</span> HUMAN-IN-THE-LOOP QUALITY
        VISUALIZATION
      </footer>
    </main>
  );
}
