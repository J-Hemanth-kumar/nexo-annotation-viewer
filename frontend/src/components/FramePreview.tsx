import { useEffect, useRef, useState, type ReactNode } from "react";
import { RotateCcw, X, ZoomIn, ZoomOut } from "lucide-react";

type FramePreviewProps = {
  title: string;
  width: number;
  height: number;
  children: ReactNode;
};

const MIN_ZOOM = 1;
const MAX_ZOOM = 4;
const ZOOM_STEP = 0.5;

export function FramePreview({
  title,
  width,
  height,
  children,
}: FramePreviewProps) {
  const [open, setOpen] = useState(false);
  const [zoom, setZoom] = useState(MIN_ZOOM);
  const closeButtonRef = useRef<HTMLButtonElement>(null);

  useEffect(() => {
    if (!open) return;

    const previousOverflow = document.body.style.overflow;
    document.body.style.overflow = "hidden";
    closeButtonRef.current?.focus();
    const handleKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") setOpen(false);
    };
    window.addEventListener("keydown", handleKeyDown);

    return () => {
      document.body.style.overflow = previousOverflow;
      window.removeEventListener("keydown", handleKeyDown);
    };
  }, [open]);

  function showPreview() {
    setZoom(MIN_ZOOM);
    setOpen(true);
  }

  const fitScale =
    typeof window === "undefined"
      ? 1
      : Math.min(
          1,
          (window.innerWidth - 64) / width,
          (window.innerHeight - 140) / height,
        );
  const previewWidth = Math.max(1, width * fitScale * zoom);
  const previewHeight = Math.max(1, height * fitScale * zoom);

  return (
    <>
      <button
        type="button"
        className="frame-preview-trigger"
        title={`Click to preview ${title}`}
        aria-label={`Open zoomable preview: ${title}`}
        onClick={showPreview}
      >
        {children}
      </button>
      {open && (
        <div
          className="frame-preview-backdrop"
          onClick={(event) => {
            if (event.target === event.currentTarget) setOpen(false);
          }}
        >
          <section
            className="frame-preview-dialog"
            role="dialog"
            aria-modal="true"
            aria-label={title}
          >
            <header className="frame-preview-toolbar">
              <h2>{title}</h2>
              <div>
                <button
                  type="button"
                  aria-label="Zoom out"
                  title="Zoom out"
                  disabled={zoom <= MIN_ZOOM}
                  onClick={() =>
                    setZoom((current) =>
                      Math.max(MIN_ZOOM, current - ZOOM_STEP),
                    )
                  }
                >
                  <ZoomOut size={17} />
                </button>
                <span>{Math.round(zoom * 100)}%</span>
                <button
                  type="button"
                  aria-label="Zoom in"
                  title="Zoom in"
                  disabled={zoom >= MAX_ZOOM}
                  onClick={() =>
                    setZoom((current) =>
                      Math.min(MAX_ZOOM, current + ZOOM_STEP),
                    )
                  }
                >
                  <ZoomIn size={17} />
                </button>
                <button
                  type="button"
                  aria-label="Reset zoom"
                  title="Reset zoom"
                  onClick={() => setZoom(MIN_ZOOM)}
                >
                  <RotateCcw size={16} />
                </button>
                <button
                  ref={closeButtonRef}
                  type="button"
                  aria-label="Close preview"
                  title="Close preview"
                  onClick={() => setOpen(false)}
                >
                  <X size={18} />
                </button>
              </div>
            </header>
            <div
              className={`frame-preview-viewport ${zoom > MIN_ZOOM ? "zoomed" : ""}`}
            >
              <div
                className="frame-preview-frame"
                style={{
                  width: previewWidth,
                  height: previewHeight,
                }}
              >
                {children}
              </div>
            </div>
          </section>
        </div>
      )}
    </>
  );
}
