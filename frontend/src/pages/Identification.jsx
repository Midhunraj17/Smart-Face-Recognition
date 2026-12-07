import { useEffect, useRef, useState } from "react";
import { recognizeMultipleFaces } from "../services/api";

const FRAME_INTERVAL_MS = 700;
const MAX_FRAME_WIDTH = 640;

function getBoundingBox(face) {
  const box = face.bbox ?? face.bounding_box;

  if (Array.isArray(box) && box.length >= 4) {
    return {
      x1: Number(box[0]),
      y1: Number(box[1]),
      x2: Number(box[2]),
      y2: Number(box[3]),
    };
  }

  if (box && typeof box === "object") {
    if (
      box.x1 !== undefined &&
      box.y1 !== undefined &&
      box.x2 !== undefined &&
      box.y2 !== undefined
    ) {
      return {
        x1: Number(box.x1),
        y1: Number(box.y1),
        x2: Number(box.x2),
        y2: Number(box.y2),
      };
    }

    if (
      box.x !== undefined &&
      box.y !== undefined &&
      box.width !== undefined &&
      box.height !== undefined
    ) {
      return {
        x1: Number(box.x),
        y1: Number(box.y),
        x2: Number(box.x) + Number(box.width),
        y2: Number(box.y) + Number(box.height),
      };
    }
  }

  return null;
}

function getIdentity(face) {
  const candidate =
    face.best_match ??
    face.match ??
    face.person ??
    face;

  const name = candidate.name ?? face.name ?? null;

  const personCode =
    candidate.person_code ??
    candidate.person_id ??
    face.person_code ??
    face.person_id ??
    null;

  const explicitlyMatched =
    face.matched === true ||
    face.is_match === true ||
    face.status === "matched" ||
    face.status === "recognized" ||
    candidate.matched === true;

  const explicitlyUnknown =
    face.matched === false ||
    face.is_match === false ||
    face.status === "unknown" ||
    candidate.matched === false;

  const hasIdentity =
    Boolean(name || personCode) &&
    String(name ?? "").toLowerCase() !== "unknown";

  const matched =
    explicitlyMatched ||
    (!explicitlyUnknown && hasIdentity);

  const similarity =
    face.similarity ??
    candidate.similarity ??
    face.cosine_similarity ??
    null;

  if (!matched) {
    return {
      matched: false,
      label: "Unknown",
      name: null,
      personCode: null,
      similarity: null,
    };
  }

  return {
    matched: true,
    label: [name, personCode].filter(Boolean).join(" | ") ||
      "Recognized",
    name,
    personCode,
    similarity,
  };
}

function drawBoundingBoxes(
  overlay,
  faces,
  frameWidth,
  frameHeight,
  videoWidth,
  videoHeight
) {
  if (!overlay || !videoWidth || !videoHeight) {
    return;
  }

  overlay.width = videoWidth;
  overlay.height = videoHeight;

  const context = overlay.getContext("2d");

  if (!context) {
    return;
  }

  context.clearRect(0, 0, overlay.width, overlay.height);

  const scaleX = videoWidth / frameWidth;
  const scaleY = videoHeight / frameHeight;

  for (const face of faces) {
    const box = getBoundingBox(face);

    if (!box) {
      continue;
    }

    const coordinates = [
      box.x1,
      box.y1,
      box.x2,
      box.y2,
    ];

    if (!coordinates.every(Number.isFinite)) {
      continue;
    }

    const x = box.x1 * scaleX;
    const y = box.y1 * scaleY;
    const width = (box.x2 - box.x1) * scaleX;
    const height = (box.y2 - box.y1) * scaleY;

    if (width <= 0 || height <= 0) {
      continue;
    }

    const identity = getIdentity(face);

    const lineWidth = Math.max(
      2,
      Math.round(videoWidth / 400)
    );

    const fontSize = Math.max(
      13,
      Math.round(videoWidth / 70)
    );

    const padding = 6;

    context.lineWidth = lineWidth;
    context.strokeStyle = identity.matched
      ? "#34d399"
      : "#fb7185";

    // const mirroredX = canvas.width - x - width;

    context.strokeRect(x, y, width, height);

    let label = identity.label;

    if (typeof identity.similarity === "number") {
      label += ` (${identity.similarity.toFixed(3)})`;
    }

    context.font = `600 ${fontSize}px Arial`;

    const textWidth = context.measureText(label).width;
    const labelHeight = fontSize + padding * 2;
    const labelWidth = textWidth + padding * 2;
    const labelY = Math.max(0, y - labelHeight);

    context.fillStyle = identity.matched
      ? "#065f46"
      : "#9f1239";

    context.fillRect(
      x,
      labelY,
      labelWidth,
      labelHeight
    );

    context.fillStyle = "#ffffff";

    context.fillText(
      label,
      x + padding,
      labelY + fontSize + padding / 2
    );
  }
}

function MetricCard({
  label,
  value,
  description,
  status,
  icon,
}) {
  return (
    <article className="ai-metric-card">
      <div className="ai-metric-top">
        <span className="ai-metric-label">{label}</span>

        <span className="ai-metric-icon" aria-hidden="true">
          {icon}
        </span>
      </div>

      <div className="ai-metric-value">{value}</div>

      <div className="ai-metric-bottom">
        <span className={`ai-status-dot ${status ?? ""}`} />
        <span>{description}</span>
      </div>
    </article>
  );
}

function Identification() {
  const videoRef = useRef(null);
  const processingCanvasRef = useRef(null);
  const overlayCanvasRef = useRef(null);

  const streamRef = useRef(null);
  const runningRef = useRef(false);
  const timeoutRef = useRef(null);

  const [cameraReady, setCameraReady] = useState(false);
  const [running, setRunning] = useState(false);
  const [facesDetected, setFacesDetected] = useState(0);
  const [error, setError] = useState("");
  const [lastProcessed, setLastProcessed] = useState("");
  const [processing, setProcessing] = useState(false);

  useEffect(() => {
    let cancelled = false;

    async function startCamera() {
      try {
        if (!navigator.mediaDevices?.getUserMedia) {
          throw new Error(
            "Camera access requires localhost or HTTPS."
          );
        }

        const stream =
          await navigator.mediaDevices.getUserMedia({
            audio: false,
            video: {
              facingMode: "user",
              width: { ideal: 640 },
              height: { ideal: 480 },
            },
          });

        if (cancelled) {
          stream.getTracks().forEach((track) => track.stop());
          return;
        }

        streamRef.current = stream;

        const video = videoRef.current;

        if (video) {
          video.srcObject = stream;
          await video.play();

          if (!cancelled) {
            setCameraReady(true);
          }
        }
      } catch (err) {
        if (!cancelled) {
          if (err.name === "NotAllowedError") {
            setError(
              "Camera permission was denied. Allow camera access in your browser."
            );
          } else {
            setError(
              err.message || "Unable to start the webcam."
            );
          }
        }
      }
    }

    startCamera();

    return () => {
      cancelled = true;
      runningRef.current = false;

      if (timeoutRef.current) {
        clearTimeout(timeoutRef.current);
      }

      streamRef.current
        ?.getTracks()
        .forEach((track) => track.stop());

      streamRef.current = null;
    };
  }, []);

  async function processFrame() {
    if (!runningRef.current) {
      return;
    }

    const video = videoRef.current;
    const processingCanvas = processingCanvasRef.current;
    const overlayCanvas = overlayCanvasRef.current;

    if (
      !video ||
      !processingCanvas ||
      !overlayCanvas ||
      !video.videoWidth ||
      !video.videoHeight
    ) {
      scheduleNextFrame();
      return;
    }

    const videoWidth = video.videoWidth;
    const videoHeight = video.videoHeight;

    const scale = Math.min(
      1,
      MAX_FRAME_WIDTH / videoWidth
    );

    const frameWidth = Math.round(videoWidth * scale);
    const frameHeight = Math.round(videoHeight * scale);

    processingCanvas.width = frameWidth;
    processingCanvas.height = frameHeight;

    const context = processingCanvas.getContext("2d");

    if (!context) {
      setError("Unable to prepare the video frame.");
      stopIdentification();
      return;
    }

    context.drawImage(
      video,
      0,
      0,
      frameWidth,
      frameHeight
    );

    try {
      const blob = await new Promise((resolve, reject) => {
        processingCanvas.toBlob(
          (result) => {
            if (result) {
              resolve(result);
            } else {
              reject(
                new Error("Unable to capture a video frame.")
              );
            }
          },
          "image/jpeg",
          0.8
        );
      });

      if (!runningRef.current) {
        return;
      }

      const imageFile = new File(
        [blob],
        "video-frame.jpg",
        { type: "image/jpeg" }
      );

      setProcessing(true);

      const response =
        await recognizeMultipleFaces(imageFile);

      if (!runningRef.current) {
        return;
      }

      const results = Array.isArray(response.results)
        ? response.results
        : [];

      setFacesDetected(
        response.faces_detected ?? results.length
      );

      setError("");

      drawBoundingBoxes(
        overlayCanvas,
        results,
        frameWidth,
        frameHeight,
        videoWidth,
        videoHeight
      );

      setLastProcessed(
        new Date().toLocaleTimeString()
      );
    } catch (err) {
      if (runningRef.current) {
        setError(
          err.message ||
            "Unable to process the current frame."
        );
      }
    } finally {
      setProcessing(false);
    }

    scheduleNextFrame();
  }

  function scheduleNextFrame() {
    if (!runningRef.current) {
      return;
    }

    timeoutRef.current = setTimeout(
      processFrame,
      FRAME_INTERVAL_MS
    );
  }

  function startIdentification() {
    if (runningRef.current || !cameraReady) {
      return;
    }

    setError("");
    setFacesDetected(0);
    setLastProcessed("");

    runningRef.current = true;
    setRunning(true);

    processFrame();
  }

  function stopIdentification() {
    runningRef.current = false;
    setRunning(false);
    setProcessing(false);

    if (timeoutRef.current) {
      clearTimeout(timeoutRef.current);
      timeoutRef.current = null;
    }

    const overlay = overlayCanvasRef.current;

    if (overlay) {
      const context = overlay.getContext("2d");

      context?.clearRect(
        0,
        0,
        overlay.width,
        overlay.height
      );
    }

    setFacesDetected(0);
  }

  const cameraStatus = cameraReady
    ? "Connected"
    : error
      ? "Unavailable"
      : "Connecting";

  const identificationStatus = running
    ? "Active"
    : "Standby";

  return (
    <main className="ai-dashboard">
      <header className="ai-dashboard-header">
        <div className="ai-brand">
          <div className="ai-brand-icon" aria-hidden="true">
            <svg
              viewBox="0 0 24 24"
              fill="none"
              stroke="currentColor"
              strokeWidth="1.7"
            >
              <path d="M3 8V5a2 2 0 0 1 2-2h3" />
              <path d="M16 3h3a2 2 0 0 1 2 2v3" />
              <path d="M21 16v3a2 2 0 0 1-2 2h-3" />
              <path d="M8 21H5a2 2 0 0 1-2-2v-3" />
              <circle cx="12" cy="10" r="3" />
              <path d="M6.5 18a5.5 5.5 0 0 1 11 0" />
            </svg>
          </div>

          <div>
            <p className="ai-brand-eyebrow">COMPUTER VISION</p>
            <h1 className="ai-brand-title">
              Smart<span>Face</span>
            </h1>
          </div>
        </div>

        <div className="ai-header-status">
          <span
            className={`ai-status-dot ${
              running ? "is-active" : ""
            }`}
          />

          <span>
            {running ? "Monitoring" : "System Standby"}
          </span>
        </div>
      </header>

      <section className="ai-page-heading">
        <div>
          <div className="ai-breadcrumb">
            WORKSPACE <span>/</span> IDENTIFICATION
          </div>

          <h2>Live Identification</h2>

          <p>
            Real-time face detection and identity matching
            through your camera.
          </p>
        </div>

        <div
          className={`ai-mode-badge ${
            running ? "is-running" : ""
          }`}
        >
          <span className="ai-status-dot" />
          {running ? "LIVE SESSION" : "READY TO START"}
        </div>
      </section>

      {error && (
        <div
          className="ai-alert"
          role="alert"
        >
          <span className="ai-alert-icon" aria-hidden="true">
            !
          </span>

          <div>
            <strong>Attention required</strong>
            <p>{error}</p>
          </div>
        </div>
      )}

      <section className="ai-metrics-grid">
        <MetricCard
          label="Camera Status"
          value={cameraStatus}
          description={
            cameraReady
              ? "Webcam initialized"
              : error
                ? "Check camera access"
                : "Initializing device"
          }
          status={
            cameraReady
              ? "is-active"
              : error
                ? "is-error"
                : ""
          }
          icon="◉"
        />

        <MetricCard
          label="Recognition Engine"
          value={identificationStatus}
          description={
            running
              ? "Frame processing enabled"
              : "Awaiting activation"
          }
          status={running ? "is-active" : ""}
          icon="⌘"
        />

        <MetricCard
          label="Faces Detected"
          value={facesDetected}
          description="Latest processed frame"
          status={facesDetected > 0 ? "is-active" : ""}
          icon="◎"
        />
      </section>

      <section className="ai-workspace-grid">
        <article className="ai-panel ai-camera-panel">
          <div className="ai-panel-header">
            <div>
              <p className="ai-panel-eyebrow">
                CAMERA INTERFACE
              </p>

              <h3>Live Camera Feed</h3>

              <p className="ai-panel-description">
                Visual detection and recognition overlay.
              </p>
            </div>

            <span
              className={`ai-camera-badge ${
                running ? "is-running" : ""
              }`}
            >
              <span className="ai-status-dot" />
              {running ? "LIVE" : "PREVIEW"}
            </span>
          </div>

          <div className="ai-camera-frame">
            <div className="ai-camera-topbar">
              <span>CAM-01</span>
              <span>LOCAL WEBCAM</span>
            </div>

            <div className="video-identification-container">
              <video
                ref={videoRef}
                className="identification-video"
                autoPlay
                muted
                playsInline
                aria-label="Live webcam feed"
              />

              <canvas
                ref={overlayCanvasRef}
                className="identification-overlay"
                aria-hidden="true"
              />

              {!cameraReady && (
                <div className="ai-camera-placeholder">
                  <div className="ai-camera-placeholder-icon">
                    ◉
                  </div>

                  <strong>
                    {error
                      ? "Camera unavailable"
                      : "Initializing camera"}
                  </strong>

                  <p>
                    {error
                      ? "Resolve the camera issue to continue."
                      : "Waiting for webcam access..."}
                  </p>
                </div>
              )}

              {cameraReady && !running && (
                <div className="ai-camera-hint">
                  Camera ready · Start identification to scan faces
                </div>
              )}

              <canvas
                ref={processingCanvasRef}
                hidden
              />
            </div>

            <div className="ai-camera-footer">
              <span>
                <span
                  className={`ai-status-dot ${
                    cameraReady ? "is-active" : ""
                  }`}
                />
                {cameraReady ? "Signal available" : "No signal"}
              </span>

              <span>
                {running ? "Recognition enabled" : "Recognition paused"}
              </span>
            </div>
          </div>

          <div className="ai-control-section">
            <div className="ai-control-copy">
              <strong>Identification controls</strong>

              <p>
                {running
                  ? "The camera feed is being submitted for analysis."
                  : "Start a session to detect and identify faces."}
              </p>
            </div>

            <div className="identification-controls">
              {!running ? (
                <button
                  type="button"
                  onClick={startIdentification}
                  disabled={!cameraReady}
                >
                  <span aria-hidden="true">▶</span>
                  {cameraReady
                    ? "Start Identification"
                    : "Camera Initializing"}
                </button>
              ) : (
                <button
                  type="button"
                  className="stop-identification-button"
                  onClick={stopIdentification}
                >
                  <span aria-hidden="true">■</span>
                  Stop Session
                </button>
              )}
            </div>
          </div>
        </article>

        <aside className="ai-side-column">
          <article className="ai-panel ai-session-panel">
            <div className="ai-panel-header">
              <div>
                <p className="ai-panel-eyebrow">
                  SESSION OVERVIEW
                </p>

                <h3>System Status</h3>
              </div>

              <span
                className={`ai-status-symbol ${
                  running ? "is-active" : ""
                }`}
              >
                {running ? "✓" : "○"}
              </span>
            </div>

            <div className="ai-session-list">
              <div className="ai-session-row">
                <span>Camera</span>

                <span
                  className={`ai-inline-status ${
                    cameraReady ? "is-active" : "is-inactive"
                  }`}
                >
                  {cameraStatus}
                </span>
              </div>

              <div className="ai-session-row">
                <span>Recognition</span>

                <span
                  className={`ai-inline-status ${
                    running ? "is-active" : "is-inactive"
                  }`}
                >
                  {identificationStatus}
                </span>
              </div>

              <div className="ai-session-row">
                <span>Frame interval</span>
                <strong>{FRAME_INTERVAL_MS} ms</strong>
              </div>

              <div className="ai-session-row">
                <span>Max frame width</span>
                <strong>{MAX_FRAME_WIDTH} px</strong>
              </div>
            </div>

            <div className="ai-session-notice">
              <span aria-hidden="true">i</span>

              <p>
                Recognition results depend on backend response
                time and the quality of the camera image.
              </p>
            </div>
          </article>

          <article className="ai-panel ai-results-panel">
            <div className="ai-panel-header">
              <div>
                <p className="ai-panel-eyebrow">
                  PROCESSING ACTIVITY
                </p>

                <h3>Latest Activity</h3>
              </div>

              <span className="ai-activity-icon" aria-hidden="true">
                ↗
              </span>
            </div>

            <div className="ai-activity-content">
              <div className="ai-activity-indicator">
                <span
                  className={`ai-activity-pulse ${
                    processing ? "is-processing" : ""
                  }`}
                />
              </div>

              <div className="ai-activity-details">
                <strong>
                  {processing
                    ? "Processing frame"
                    : lastProcessed
                      ? "Frame processed"
                      : running
                        ? "Waiting for results"
                        : "No activity yet"}
                </strong>

                <p>
                  {processing
                    ? "Waiting for the recognition API."
                    : lastProcessed
                      ? `Last successful response: ${lastProcessed}`
                      : running
                        ? "The next response will appear here."
                        : "Start identification to begin processing."}
                </p>
              </div>
            </div>

            <div className="ai-activity-summary">
              <span>Detected in latest frame</span>
              <strong>{facesDetected}</strong>
            </div>
          </article>
        </aside>
      </section>

      <footer className="ai-dashboard-footer">
        <span>SMART FACE RECOGNITION SYSTEM</span>

        <span>
          AI inference service ·{" "}
          {running ? "Active" : "Standby"}
        </span>
      </footer>

      <p className="identification-note">
        Prototype notice: the system periodically sends camera
        frames to the recognition API. Detection boxes reflect
        the latest response. Persistent identity tracking and
        entry/exit analytics are not implemented in this interface.
      </p>
    </main>
  );
}

export default Identification;

