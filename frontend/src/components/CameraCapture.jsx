import { useEffect, useRef, useState } from "react";

function CameraCapture({ maxCaptures = 5, onCapturesChange }) {
  const videoRef = useRef(null);
  const canvasRef = useRef(null);
  const streamRef = useRef(null);
  const capturesRef = useRef([]);

  const [cameraReady, setCameraReady] = useState(false);
  const [captures, setCaptures] = useState([]);
  const [error, setError] = useState("");

  useEffect(() => {
    let cancelled = false;

    async function startCamera() {
      try {
        if (!navigator.mediaDevices?.getUserMedia) {
          throw new Error(
            "Camera access is unavailable. Open the application using localhost or HTTPS."
          );
        }

        const stream = await navigator.mediaDevices.getUserMedia({
          audio: false,
          video: {
            facingMode: "user",
            width: { ideal: 1280 },
            height: { ideal: 720 },
          },
        });

        if (cancelled) {
          stream.getTracks().forEach((track) => track.stop());
          return;
        }

        streamRef.current = stream;

        if (videoRef.current) {
          videoRef.current.srcObject = stream;
          await videoRef.current.play();
          setCameraReady(true);
        }
      } catch (err) {
        if (!cancelled) {
          if (err.name === "NotAllowedError") {
            setError(
              "Camera permission was denied. Allow camera access in your browser."
            );
          } else if (err.name === "NotFoundError") {
            setError("No camera was found on this device.");
          } else {
            setError(err.message || "Unable to access the camera.");
          }
        }
      }
    }

    startCamera();

    return () => {
      cancelled = true;

      streamRef.current?.getTracks().forEach((track) => track.stop());
      streamRef.current = null;

      capturesRef.current.forEach((capture) => {
        URL.revokeObjectURL(capture.preview);
      });

      capturesRef.current = [];
    };
  }, []);

  function updateCaptures(nextCaptures) {
    capturesRef.current = nextCaptures;
    setCaptures(nextCaptures);
    onCapturesChange?.(nextCaptures);
  }

  async function captureImage() {
    const video = videoRef.current;
    const canvas = canvasRef.current;

    setError("");

    if (!cameraReady || !video || !canvas) {
      setError("The camera is not ready yet.");
      return;
    }

    if (captures.length >= maxCaptures) {
      setError(`You can capture a maximum of ${maxCaptures} images.`);
      return;
    }

    if (!video.videoWidth || !video.videoHeight) {
      setError("The camera frame is not ready. Please try again.");
      return;
    }

    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;

    const context = canvas.getContext("2d");

    if (!context) {
      setError("Unable to capture the camera frame.");
      return;
    }

    context.drawImage(video, 0, 0, canvas.width, canvas.height);

    try {
      const blob = await new Promise((resolve, reject) => {
        canvas.toBlob(
          (result) => {
            if (result) {
              resolve(result);
            } else {
              reject(new Error("Image capture failed."));
            }
          },
          "image/jpeg",
          0.92
        );
      });

      const capture = {
        id: crypto.randomUUID(),
        file: new File([blob], `face-${Date.now()}.jpg`, {
          type: "image/jpeg",
        }),
        preview: URL.createObjectURL(blob),
      };

      updateCaptures([...capturesRef.current, capture]);
    } catch (err) {
      setError(err.message || "Image capture failed.");
    }
  }

  function removeCapture(id) {
    const captureToRemove = capturesRef.current.find(
      (capture) => capture.id === id
    );

    if (captureToRemove) {
      URL.revokeObjectURL(captureToRemove.preview);
    }

    const nextCaptures = capturesRef.current.filter(
      (capture) => capture.id !== id
    );

    updateCaptures(nextCaptures);
    setError("");
  }

  return (
    <section className="camera-capture">
      <h2>Face Capture</h2>

      <p className="camera-instructions">
        Capture your face from different angles. Ensure your face is clearly
        visible and well-lit.
      </p>

      {error && (
        <p className="error-message" role="alert">
          {error}
        </p>
      )}

      <video
        ref={videoRef}
        autoPlay
        muted
        playsInline
        aria-label="Live camera preview"
      />

      <canvas ref={canvasRef} hidden />

      <div className="camera-controls">
        <button
          type="button"
          onClick={captureImage}
          disabled={!cameraReady || captures.length >= maxCaptures}
        >
          {cameraReady ? "Capture Face" : "Starting Camera..."}
        </button>

        <span>
          {captures.length} / {maxCaptures} images captured
        </span>
      </div>

      <div className="pose-guide">
        <strong>Suggested capture sequence</strong>
        <ol>
          <li>Face forward</li>
          <li>Turn slightly left</li>
          <li>Turn slightly right</li>
          <li>Look slightly upward</li>
          <li>Look slightly downward</li>
        </ol>
      </div>

      {captures.length > 0 && (
        <div className="capture-gallery">
          {captures.map((capture, index) => (
            <div key={capture.id} className="capture-item">
              <img
                src={capture.preview}
                alt={`Captured face sample ${index + 1}`}
              />

              <p>Sample {index + 1}</p>

              <button
                type="button"
                onClick={() => removeCapture(capture.id)}
              >
                Remove
              </button>
            </div>
          ))}
        </div>
      )}
    </section>
  );
}

export default CameraCapture;