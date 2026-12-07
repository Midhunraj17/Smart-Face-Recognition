import cv2
import numpy as np
from insightface.app import FaceAnalysis


print("Initializing SCRFD...")

face_analyzer = FaceAnalysis(
    name="buffalo_l",
    allowed_modules=["detection"],
    providers=["CPUExecutionProvider"],
)

face_analyzer.prepare(
    ctx_id=-1,
    det_size=(640, 640),
)

print("SCRFD initialized successfully.")


def decode_image(image_bytes: bytes) -> np.ndarray:
    """Decode uploaded image bytes into a BGR image."""
    image_array = np.frombuffer(image_bytes, dtype=np.uint8)
    image = cv2.imdecode(image_array, cv2.IMREAD_COLOR)

    if image is None:
        raise ValueError("Invalid or unsupported image file.")

    return image


def detect_faces_from_image(image: np.ndarray) -> list[dict]:
    """Detect faces and retain their five facial landmarks."""
    detected_faces = face_analyzer.get(image)

    results = []

    for face in detected_faces:
        landmarks = getattr(face, "kps", None)

        if landmarks is None:
            continue

        results.append(
            {
                "bbox": [
                    round(float(value), 2)
                    for value in face.bbox
                ],
                "confidence": round(float(face.det_score), 4),
                "landmarks": np.asarray(
                    landmarks,
                    dtype=np.float32,
                ),
            }
        )

    return results


def detect_faces(image_bytes: bytes) -> dict:
    """Preserve the existing face-detection API response."""
    image = decode_image(image_bytes)
    detections = detect_faces_from_image(image)

    return {
        "faces_detected": len(detections),
        "faces": [
            {
                "bbox": face["bbox"],
                "confidence": face["confidence"],
            }
            for face in detections
        ],
    }
