from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from services.face_detector import decode_image, detect_faces_from_image
from services.face_aligner import align_face


MODEL_PATH = (
    Path(__file__).resolve().parent
    / "models"
    / "adaface"
    / "ir50_exported.onnx"
)

IMAGE_PATH = (
    Path(__file__).resolve().parent
    / "test_images"
    / "person_a_1.jpg"
)

print("Loading AdaFace ONNX model...")

session = ort.InferenceSession(
str(MODEL_PATH),
providers=["CPUExecutionProvider"],
)

print("\n=== MODEL OUTPUTS ===")

for output in session.get_outputs():
    print("Name:", output.name)
    print("Shape:", output.shape)
    print("Type:", output.type)

print("\n=== PREPARING TEST IMAGE ===")

image_bytes = IMAGE_PATH.read_bytes()
image = decode_image(image_bytes)

faces = detect_faces_from_image(image)

if not faces:
    raise RuntimeError("No face detected in the test image.")

aligned_rgb = align_face(image, faces[0]["landmarks"])

print("Aligned image shape:", aligned_rgb.shape)
print("Aligned image dtype:", aligned_rgb.dtype)
print("Pixel range:", aligned_rgb.min(), "to", aligned_rgb.max())

print("\n=== RUNNING MODEL ===")

face = aligned_rgb.astype(np.float32)
face = (face - 127.5) / 127.5

tensor = np.transpose(face, (2, 0, 1))[None, ...].astype(np.float32)

outputs = session.run(
None,
{session.get_inputs()[0].name: tensor},
)

for index, (metadata, output) in enumerate(
zip(session.get_outputs(), outputs)
):
    print(f"\nOutput {index}: {metadata.name}")
    print("Shape:", output.shape)
    print("Minimum:", float(output.min()))
    print("Maximum:", float(output.max()))
    print("Mean:", float(output.mean()))
    print("L2 norm:", float(np.linalg.norm(output)))


if not np.isfinite(output).all():
    raise RuntimeError(f"Output {metadata.name} contains non-finite values.")


embedding = outputs[0][0]

print("\n=== EMBEDDING VALIDATION ===")
print("Embedding dimensions:", embedding.shape)
print("Embedding L2 norm:", float(np.linalg.norm(embedding)))
print("First 10 values:", embedding[:10])

print("\nInspection completed.")
