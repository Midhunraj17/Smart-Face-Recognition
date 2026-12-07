import numpy as np
from services.face_detector import decode_image, detect_faces_from_image
from services.face_aligner import align_face
from services.face_recognizer import generate_embedding

image_path = input("Enter the path to a face image: ").strip().strip('"')

with open(image_path, "rb") as f:
    image_bytes = f.read()

image = decode_image(image_bytes)
faces = detect_faces_from_image(image)

print(f"\nFaces detected: {len(faces)}")

if len(faces) == 0:
    print("TEST FAILED: No face detected.")
    raise SystemExit(1)

if len(faces) > 1:
    print("TEST FAILED: More than one face detected. Use a single-person image.")
    raise SystemExit(1)

aligned_face = align_face(image, faces[0]["landmarks"])
embedding = generate_embedding(aligned_face)

print("Aligned face shape:", aligned_face.shape)
print("Embedding shape:", embedding.shape)
print("Embedding data type:", embedding.dtype)
print("All values finite:", bool(np.isfinite(embedding).all()))
print("Embedding L2 norm:", float(np.linalg.norm(embedding)))
print("First 10 values:", embedding[:10].tolist())

assert embedding.shape == (512,), "Expected a 512-dimensional embedding"
assert np.isfinite(embedding).all(), "Embedding contains invalid values"
assert np.isclose(np.linalg.norm(embedding), 1.0, atol=1e-5), "Embedding is not normalized"

print("\nTEST PASSED: Face embedding generated successfully.")
