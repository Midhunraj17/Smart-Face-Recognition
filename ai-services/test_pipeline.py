from pathlib import Path

import cv2
import numpy as np

from services.face_detector import (
    decode_image,
    detect_faces_from_image,
)
from services.face_aligner import align_face
from services.face_recognizer import generate_embedding
from services.similarity import cosine_similarity


IMAGE_PATH = Path("test_face.jpg")


def main():
    if not IMAGE_PATH.exists():
        print(f"ERROR: Image not found: {IMAGE_PATH}")
        print("Place a test image named test_face.jpg in ai-services.")
        return

    image_bytes = IMAGE_PATH.read_bytes()
    image = decode_image(image_bytes)

    print("\n1. Image loaded successfully.")
    print("Image shape:", image.shape)

    faces = detect_faces_from_image(image)

    print("\n2. SCRFD detection complete.")
    print("Faces detected:", len(faces))

    if not faces:
        print("No faces detected. Try a clearer image.")
        return

    for index, face in enumerate(faces, start=1):
        print(f"\n--- Face {index} ---")
        print("Bounding box:", face["bbox"])
        print("Detection confidence:", face["confidence"])

        aligned_rgb = align_face(image, face["landmarks"])

        print("3. Face alignment successful.")
        print("Aligned image shape:", aligned_rgb.shape)

        embedding = generate_embedding(aligned_rgb)

        print("4. AdaFace inference successful.")
        print("Embedding shape:", embedding.shape)
        print("Embedding norm:", np.linalg.norm(embedding))
        print("All embedding values finite:",
              np.isfinite(embedding).all())

        # Comparing an embedding with itself is a basic
        # numerical sanity check, not an identity test.
        score = cosine_similarity(embedding, embedding)

        print("5. Self-similarity:", score)


if __name__ == "__main__":
    main()
