from pathlib import Path

import numpy as np

from services.face_detector import decode_image, detect_faces_from_image
from services.face_aligner import align_face
from services.face_recognizer import generate_embedding
from services.similarity import cosine_similarity

IMAGE_DIR = Path(__file__).resolve().parent.parent / "test_images"

IMAGE_FILES = {
    "person_a_1": IMAGE_DIR / "person_a_1.jpeg",
    "person_a_2": IMAGE_DIR / "person_a_2.jpeg",
    "person_b_1": IMAGE_DIR / "person_b_1.jpeg",
}


def get_embedding(image_path: Path) -> np.ndarray:
    if not image_path.is_file():
        raise FileNotFoundError(f"Image not found: {image_path}")

    image = decode_image(image_path.read_bytes())
    faces = detect_faces_from_image(image)

    print(f"{image_path.name}: {len(faces)} face(s) detected")

    if len(faces) != 1:
        raise ValueError(
            f"Expected exactly one face in {image_path.name}; "
            f"found {len(faces)}."
        )

    aligned_face = align_face(image, faces[0]["landmarks"])
    embedding = generate_embedding(aligned_face)

    if embedding.shape != (512,):
        raise ValueError(f"Unexpected embedding shape: {embedding.shape}")

    return embedding


def main():
    embeddings = {
        name: get_embedding(path)
        for name, path in IMAGE_FILES.items()
    }

    comparisons = [
        ("Same image baseline", "person_a_1", "person_a_1"),
        ("Same person", "person_a_1", "person_a_2"),
        ("Different people", "person_a_1", "person_b_1"),
    ]

    print("\nCosine similarity results")
    print("-" * 45)

    for label, first, second in comparisons:
        score = cosine_similarity(
            embeddings[first],
            embeddings[second],
        )
        print(f"{label}: {score:.6f}")


if __name__ == "__main__":
    main()
