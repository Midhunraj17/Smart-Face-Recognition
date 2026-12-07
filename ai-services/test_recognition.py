from pathlib import Path

import numpy as np

from services.face_detector import (
    decode_image,
    detect_faces_from_image,
)
from services.face_aligner import align_face
from services.face_recognizer import generate_embedding
from services.similarity import cosine_similarity


IMAGE_DIR = Path(__file__).resolve().parent / "test_images"

IMAGE_FILES = {
    "person_a_1": IMAGE_DIR / "person_a_1.jpg",
    "person_a_2": IMAGE_DIR / "person_a_2.jpg",
    "person_b_1": IMAGE_DIR / "person_b_1.jpg",
}


def extract_embedding(image_path: Path) -> np.ndarray:
    """Detect, align, and generate an embedding for one face."""

    if not image_path.is_file():
        raise FileNotFoundError(
            f"Image not found: {image_path}"
        )

    image = decode_image(image_path.read_bytes())
    faces = detect_faces_from_image(image)

    if len(faces) == 0:
        raise ValueError(
            f"No face detected in {image_path.name}"
        )

    if len(faces) > 1:
        raise ValueError(
            f"Multiple faces detected in {image_path.name}. "
            "Use an image containing one clear face."
        )

    face = faces[0]

    aligned_rgb = align_face(
        image,
        face["landmarks"],
    )

    embedding = generate_embedding(aligned_rgb)

    print(
        f"{image_path.name}: "
        f"confidence={face['confidence']:.4f}, "
        f"embedding_shape={embedding.shape}"
    )

    return embedding


def main():
    print("Loading models and extracting embeddings...\n")

    embeddings = {}

    for name, image_path in IMAGE_FILES.items():
        embeddings[name] = extract_embedding(image_path)

    print("\nCosine similarity results")
    print("-" * 40)

    comparisons = [
        ("person_a_1", "person_a_2"),
        ("person_a_1", "person_b_1"),
        ("person_a_2", "person_b_1"),
    ]

    for first, second in comparisons:
        score = cosine_similarity(
            embeddings[first],
            embeddings[second],
        )

        print(f"{first} vs {second}: {score:.4f}")

    print("\nExperiment complete.")
    print(
        "These scores are similarity measurements, "
        "not identity probabilities."
    )


if __name__ == "__main__":
    main()
