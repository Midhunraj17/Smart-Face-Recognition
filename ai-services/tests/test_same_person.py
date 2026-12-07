from itertools import combinations
from pathlib import Path

from services.face_detector import decode_image, detect_faces_from_image
from services.face_aligner import align_face
from services.face_recognizer import generate_embedding
from services.similarity import cosine_similarity

IMAGE_DIR = Path(__file__).resolve().parent.parent / "test_images"

IMAGE_NAMES = [
    "person_a_1.jpeg",
    "person_a_2.jpeg",
    "person_a_3.jpeg",
    "person_a_4.jpeg",
]

def get_embedding(filename):
    path = IMAGE_DIR / filename

    if not path.is_file():
        raise FileNotFoundError(f"Missing image: {path}")

    image = decode_image(path.read_bytes())
    faces = detect_faces_from_image(image)

    print(f"{filename}: {len(faces)} face(s) detected")

    if len(faces) != 1:
        raise ValueError(
            f"Expected exactly one face in {filename}; found {len(faces)}."
        )

    aligned = align_face(image, faces[0]["landmarks"])
    return generate_embedding(aligned)

def main():
    embeddings = {
        name: get_embedding(name)
        for name in IMAGE_NAMES
    }

    scores = []

    print("\nSame-person cosine similarities")
    print("-" * 55)

    for first, second in combinations(IMAGE_NAMES, 2):
        score = cosine_similarity(embeddings[first], embeddings[second])
        scores.append(score)
        print(f"{first} vs {second}: {score:.6f}")

    print("\nSummary")
    print("-" * 55)
    print(f"Comparisons: {len(scores)}")
    print(f"Minimum similarity: {min(scores):.6f}")
    print(f"Maximum similarity: {max(scores):.6f}")
    print(f"Mean similarity: {sum(scores) / len(scores):.6f}")

if __name__ == "__main__":
    main()
