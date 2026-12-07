import numpy as np

from services.face_aligner import align_face
from services.face_detector import (
    decode_image,
    detect_faces_from_image,
)
from services.face_recognizer import generate_embedding


def process_enrollment_images(
    image_files: list[tuple[str, bytes]],
) -> dict:
    """
    Process multiple images for face enrollment.

    Each image must contain exactly one detectable face.

    Args:
        image_files: A list of (filename, image_bytes) tuples.

    Returns:
        A dictionary containing face embeddings and image metadata.

    Raises:
        ValueError: If an image is invalid or does not contain
                    exactly one detectable face.
    """
    if not image_files:
        raise ValueError("At least one face image is required.")

    processed_images = []

    for filename, image_bytes in image_files:
        if not image_bytes:
            raise ValueError(
                f"The uploaded image '{filename}' is empty."
            )

        try:
            image = decode_image(image_bytes)
        except ValueError as error:
            raise ValueError(
                f"Could not process '{filename}': {error}"
            ) from error

        faces = detect_faces_from_image(image)

        if len(faces) == 0:
            raise ValueError(
                f"No face detected in '{filename}'."
            )

        if len(faces) > 1:
            raise ValueError(
                f"Multiple faces detected in '{filename}'. "
                "Please upload an image containing only one person."
            )

        face = faces[0]

        aligned_face = align_face(
            image,
            face["landmarks"],
        )

        embedding = generate_embedding(aligned_face)

        if embedding.shape != (512,):
            raise ValueError(
                f"Invalid embedding generated for '{filename}'."
            )

        if not np.isfinite(embedding).all():
            raise ValueError(
                f"Non-finite embedding generated for '{filename}'."
            )

        processed_images.append(
            {
                "filename": filename,
                "face_detection_confidence": face["confidence"],
                "embedding": embedding.tolist(),
            }
        )

    return {
        "images_processed": len(processed_images),
        "embedding_dimensions": 512,
        "faces": processed_images,
    }
