import numpy as np

from services.database import get_all_enrolled_embeddings
from services.similarity import cosine_similarity


# Initial threshold for prototype testing only.
# Calibrate this using genuine and impostor comparisons before deployment.
DEFAULT_SIMILARITY_THRESHOLD = 0.50


def find_best_match(
    query_embedding: np.ndarray,
    threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
) -> dict:
    """
    Compare a query face embedding with all enrolled face embeddings.

    Returns the best candidate and whether the candidate passes
    the configured similarity threshold.
    """
    query = np.asarray(query_embedding, dtype=np.float32).reshape(-1)

    if query.shape != (512,):
        raise ValueError("Query embedding must contain 512 values.")

    if not np.isfinite(query).all():
        raise ValueError("Query embedding contains invalid values.")

    if not np.isfinite(threshold) or not -1.0 <= threshold <= 1.0:
        raise ValueError("Threshold must be between -1 and 1.")

    enrolled_embeddings = get_all_enrolled_embeddings()

    if not enrolled_embeddings:
        return {
            "matched": False,
            "status": "no_registered_people",
            "message": "No people have been registered yet.",
            "best_match": None,
        }

    best_match = None

    for record in enrolled_embeddings:
        stored_embedding = np.asarray(
            record["embedding"],
            dtype=np.float32,
        )

        if stored_embedding.shape != (512,):
            continue

        score = cosine_similarity(query, stored_embedding)

        if best_match is None or score > best_match["similarity"]:
            best_match = {
                "person_id": record["person_id"],
                "person_code": record["person_code"],
                "name": record["name"],
                "similarity": round(score, 6),
            }

    if best_match is None:
        raise ValueError("No valid stored face embeddings were found.")

    matched = best_match["similarity"] >= threshold

    return {
        "matched": matched,
        "status": "matched" if matched else "unknown",
        "message": (
            "A candidate passed the configured similarity threshold."
            if matched
            else "No candidate passed the configured similarity threshold."
        ),
        "best_match": best_match if matched else None,
        "best_candidate": best_match,
        "threshold": threshold,
    }
