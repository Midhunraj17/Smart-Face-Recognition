import numpy as np


def cosine_similarity(
    embedding_a: np.ndarray,
    embedding_b: np.ndarray,
) -> float:
    """
    Calculate cosine similarity between two face embeddings.

    Both inputs must be one-dimensional vectors of equal length.
    """
    a = np.asarray(embedding_a, dtype=np.float32).reshape(-1)
    b = np.asarray(embedding_b, dtype=np.float32).reshape(-1)

    if a.shape != b.shape:
        raise ValueError("Embedding dimensions do not match.")

    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Embeddings contain invalid values.")

    denominator = np.linalg.norm(a) * np.linalg.norm(b)

    if denominator <= 1e-12:
        raise ValueError("Cannot compare zero-length embeddings.")

    score = float(np.dot(a, b) / denominator)

    return float(np.clip(score, -1.0, 1.0))
