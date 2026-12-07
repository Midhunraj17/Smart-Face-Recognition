from pathlib import Path

import numpy as np
import onnxruntime as ort
from scipy.datasets import face
from torch import norm


MODEL_PATH = (
    Path(__file__).resolve().parent.parent
    / "models"
    / "adaface"
    / "ir50_exported.onnx"
)

print("Loading AdaFace ONNX model...")

session = ort.InferenceSession(
    str(MODEL_PATH),
    providers=["CPUExecutionProvider"],
)

input_name = session.get_inputs()[0].name
embedding_output_name = session.get_outputs()[0].name

print("AdaFace initialized successfully.")


def generate_embedding(aligned_rgb: np.ndarray) -> np.ndarray:
    """
    Generate a normalized 512-dimensional face embedding.

    Input:
        RGB face image of shape (112, 112, 3), uint8 or float-compatible.

    Returns:
        L2-normalized float32 embedding of shape (512,).
    """
    if aligned_rgb.shape != (112, 112, 3):
        raise ValueError(
            f"Expected an RGB face of shape (112, 112, 3); "
            f"received {aligned_rgb.shape}."
        )

# The input is RGB, but the original AdaFace inference
# implementation converts RGB to BGR before normalization.
    face = aligned_rgb[:, :, ::-1].astype(np.float32)

# Normalize pixel values from [0, 255] to [-1, 1].
    face = (face - 127.5) / 127.5

# Convert HWC to CHW and add the batch dimension.
    tensor = np.ascontiguousarray(
    np.transpose(face, (2, 0, 1))[None, ...],
    dtype=np.float32,
)

    outputs = session.run(
            [embedding_output_name],
            {input_name: tensor.astype(np.float32)},
        )

    embedding = outputs[0][0].astype(np.float32)

    if embedding.shape != (512,):
            raise RuntimeError(
                f"Expected a 512-dimensional embedding; "
                f"received {embedding.shape}."
            )

    if not np.isfinite(embedding).all():
            raise RuntimeError("AdaFace produced a non-finite embedding.")

        # L2 normalization enables cosine-similarity matching.
    norm = np.linalg.norm(embedding)

    if norm <= 1e-12:
            raise RuntimeError("AdaFace produced a zero embedding.")

    return embedding / norm