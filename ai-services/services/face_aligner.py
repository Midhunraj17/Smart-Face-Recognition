import cv2
import numpy as np
from insightface.utils.face_align import norm_crop


def align_face(image: np.ndarray, landmarks: np.ndarray) -> np.ndarray:
    """
    Align a face using SCRFD's five facial landmarks.

    Args:
        image: Original BGR image.
        landmarks: Five facial landmarks in (x, y) format.

    Returns:
        Aligned RGB face image of size 112x112.
    """
    if image is None or image.size == 0:
        raise ValueError("Input image is empty.")

    if landmarks.shape != (5, 2):
        raise ValueError("Expected exactly five facial landmarks.")

    # InsightFace aligns the face using its five landmarks.
    aligned_bgr = norm_crop(
        image,
        landmarks.astype(np.float32),
        image_size=112,
    )

    # OpenCV uses BGR; AdaFace preprocessing expects RGB.
    aligned_rgb = cv2.cvtColor(aligned_bgr, cv2.COLOR_BGR2RGB)

    return aligned_rgb
