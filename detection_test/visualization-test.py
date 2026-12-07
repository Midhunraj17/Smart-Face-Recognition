import json
import cv2
from pathlib import Path

# File paths
IMAGE_PATH = Path("group_photo.jpg")
JSON_PATH = Path("response.json")

# Load the original image
image = cv2.imread(str(Path("d:/Phone/IMG_20251114_135817.jpg")))

if image is None:
    raise FileNotFoundError(f"Could not load image: {IMAGE_PATH}")

height, width = image.shape[:2]

print(f"Image dimensions: {width} x {height}")

# Load SCRFD's response
with JSON_PATH.open("r", encoding="utf-8") as file:
    data = json.load(file)

faces = data.get("faces", [])

print(f"API reported detections: {len(faces)}")

# Check whether the coordinates fit the image
out_of_bounds = 0

for index, face in enumerate(faces, start=1):
    x1, y1, x2, y2 = face["bbox"]

    if (
        x1 < 0 or y1 < 0
        or x2 > width or y2 > height
        or x2 <= x1 or y2 <= y1
    ):
        out_of_bounds += 1
        print(
            f"Detection {index}: coordinates outside "
            f"image bounds: {face['bbox']}"
        )

if out_of_bounds:
    raise ValueError(
        f"{out_of_bounds} detections have invalid coordinates "
        "for this image. Check that the JSON and image match "
        "and that the coordinates are scaled correctly."
    )

# Draw each bounding box
for index, face in enumerate(faces, start=1):
    x1, y1, x2, y2 = face["bbox"]
    confidence = face["confidence"]

    x1, y1, x2, y2 = map(
        lambda value: int(round(value)),
        (x1, y1, x2, y2)
    )

    cv2.rectangle(
        image,
        (x1, y1),
        (x2, y2),
        (0, 255, 0),
        2
    )

    label = f"Face {index}: {confidence:.2f}"

    cv2.putText(
        image,
        label,
        (x1, max(20, y1 - 8)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (0, 255, 0),
        2
    )

# Save the annotated image
output_path = "annotated_detections.jpg"

if not cv2.imwrite(output_path, image):
    raise RuntimeError("Could not save the annotated image.")

print(f"Annotated image saved to: {output_path}")
print(f"Visualized detections: {len(faces)}")