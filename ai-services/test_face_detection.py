import cv2
from insightface.app import FaceAnalysis

print("Initializing InsightFace...")

app = FaceAnalysis(
    name="buffalo_l",
    providers=["CPUExecutionProvider"]
)

app.prepare(
    ctx_id=-1,
    det_size=(640, 640)
)

print("Model initialized successfully!")

# Load the test image
image = cv2.imread("test_face.jpg")

if image is None:
    raise FileNotFoundError(
        "Could not load test_face.jpg. Check the file path."
    )

print("Image loaded successfully!")

# Detect faces
faces = app.get(image)

print(f"Number of faces detected: {len(faces)}")

for index, face in enumerate(faces, start=1):
    print(f"\nFace {index}")
    print("Bounding box:", face.bbox)
    print("Detection confidence:", face.det_score)

print("\nFace detection test completed!")