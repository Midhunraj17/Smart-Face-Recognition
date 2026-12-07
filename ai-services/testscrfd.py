import cv2
from insightface.app import FaceAnalysis

print("Loading SCRFD face detection model...")

app = FaceAnalysis(
name="buffalo_l",
allowed_modules=["detection"],
providers=["CPUExecutionProvider"],
)

app.prepare(ctx_id=-1, det_size=(640, 640))

print("SCRFD model loaded successfully!")

# Create a blank image for an initial model-loading test.

image = cv2.imread("test_face.jpg")

if image is None:
    print("Model loading succeeded, but test_face.jpg was not found.")
    print("Place a test image in this folder and run the script again.")
else:
    faces = app.get(image)


print(f"Faces detected: {len(faces)}")

for index, face in enumerate(faces, start=1):
    print(f"Face {index}")
    print(f"Bounding box: {face.bbox.astype(int).tolist()}")
    print(f"Detection confidence: {float(face.det_score):.4f}")

output = app.draw_on(image, faces)
cv2.imwrite("detected_faces.jpg", output)

print("Output saved as detected_faces.jpg")

