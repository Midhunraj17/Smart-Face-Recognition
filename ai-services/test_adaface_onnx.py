import onnxruntime as ort
import numpy as np

MODEL_PATH = r"models\adaface\ir50_exported.onnx"

print("Device: CPU")
print("Loading AdaFace ONNX model...")

session = ort.InferenceSession(
    MODEL_PATH,
    providers=["CPUExecutionProvider"]
)

model_input = session.get_inputs()[0]
model_output = session.get_outputs()[0]

print("Model loaded successfully!")
print("Input shape:", model_input.shape)
print("Output shape:", model_output.shape)

# Simulate one preprocessed face image.
face = np.random.randn(1, 3, 112, 112).astype(np.float32)

print("\nRunning inference...")

embedding = session.run(
    [model_output.name],
    {model_input.name: face}
)[0]

print("Inference successful!")
print("Embedding shape:", embedding.shape)
print("Embedding dimension:", embedding.shape[-1])
print("Embedding finite:", bool(np.isfinite(embedding).all()))

assert embedding.shape == (1, 512), (
    f"Unexpected embedding shape: {embedding.shape}"
)
assert np.isfinite(embedding).all(), "Embedding contains NaN or infinity"

print("\nSUCCESS: AdaFace generated a valid 512-dimensional embedding!")