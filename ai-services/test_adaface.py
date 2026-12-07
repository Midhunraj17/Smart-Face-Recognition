import onnxruntime as ort
import numpy as np

MODEL_PATH = r"models\adaface\ir50.onnx"

print("Device: CPU")
print("Loading AdaFace ONNX model...")

session = ort.InferenceSession(
    MODEL_PATH,
    providers=["CPUExecutionProvider"]
)

# Get model input details
model_input = session.get_inputs()[0]

print("Model loaded successfully!")
print("Input name:", model_input.name)
print("Input shape:", model_input.shape)

# Create a dummy input tensor
input_tensor = np.random.randn(
    1, 3, 112, 112
).astype(np.float32)

print("\nRunning inference...")

# Execute the model
outputs = session.run(
    None,
    {model_input.name: input_tensor}
)

embedding = outputs[0]

print("Inference successful!")
print("Embedding shape:", embedding.shape)
print("Embedding dimension:", embedding.shape[-1])

print("\nSUCCESS: AdaFace ONNX inference completed!")