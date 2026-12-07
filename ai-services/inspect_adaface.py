from pathlib import Path

import onnxruntime as ort


MODEL_PATH = (
    Path(__file__).resolve().parent
    / "models"
    / "adaface"
    / "ir50_exported.onnx"
)


def main():
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"AdaFace model not found: {MODEL_PATH}"
        )

    session = ort.InferenceSession(
        str(MODEL_PATH),
        providers=["CPUExecutionProvider"],
    )

    print("\n=== MODEL INFORMATION ===")
    print("Model path:", MODEL_PATH)
    print("Execution providers:", session.get_providers())

    print("\n=== INPUTS ===")

    for item in session.get_inputs():
        print("Name:", item.name)
        print("Shape:", item.shape)
        print("Type:", item.type)

    print("\n=== OUTPUTS ===")

    for item in session.get_outputs():
        print("Name:", item.name)
        print("Shape:", item.shape)
        print("Type:", item.type)

    print("\nInspection complete.")


if __name__ == "__main__":
    main()
