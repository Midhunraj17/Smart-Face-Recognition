import sys
from pathlib import Path

import torch
import torch.nn.functional as F

# Paths
ROOT = Path(__file__).resolve().parent
SOURCE_DIR = ROOT / "adaface-source"
CHECKPOINT_PATH = SOURCE_DIR / "pretrained" / "adaface_ir50_ms1mv2.ckpt"
OUTPUT_PATH = ROOT / "models" / "adaface" / "ir50_exported.onnx"

sys.path.insert(0, str(SOURCE_DIR))

from net import build_model

def main():
    print("Device: CPU")
    print("Building AdaFace IR-50...")

    model = build_model("ir_50")

    print("Loading checkpoint...")
    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location="cpu",
        weights_only=False,
    )

    state_dict = checkpoint["state_dict"]

    # Original checkpoint keys have a "model." prefix.
    cleaned_state_dict = {
        key.removeprefix("model."): value
        for key, value in state_dict.items()
        if key.startswith("model.")
    }

    model.load_state_dict(cleaned_state_dict, strict=True)
    model.eval()

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    # AdaFace expects 112x112 RGB face images.
    dummy_input = torch.randn(1, 3, 112, 112)

    print("Exporting ONNX model...")

    with torch.no_grad():
        torch.onnx.export(
            model,
            dummy_input,
            str(OUTPUT_PATH),
            input_names=["input"],
            output_names=["embedding"],
            opset_version=17,
            dynamic_axes={
                "input": {0: "batch_size"},
                "embedding": {0: "batch_size"},
            },
            dynamo=False,
        )

    print(f"\nExport completed: {OUTPUT_PATH}")
    print(f"File size: {OUTPUT_PATH.stat().st_size / (1024 * 1024):.2f} MB")


if __name__ == "__main__":
    main()