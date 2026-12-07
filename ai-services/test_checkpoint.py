import torch

CHECKPOINT = r"adaface-source\pretrained\adaface_ir50_ms1mv2.ckpt"

print("Device: CPU")
print("Loading original AdaFace checkpoint...")

try:
    checkpoint = torch.load(
        CHECKPOINT,
        map_location="cpu",
        weights_only=False
    )

    print("\nCheckpoint loaded successfully!")
    print("Checkpoint type:", type(checkpoint).__name__)

    if isinstance(checkpoint, dict):
        print("Available keys:", list(checkpoint.keys())[:20])

except Exception as error:
    print("\nCheckpoint loading failed.")
    print("Error:", repr(error))
