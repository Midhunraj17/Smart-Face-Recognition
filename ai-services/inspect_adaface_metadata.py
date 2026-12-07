from pathlib import Path

import onnx


MODEL_PATH = (
    Path(__file__).resolve().parent
    / "models"
    / "adaface"
    / "ir50_exported.onnx"
)


def main():
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}"
        )

    model = onnx.load(str(MODEL_PATH))

    print("\n=== MODEL METADATA ===")

    metadata = model.metadata_props

    if not metadata:
        print("No custom metadata found.")

    for item in metadata:
        print(f"{item.key}: {item.value}")

    print("\n=== GRAPH OUTPUTS ===")

    for output in model.graph.output:
        print("Name:", output.name)

        tensor_type = output.type.tensor_type

        print("Element type:", tensor_type.elem_type)

        dimensions = []

        for dimension in tensor_type.shape.dim:
            if dimension.dim_param:
                dimensions.append(dimension.dim_param)
            elif dimension.dim_value:
                dimensions.append(dimension.dim_value)
            else:
                dimensions.append("?")

        print("Shape:", dimensions)

    print("\n=== GRAPH INPUTS ===")

    for input_tensor in model.graph.input:
        print("Name:", input_tensor.name)

        tensor_type = input_tensor.type.tensor_type

        dimensions = []

        for dimension in tensor_type.shape.dim:
            if dimension.dim_param:
                dimensions.append(dimension.dim_param)
            elif dimension.dim_value:
                dimensions.append(dimension.dim_value)
            else:
                dimensions.append("?")

        print("Shape:", dimensions)


if __name__ == "__main__":
    main()
