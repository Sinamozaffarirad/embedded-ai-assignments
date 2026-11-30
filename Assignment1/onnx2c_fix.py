"""Prepare statically quantized ONNX models for the course's onnx2c build.

The course onnx2c build keeps the int32 accumulator of QLinearConv and QGemm.
While resolving each node it overwrites that node's y_scale and y_zero_point
initializers in place. ONNX Runtime's quantizer may share one initializer
between several nodes, such as the input zero point of the CIFAR-10 model.
The in-place write then changes the parameters of the other nodes too.

This module gives every QLinearConv and QGemm private copies of its output
scale and zero point, and points the DequantizeLinear that reads the output
to the same copies. The model computes the same values in ONNX Runtime.
"""

from pathlib import Path

import onnx

# Input positions of y_scale and y_zero_point.
OUTPUT_PARAMETERS = {"QLinearConv": (6, 7), "QGemm": (7, 8)}


def untie_accumulator_params(source, destination):
    model = onnx.load(source)
    graph = model.graph
    initializers = {tensor.name: tensor for tensor in graph.initializer}
    readers = {}
    for node in graph.node:
        for name in node.input:
            readers.setdefault(name, []).append(node)

    copies = 0
    for node in list(graph.node):
        positions = OUTPUT_PARAMETERS.get(node.op_type)
        if positions is None:
            continue
        for dequantize_position, node_position in enumerate(positions, start=1):
            if node_position >= len(node.input) or node.input[node_position] not in initializers:
                continue
            shared = node.input[node_position]
            private = f"{node.output[0]}_onnx2c_{node_position}"
            tensor = onnx.TensorProto()
            tensor.CopyFrom(initializers[shared])
            tensor.name = private
            graph.initializer.append(tensor)
            node.input[node_position] = private
            for reader in readers.get(node.output[0], []):
                if (reader.op_type == "DequantizeLinear"
                        and len(reader.input) > dequantize_position
                        and reader.input[dequantize_position] == shared):
                    reader.input[dequantize_position] = private
            copies += 1

    onnx.checker.check_model(model)
    onnx.save(model, destination)
    return copies


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    print(f"Copied {untie_accumulator_params(args.source, args.destination)} parameters.")
