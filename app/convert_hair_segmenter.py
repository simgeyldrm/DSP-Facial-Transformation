"""Convert the pinned Google HairSegmenter to ONNX using isolated validation tools."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnx
import tflite
from onnx import TensorProto, helper, numpy_helper

from dsp_facial_studio.vision.hair_segmenter import HAIR_REFERENCE
from dsp_facial_studio.vision.model_registry import verify_model_file


def convert(source: Path, destination: Path) -> None:
    verify_model_file(source, HAIR_REFERENCE)
    model = tflite.Model.GetRootAsModel(source.read_bytes(), 0)
    graph = model.Subgraphs(0)
    nodes = []
    initializers = []

    def shape(index):
        return tuple(map(int, graph.Tensors(index).ShapeAsNumpy()))

    def constant(name, array):
        initializers.append(numpy_helper.from_array(np.ascontiguousarray(array), name))
        return name

    def weight(index):
        buffer = model.Buffers(graph.Tensors(index).Buffer())
        return np.frombuffer(buffer.DataAsNumpy().tobytes(), np.float32).reshape(shape(index))

    def add(kind, inputs, outputs, **attributes):
        nodes.append(helper.make_node(kind, inputs, outputs, **attributes))

    add("Transpose", ["rgba"], ["t0"], perm=[0, 3, 1, 2])
    for index in range(graph.OperatorsLength()):
        operator = graph.Operators(index)
        code = model.OperatorCodes(operator.OpcodeIndex())
        kind = code.BuiltinCode()
        ins = operator.InputsAsNumpy().tolist()
        outs = operator.OutputsAsNumpy().tolist()
        names = [f"t{i}" for i in ins]
        outputs = [f"t{i}" for i in outs]
        binary = operator.BuiltinOptions()
        ops = tflite.BuiltinOperator
        if kind in (ops.CONV_2D, ops.DEPTHWISE_CONV_2D):
            depthwise = kind == ops.DEPTHWISE_CONV_2D
            options = tflite.DepthwiseConv2DOptions() if depthwise else tflite.Conv2DOptions()
            options.Init(binary.Bytes, binary.Pos)
            assert options.FusedActivationFunction() == tflite.ActivationFunctionType.NONE
            strides = [options.StrideH(), options.StrideW()]
            dilation = [options.DilationHFactor(), options.DilationWFactor()]
            kernel = (
                weight(ins[1]).transpose(3, 0, 1, 2)
                if depthwise
                else (weight(ins[1]).transpose(0, 3, 1, 2))
            )
            pads = []
            for dim, step, width, rate in zip(
                (1, 2), strides, kernel.shape[2:], dilation, strict=True
            ):
                total = max(
                    0,
                    (shape(outs[0])[dim] - 1) * step + (width - 1) * rate + 1 - shape(ins[0])[dim],
                )
                pads.append((total // 2, total - total // 2))
            add(
                "Conv",
                [names[0], constant(names[1], kernel), constant(names[2], weight(ins[2]))],
                outputs,
                strides=strides,
                dilations=dilation,
                pads=[*map(lambda p: p[0], pads), *map(lambda p: p[1], pads)],
                group=shape(ins[0])[-1] if depthwise else 1,
            )
        elif kind == ops.PRELU:
            add(
                "PRelu",
                [names[0], constant(names[1], weight(ins[1]).reshape(1, -1, 1, 1))],
                outputs,
            )
        elif kind == ops.ADD:
            options = tflite.AddOptions()
            options.Init(binary.Bytes, binary.Pos)
            assert options.FusedActivationFunction() == tflite.ActivationFunctionType.NONE
            add("Add", names, outputs)
        elif kind == ops.CONCATENATION:
            options = tflite.ConcatenationOptions()
            options.Init(binary.Bytes, binary.Pos)
            assert options.Axis() in (3, -1)
            assert options.FusedActivationFunction() == tflite.ActivationFunctionType.NONE
            add("Concat", names, outputs, axis=1)
        elif code.CustomCode() == b"MaxPoolingWithArgmax2D":
            add("MaxPool", names, outputs, kernel_shape=[2, 2], strides=[2, 2])
        elif code.CustomCode() == b"MaxUnpooling2D":
            # MaxPool indices are already linear NCHW offsets. Disjoint 2x2
            # windows make scatter indices unique, including across channels.
            n, h, w, c = shape(outs[0])
            flat = constant(f"flat{index}", np.array([-1], np.int64))
            dims = constant(f"shape{index}", np.array([n, c, h, w], np.int64))
            size = constant(f"size{index}", np.array([n * c * h * w], np.int64))
            add("ConstantOfShape", [size], [f"zero{index}"])
            add("Reshape", [names[0], flat], [f"values{index}"])
            add("Reshape", [names[1], flat], [f"indices{index}"])
            add(
                "ScatterElements",
                [f"zero{index}", f"indices{index}", f"values{index}"],
                [f"scatter{index}"],
            )
            add("Reshape", [f"scatter{index}", dims], outputs)
        elif code.CustomCode() == b"Convolution2DTransposeBias":
            weights = weight(ins[1])
            kernel = constant(names[1], weights.transpose(3, 0, 1, 2))
            convolution_output = outputs
            if weights.shape[1:3] != (2, 2):
                convolution_output = [f"deconv{index}"]
            add(
                "ConvTranspose",
                [names[0], kernel, constant(names[2], weight(ins[2]))],
                convolution_output,
                strides=[2, 2],
            )
            if convolution_output != outputs:
                # SAME_UPPER trims only the last row/column for the 3x3 kernels.
                # Explicit slicing permits the symmetric CUDA convolution kernel.
                starts = constant(f"start{index}", np.array([0, 0], np.int64))
                ends = constant(f"end{index}", np.array(shape(outs[0])[1:3], np.int64))
                axes = constant(f"axes{index}", np.array([2, 3], np.int64))
                add("Slice", [convolution_output[0], starts, ends, axes], outputs)
        else:
            raise ValueError(f"Unsupported operator {index}: {kind} {code.CustomCode()}.")

    add("Transpose", [f"t{graph.Outputs(0)}"], ["logits"], perm=[0, 2, 3, 1])
    net = helper.make_graph(
        nodes,
        "MediaPipe HairSegmenter 512",
        [helper.make_tensor_value_info("rgba", TensorProto.FLOAT, [1, 512, 512, 4])],
        [helper.make_tensor_value_info("logits", TensorProto.FLOAT, [1, 512, 512, 2])],
        initializers,
    )
    converted = helper.make_model(net, opset_imports=[helper.make_opsetid("", 17)], ir_version=8)
    onnx.checker.check_model(converted)
    onnx.save(converted, destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    convert(args.source, args.destination)
