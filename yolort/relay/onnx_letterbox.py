"""Wrap an exported NCHW detector with ONNX image resizing and box rescaling."""

from onnx import helper, TensorProto


def add_letterbox(model, transform, input_names, output_names):
    """Expose one CHW input and one unpadded detection triple per image."""
    graph = model.graph
    batch_name = graph.input[0].name
    scores, labels, boxes = (v.name for v in graph.output)
    del graph.input[:]
    del graph.output[:]
    nodes = []

    def node(op, *args, output=None, **attrs):
        name = output or f"letterbox_{len(nodes)}"
        nodes.append(helper.make_node(op, args, [name], **attrs))
        return name

    def as_float(value):
        return node("Cast", value, to=TensorProto.FLOAT)

    def as_int(value):
        return node("Cast", value, to=TensorProto.INT64)

    zero = node("Constant", value_ints=[0])
    axes = node("Constant", value_ints=[2, 3])
    stride = node("Constant", value_int=transform.size_divisible)
    short = node("Constant", value_float=float(transform.min_size))
    long = node("Constant", value_float=float(transform.max_size))
    fill = node("Constant", value_float=transform.fill_color)
    sizes, resized = [], []
    for name in input_names:
        graph.input.append(
            helper.make_tensor_value_info(name, TensorProto.FLOAT, [3, f"{name}_height", f"{name}_width"])
        )
        hw = as_float(node("Shape", name, start=1))
        sizes.append(hw)
        scale = node(
            "Min", node("Div", short, node("ReduceMin", hw)), node("Div", long, node("ReduceMax", hw))
        )
        # F.interpolate multiplies the Python scale factor in double precision
        # and floors the result before recomputing the actual resize ratio.
        hw_double = node("Cast", hw, to=TensorProto.DOUBLE)
        scale_double = node("Cast", scale, to=TensorProto.DOUBLE)
        resized.append(as_int(node("Mul", hw_double, scale_double)))

    if transform.fixed_shape is None:
        largest = node("Max", *resized)
        extra = node("Constant", value_int=transform.size_divisible - 1)
        canvas = node("Mul", node("Div", node("Add", largest, extra), stride), stride)
    else:
        canvas = node("Constant", value_ints=list(transform.fixed_shape))

    two = node("Constant", value_int=2)
    batch, offsets = [], []
    for name, hw in zip(input_names, resized, strict=True):
        image = node("Unsqueeze", name, zero)
        image = node("Resize", image, "", "", hw, axes=[2, 3], mode="linear")
        padding = node("Sub", canvas, hw)
        offset = node("Div", padding, two)
        offsets.append(offset)
        pads = node("Concat", offset, node("Sub", padding, offset), axis=0)
        batch.append(node("Pad", image, pads, fill, axes))
    node("Concat", *batch, axis=0, output=batch_name)

    # Run the detector once on the common canvas, then remove padded
    # detections and map each image's coordinates back to its original size.
    nodes.extend(graph.node)
    xyxy = node("Constant", value_ints=[1, 0, 1, 0])
    for i, (original, hw, offset) in enumerate(zip(sizes, resized, offsets, strict=True)):
        index = node("Constant", value_int=i)
        image_scores, image_labels, image_boxes = [
            node("Gather", value, index) for value in (scores, labels, boxes)
        ]
        valid = node("GreaterOrEqual", image_labels, zero)
        score, label, box = output_names[3 * i : 3 * i + 3]
        node("Compress", image_scores, valid, axis=0, output=score)
        node("Compress", image_labels, valid, axis=0, output=label)
        kept = node("Compress", image_boxes, valid, axis=0)
        shift = node("Gather", as_float(offset), xyxy)
        ratio = node("Gather", node("Div", original, as_float(hw)), xyxy)
        node("Mul", node("Sub", kept, shift), ratio, output=box)
        count = f"num_objects_{i}"
        graph.output.extend(
            [
                helper.make_tensor_value_info(score, TensorProto.FLOAT, [count]),
                helper.make_tensor_value_info(label, TensorProto.INT64, [count]),
                helper.make_tensor_value_info(box, TensorProto.FLOAT, [count, 4]),
            ]
        )

    del graph.node[:]
    graph.node.extend(nodes)
    return model
