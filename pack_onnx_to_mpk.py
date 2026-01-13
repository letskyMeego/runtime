import struct
import onnx
import numpy as np
from onnx import numpy_helper

MAGIC = b"MPK1"
DTYPE_F32 = 1
OP_GEMM = 1
OP_RELU = 2
OP_SOFTMAX = 3

def le_u32(x): return struct.pack("<I", x)
def le_f32(x): return struct.pack("<f", float(x))
def le_u8(x):  return struct.pack("<B", x)

def get_attr(node, name, default=None):
    for a in node.attribute:
        if a.name == name:
            if a.type == onnx.AttributeProto.INT:
                return int(a.i)
            if a.type == onnx.AttributeProto.FLOAT:
                return float(a.f)
    return default

def main():
    m = onnx.load("tiny_mlp.onnx")
    m = onnx.shape_inference.infer_shapes(m)
    g = m.graph

    init_map = {t.name: t for t in g.initializer}

    shape = {}
    def add_shape_from_vi(vi):
        tt = vi.type.tensor_type
        if not tt.HasField("shape"):
            return
        dims = []
        for d in tt.shape.dim:
            if d.HasField("dim_value"):
                dims.append(int(d.dim_value))
            else:
                dims.append(-1)
        shape[vi.name] = dims

    for vi in list(g.input) + list(g.value_info) + list(g.output):
        add_shape_from_vi(vi)

    for name, t in init_map.items():
        shape[name] = list(t.dims)

    tensor_index = {}
    tensor_names = []

    def reg(name):
        if name not in tensor_index:
            tensor_index[name] = len(tensor_names)
            tensor_names.append(name)
        return tensor_index[name]

    graph_inputs = []
    for i in g.input:
        if i.name in init_map:
            continue
        graph_inputs.append(i.name)
        reg(i.name)

    for name in init_map.keys():
        reg(name)

    nodes = []
    for node in g.node:
        for x in node.input:
            if x != "":
                reg(x)
        for y in node.output:
            reg(y)
        nodes.append(node)

    graph_outputs = [o.name for o in g.output]
    for o in graph_outputs:
        reg(o)

    str_off = {}
    str_blob = b""
    for name in tensor_names:
        str_off[name] = len(str_blob)
        str_blob += name.encode("utf-8") + b"\x00"

    weights = b""
    tensor_desc = []
    for name in tensor_names:
        is_init = 1 if name in init_map else 0
        dims = shape.get(name, None)
        rank = len(dims)
        d0 = dims[0] if rank > 0 else 1
        d1 = dims[1] if rank > 1 else 1

        data_off = 0
        data_bytes = 0
        if is_init:
            arr = numpy_helper.to_array(init_map[name])
            if arr.dtype != np.float32:
                arr = arr.astype(np.float32)
            raw = arr.tobytes(order="C")
            data_off = len(weights)
            data_bytes = len(raw)
            weights += raw

        tensor_desc.append((name, rank, d0, d1, is_init, data_off, data_bytes))

    node_blob = b""
    for node in nodes:
        if node.op_type == "Gemm":
            op = OP_GEMM
            alpha = get_attr(node, "alpha", 1.0)
            beta  = get_attr(node, "beta", 1.0)
            transA = get_attr(node, "transA", 0)
            transB = get_attr(node, "transB", 0)
            axis = 0
        elif node.op_type == "Relu":
            op = OP_RELU
            alpha = 0.0; beta = 0.0; transA = 0; transB = 0; axis = 0
        elif node.op_type == "Softmax":
            op = OP_SOFTMAX
            axis = get_attr(node, "axis", 1)
            alpha = 0.0; beta = 0.0; transA = 0; transB = 0

        ins = [tensor_index[x] for x in node.input if x != ""]
        outs = [tensor_index[y] for y in node.output]

        if len(ins) > 3 or len(outs) != 1:
            raise RuntimeError(f"bad io arity for {node.op_type}")

        while len(ins) < 3:
            ins.append(0xFFFFFFFF)

        node_blob += le_u8(op)
        node_blob += le_u8(len([x for x in node.input if x != ""]))
        node_blob += le_u8(1)
        node_blob += le_u8(0)
        node_blob += le_u32(ins[0]) + le_u32(ins[1]) + le_u32(ins[2])
        node_blob += le_u32(outs[0])
        node_blob += le_f32(alpha) + le_f32(beta)
        node_blob += le_u8(transA) + le_u8(transB) + le_u8(axis) + le_u8(0)

    num_tensors = len(tensor_names)
    num_nodes = len(nodes)
    num_inputs = len(graph_inputs)
    num_outputs = len(graph_outputs)

    out = b""
    out += MAGIC
    out += le_u32(1)
    out += le_u32(num_tensors)
    out += le_u32(num_nodes)
    out += le_u32(num_inputs)
    out += le_u32(num_outputs)
    out += le_u32(len(str_blob))
    out += le_u32(len(weights))

    for name in graph_inputs:
        out += le_u32(tensor_index[name])
    for name in graph_outputs:
        out += le_u32(tensor_index[name])

    for (name, rank, d0, d1, is_init, data_off, data_bytes) in tensor_desc:
        out += le_u32(str_off[name])
        out += le_u8(DTYPE_F32)
        out += le_u8(rank)
        out += le_u8(0) + le_u8(0)
        out += le_u32(d0) + le_u32(d1)
        out += le_u32(data_off) + le_u32(data_bytes)
        out += le_u8(is_init) + le_u8(0) + le_u8(0) + le_u8(0)

    out += node_blob
    out += str_blob
    out += weights

    with open("model.mpk", "wb") as f:
        f.write(out)

    print("Create my model, Tensors:", num_tensors, "Nodes:", num_nodes)

if __name__ == "__main__":
    main()