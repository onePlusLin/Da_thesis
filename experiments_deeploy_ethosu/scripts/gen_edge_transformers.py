#!/usr/bin/env python3
"""
Parameterized INT8 Edge Transformer ONNX Generator for Deeploy + Siracusa (+N-Eureka).
Matches the exact Deeploy QuantLib INT8 ONNX schema (MatMul+Add+RequantShift, iSoftmax,
Add+RequantShift, Reshape, Transpose, Concat KV-Cache) with zero external downloads.

Generates 3 representative >2 MiB (L3-spilling) edge Transformer models:
  1. KWT-2 (Audio Keyword Transformer): 12L Encoder, S=98, d=128, h=2, d_ff=512 (~2.25 MiB)
  2. Mini-ViT (Vision Transformer):      4L Encoder, S=64, d=256, h=4, d_ff=1024 (~3.00 MiB)
  3. TinyStories-Llama-4L (NLP Decode):  4L Decoder (KV-Cache), S_cur=1, S_kv=32, d=256, h=4, d_ff=768 (~3.00 MiB)
"""

import os
import numpy as np
import onnx
from onnx import helper, TensorProto, numpy_helper


def _tensor_attr(name, val, shape=None):
    arr = np.array(val, dtype=np.float32)
    if shape is not None:
        arr = arr.reshape(shape)
    return helper.make_attribute(name, numpy_helper.from_array(arr))


def make_rqs_node(inp, out, shape, prefix, inits, vinfos, mul_val=32, add_val=0, div_val=65536.0, signed=1.0):
    mul_name = f"{prefix}.mul"
    add_name = f"{prefix}.add"
    inits.append(numpy_helper.from_array(np.array(mul_val, dtype=np.float32), name=mul_name))
    inits.append(numpy_helper.from_array(np.array(add_val, dtype=np.float32), name=add_name))
    vinfos.append(helper.make_tensor_value_info(out, TensorProto.FLOAT, shape))
    node = helper.make_node(
        "RequantShift",
        inputs=[inp, mul_name, add_name],
        outputs=[out],
        name=f"{prefix}_rqs",
    )
    node.attribute.extend([
        _tensor_attr("div", div_val, shape=()),
        _tensor_attr("n_levels_out", [256.0]),
        _tensor_attr("signed", [signed]),
    ])
    return node


def make_isoftmax_node(inp, out, shape, prefix, vinfos):
    vinfos.append(helper.make_tensor_value_info(out, TensorProto.FLOAT, shape))
    node = helper.make_node(
        "iSoftmax",
        inputs=[inp],
        outputs=[out],
        name=f"{prefix}_isoftmax",
    )
    node.attribute.extend([
        _tensor_attr("coeffA", [1.0]),
        _tensor_attr("coeffB", [173.0]),
        _tensor_attr("coeffC", [15599.0]),
        _tensor_attr("log2", [127.0]),
        _tensor_attr("n_levels", [256.0]),
    ])
    return node


def make_linear_rqs(inp, out, seq_len, in_dim, out_dim, prefix, nodes, inits, vinfos, rng, signed=1.0):
    w_name = f"{prefix}.weight"
    b_name = f"{prefix}.bias"
    w = rng.integers(-32, 32, size=(in_dim, out_dim)).astype(np.float32)
    b = rng.integers(-64, 64, size=(out_dim,)).astype(np.float32)
    inits.append(numpy_helper.from_array(w, name=w_name))
    inits.append(numpy_helper.from_array(b, name=b_name))

    out_shape = [1, seq_len, out_dim]
    mm_out = f"{prefix}_mm"
    add_out = f"{prefix}_add"
    vinfos.append(helper.make_tensor_value_info(mm_out, TensorProto.FLOAT, out_shape))
    vinfos.append(helper.make_tensor_value_info(add_out, TensorProto.FLOAT, out_shape))
    nodes.append(helper.make_node("MatMul", inputs=[inp, w_name], outputs=[mm_out], name=f"{prefix}_mm"))
    nodes.append(helper.make_node("Add", inputs=[b_name, mm_out], outputs=[add_out], name=f"{prefix}_add"))
    nodes.append(make_rqs_node(add_out, out, out_shape, prefix, inits, vinfos, mul_val=32, add_val=0, signed=signed))


def make_reshape(inp, out, shape, prefix, nodes, inits, vinfos):
    s_name = f"{prefix}.shape"
    inits.append(numpy_helper.from_array(np.array(shape, dtype=np.int64), name=s_name))
    vinfos.append(helper.make_tensor_value_info(out, TensorProto.FLOAT, shape))
    nodes.append(helper.make_node("Reshape", inputs=[inp, s_name], outputs=[out], name=f"{prefix}_reshape"))


def make_transpose(inp, out, out_shape, perm, prefix, nodes, vinfos):
    vinfos.append(helper.make_tensor_value_info(out, TensorProto.FLOAT, out_shape))
    nodes.append(helper.make_node("Transpose", inputs=[inp], outputs=[out], perm=perm, name=prefix))


def make_residual_add_rqs(a, b, out, shape, prefix, nodes, inits, vinfos):
    a_rq = f"{prefix}_a_rq"
    b_rq = f"{prefix}_b_rq"
    sum_out = f"{prefix}_sum"
    nodes.append(make_rqs_node(a, a_rq, shape, f"{prefix}_ra", inits, vinfos, mul_val=32768, signed=1.0))
    nodes.append(make_rqs_node(b, b_rq, shape, f"{prefix}_rb", inits, vinfos, mul_val=32768, signed=1.0))
    vinfos.append(helper.make_tensor_value_info(sum_out, TensorProto.FLOAT, shape))
    nodes.append(helper.make_node("Add", inputs=[a_rq, b_rq], outputs=[sum_out], name=f"{prefix}_add"))
    nodes.append(make_rqs_node(sum_out, out, shape, f"{prefix}_ro", inits, vinfos, mul_val=32768, signed=1.0))


def build_encoder_model(name, out_dir, num_layers, seq_len, d_model, n_heads, d_ff, seed=42):
    os.makedirs(out_dir, exist_ok=True)
    rng = np.random.default_rng(seed)
    d_head = d_model // n_heads
    nodes, inits, vinfos = [], [], []

    cur = "input"
    for L in range(num_layers):
        p = f"L{L}"
        q_lin, k_lin, v_lin = f"{p}_q_lin", f"{p}_k_lin", f"{p}_v_lin"
        make_linear_rqs(cur, k_lin, seq_len, d_model, d_model, f"{p}_k", nodes, inits, vinfos, rng, signed=1.0)
        k_4d, k_t = f"{p}_k_4d", f"{p}_k_t"
        make_reshape(k_lin, k_4d, [1, seq_len, n_heads, d_head], f"{p}_k_rs", nodes, inits, vinfos)
        make_transpose(k_4d, k_t, [1, n_heads, d_head, seq_len], [0, 2, 3, 1], f"{p}_k_tr", nodes, vinfos)

        make_linear_rqs(cur, q_lin, seq_len, d_model, d_model, f"{p}_q", nodes, inits, vinfos, rng, signed=1.0)
        q_4d, q_t = f"{p}_q_4d", f"{p}_q_t"
        make_reshape(q_lin, q_4d, [1, seq_len, n_heads, d_head], f"{p}_q_rs", nodes, inits, vinfos)
        make_transpose(q_4d, q_t, [1, n_heads, seq_len, d_head], [0, 2, 1, 3], f"{p}_q_tr", nodes, vinfos)

        qk, qk_rq, attn = f"{p}_qk", f"{p}_qk_rq", f"{p}_attn"
        attn_shape = [1, n_heads, seq_len, seq_len]
        vinfos.append(helper.make_tensor_value_info(qk, TensorProto.FLOAT, attn_shape))
        nodes.append(helper.make_node("MatMul", inputs=[q_t, k_t], outputs=[qk], name=f"{p}_qk_mm"))
        nodes.append(make_rqs_node(qk, qk_rq, attn_shape, f"{p}_qk", inits, vinfos, mul_val=32, signed=1.0))
        nodes.append(make_isoftmax_node(qk_rq, attn, attn_shape, f"{p}_sm", vinfos))

        make_linear_rqs(cur, v_lin, seq_len, d_model, d_model, f"{p}_v", nodes, inits, vinfos, rng, signed=1.0)
        v_4d, v_t = f"{p}_v_4d", f"{p}_v_t"
        make_reshape(v_lin, v_4d, [1, seq_len, n_heads, d_head], f"{p}_v_rs", nodes, inits, vinfos)
        make_transpose(v_4d, v_t, [1, n_heads, seq_len, d_head], [0, 2, 1, 3], f"{p}_v_tr", nodes, vinfos)

        av, av_rq, av_t, av_3d = f"{p}_av", f"{p}_av_rq", f"{p}_av_t", f"{p}_av_3d"
        av_shape = [1, n_heads, seq_len, d_head]
        vinfos.append(helper.make_tensor_value_info(av, TensorProto.FLOAT, av_shape))
        nodes.append(helper.make_node("MatMul", inputs=[attn, v_t], outputs=[av], name=f"{p}_av_mm"))
        nodes.append(make_rqs_node(av, av_rq, av_shape, f"{p}_av", inits, vinfos, mul_val=32, signed=1.0))
        make_transpose(av_rq, av_t, [1, seq_len, n_heads, d_head], [0, 2, 1, 3], f"{p}_av_tr", nodes, vinfos)
        make_reshape(av_t, av_3d, [1, seq_len, d_model], f"{p}_av_rs", nodes, inits, vinfos)

        proj_out = f"{p}_proj"
        make_linear_rqs(av_3d, proj_out, seq_len, d_model, d_model, f"{p}_out", nodes, inits, vinfos, rng, signed=1.0)

        res1 = f"{p}_res1"
        make_residual_add_rqs(cur, proj_out, res1, [1, seq_len, d_model], f"{p}_res1", nodes, inits, vinfos)

        ff1, ff2 = f"{p}_ff1", f"{p}_ff2"
        make_linear_rqs(res1, ff1, seq_len, d_model, d_ff, f"{p}_ff1", nodes, inits, vinfos, rng, signed=0.0)
        make_linear_rqs(ff1, ff2, seq_len, d_ff, d_model, f"{p}_ff2", nodes, inits, vinfos, rng, signed=1.0)

        nxt = "output" if L == num_layers - 1 else f"{p}_res2"
        make_residual_add_rqs(res1, ff2, nxt, [1, seq_len, d_model], f"{p}_res2", nodes, inits, vinfos)
        cur = nxt

    inp_vi = helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, seq_len, d_model])
    out_vi = helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, seq_len, d_model])
    vinfos = [v for v in vinfos if v.name != "output"]
    graph = helper.make_graph(nodes, name, [inp_vi], [out_vi], initializer=inits, value_info=vinfos)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 10)])
    onnx.save(model, os.path.join(out_dir, "network.onnx"))

    x = rng.integers(-64, 64, size=(1, seq_len, d_model)).astype(np.int64)
    y = np.zeros((1, seq_len, d_model), dtype=np.int64)
    np.savez(os.path.join(out_dir, "inputs.npz"), input=x)
    np.savez(os.path.join(out_dir, "outputs.npz"), output=y)

    w_bytes = num_layers * (4 * d_model * d_model + 2 * d_model * d_ff)
    print(f"[GEN] {name:<22} | {num_layers}L S={seq_len} d={d_model} h={n_heads} d_ff={d_ff} | INT8 weights={w_bytes/1048576:.2f} MiB | nodes={len(nodes)} -> {out_dir}")


def build_decoder_kvcache_model(name, out_dir, num_layers, kv_len, d_model, n_heads, d_ff, seed=123):
    """Autoregressive Decoder (S_cur=1) with KV-Cache Concat per layer (like TinyStories-Llama)."""
    os.makedirs(out_dir, exist_ok=True)
    rng = np.random.default_rng(seed)
    d_head = d_model // n_heads
    nodes, inits, vinfos = [], [], []
    graph_inputs = [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 1, d_model])]
    graph_outputs = []
    npz_inputs = {"input": rng.integers(-64, 64, size=(1, 1, d_model)).astype(np.int64)}
    npz_outputs = {}

    cur = "input"
    tot_len = kv_len + 1
    for L in range(num_layers):
        p = f"L{L}"
        k_cache_in = f"k_cache_{L}"
        v_cache_in = f"v_cache_{L}"
        graph_inputs.append(helper.make_tensor_value_info(k_cache_in, TensorProto.FLOAT, [1, n_heads, kv_len, d_head]))
        graph_inputs.append(helper.make_tensor_value_info(v_cache_in, TensorProto.FLOAT, [1, n_heads, kv_len, d_head]))
        npz_inputs[k_cache_in] = rng.integers(-64, 64, size=(1, n_heads, kv_len, d_head)).astype(np.int64)
        npz_inputs[v_cache_in] = rng.integers(-64, 64, size=(1, n_heads, kv_len, d_head)).astype(np.int64)

        q_lin, k_lin, v_lin = f"{p}_q_lin", f"{p}_k_lin", f"{p}_v_lin"
        make_linear_rqs(cur, k_lin, 1, d_model, d_model, f"{p}_k", nodes, inits, vinfos, rng, signed=1.0)
        k_4d, k_new = f"{p}_k_4d", f"{p}_k_new"
        make_reshape(k_lin, k_4d, [1, 1, n_heads, d_head], f"{p}_k_rs", nodes, inits, vinfos)
        make_transpose(k_4d, k_new, [1, n_heads, 1, d_head], [0, 2, 1, 3], f"{p}_k_tr", nodes, vinfos)

        k_cat, k_t = f"{p}_k_cat", f"{p}_k_t"
        vinfos.append(helper.make_tensor_value_info(k_cat, TensorProto.FLOAT, [1, n_heads, tot_len, d_head]))
        nodes.append(helper.make_node("Concat", inputs=[k_cache_in, k_new], outputs=[k_cat], axis=2, name=f"{p}_k_cat"))
        make_transpose(k_cat, k_t, [1, n_heads, d_head, tot_len], [0, 1, 3, 2], f"{p}_kt_tr", nodes, vinfos)

        make_linear_rqs(cur, q_lin, 1, d_model, d_model, f"{p}_q", nodes, inits, vinfos, rng, signed=1.0)
        q_4d, q_t = f"{p}_q_4d", f"{p}_q_t"
        make_reshape(q_lin, q_4d, [1, 1, n_heads, d_head], f"{p}_q_rs", nodes, inits, vinfos)
        make_transpose(q_4d, q_t, [1, n_heads, 1, d_head], [0, 2, 1, 3], f"{p}_q_tr", nodes, vinfos)

        qk, qk_rq, attn = f"{p}_qk", f"{p}_qk_rq", f"{p}_attn"
        attn_shape = [1, n_heads, 1, tot_len]
        vinfos.append(helper.make_tensor_value_info(qk, TensorProto.FLOAT, attn_shape))
        nodes.append(helper.make_node("MatMul", inputs=[q_t, k_t], outputs=[qk], name=f"{p}_qk_mm"))
        nodes.append(make_rqs_node(qk, qk_rq, attn_shape, f"{p}_qk", inits, vinfos, mul_val=32, signed=1.0))
        nodes.append(make_isoftmax_node(qk_rq, attn, attn_shape, f"{p}_sm", vinfos))

        make_linear_rqs(cur, v_lin, 1, d_model, d_model, f"{p}_v", nodes, inits, vinfos, rng, signed=1.0)
        v_4d, v_new, v_cat = f"{p}_v_4d", f"{p}_v_new", f"{p}_v_cat"
        make_reshape(v_lin, v_4d, [1, 1, n_heads, d_head], f"{p}_v_rs", nodes, inits, vinfos)
        make_transpose(v_4d, v_new, [1, n_heads, 1, d_head], [0, 2, 1, 3], f"{p}_v_tr", nodes, vinfos)
        vinfos.append(helper.make_tensor_value_info(v_cat, TensorProto.FLOAT, [1, n_heads, tot_len, d_head]))
        nodes.append(helper.make_node("Concat", inputs=[v_cache_in, v_new], outputs=[v_cat], axis=2, name=f"{p}_v_cat"))

        av, av_rq, av_t, av_3d = f"{p}_av", f"{p}_av_rq", f"{p}_av_t", f"{p}_av_3d"
        av_shape = [1, n_heads, 1, d_head]
        vinfos.append(helper.make_tensor_value_info(av, TensorProto.FLOAT, av_shape))
        nodes.append(helper.make_node("MatMul", inputs=[attn, v_cat], outputs=[av], name=f"{p}_av_mm"))
        nodes.append(make_rqs_node(av, av_rq, av_shape, f"{p}_av", inits, vinfos, mul_val=32, signed=1.0))
        make_transpose(av_rq, av_t, [1, 1, n_heads, d_head], [0, 2, 1, 3], f"{p}_av_tr", nodes, vinfos)
        make_reshape(av_t, av_3d, [1, 1, d_model], f"{p}_av_rs", nodes, inits, vinfos)

        proj_out = f"{p}_proj"
        make_linear_rqs(av_3d, proj_out, 1, d_model, d_model, f"{p}_out", nodes, inits, vinfos, rng, signed=1.0)

        res1 = f"{p}_res1"
        make_residual_add_rqs(cur, proj_out, res1, [1, 1, d_model], f"{p}_res1", nodes, inits, vinfos)

        ff1, ff2 = f"{p}_ff1", f"{p}_ff2"
        make_linear_rqs(res1, ff1, 1, d_model, d_ff, f"{p}_ff1", nodes, inits, vinfos, rng, signed=0.0)
        make_linear_rqs(ff1, ff2, 1, d_ff, d_model, f"{p}_ff2", nodes, inits, vinfos, rng, signed=1.0)

        nxt = "output" if L == num_layers - 1 else f"{p}_res2"
        make_residual_add_rqs(res1, ff2, nxt, [1, 1, d_model], f"{p}_res2", nodes, inits, vinfos)
        cur = nxt

    graph_outputs.append(helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 1, d_model]))
    npz_outputs["output"] = np.zeros((1, 1, d_model), dtype=np.int64)
    vinfos = [v for v in vinfos if v.name != "output"]

    graph = helper.make_graph(nodes, name, graph_inputs, graph_outputs, initializer=inits, value_info=vinfos)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 10)])
    onnx.save(model, os.path.join(out_dir, "network.onnx"))
    np.savez(os.path.join(out_dir, "inputs.npz"), **npz_inputs)
    np.savez(os.path.join(out_dir, "outputs.npz"), **npz_outputs)

    w_bytes = num_layers * (4 * d_model * d_model + 2 * d_model * d_ff)
    print(f"[GEN] {name:<22} | {num_layers}L AR S_cur=1 KV={kv_len} d={d_model} h={n_heads} d_ff={d_ff} | INT8 weights={w_bytes/1048576:.2f} MiB | nodes={len(nodes)} -> {out_dir}")


if __name__ == "__main__":
    base = "/tmp/custom_models"
    # 1. KWT-2 (Audio Keyword Transformer: 12 layers, S=98 frames, d=128, h=2, d_ff=512 -> 2.25 MiB)
    build_encoder_model("KWT2_Audio", os.path.join(base, "KWT2_Audio"),
                        num_layers=12, seq_len=98, d_model=128, n_heads=2, d_ff=512, seed=42)
    # 2. Mini-ViT (Vision Transformer: 4 layers, S=64 patches, d=256, h=4, d_ff=1024 -> 3.00 MiB)
    build_encoder_model("MiniViT_Vision", os.path.join(base, "MiniViT_Vision"),
                        num_layers=4, seq_len=64, d_model=256, n_heads=4, d_ff=1024, seed=43)
    # 3. TinyStories-Llama-4L (NLP Autoregressive Decode: 4 layers, S_cur=1, KV=32, d=256, h=4, d_ff=1024 -> 3.00 MiB)
    build_decoder_kvcache_model("TinyStories_4L_AR32", os.path.join(base, "TinyStories_4L_AR32"),
                                num_layers=4, kv_len=32, d_model=256, n_heads=4, d_ff=1024, seed=44)
