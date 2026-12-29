#!/usr/bin/env python3
"""Compare Multi-Core Layer-Fused vs Layer-by-Layer on MobileBERT blocks in Stream."""
import json
import sys
from pathlib import Path

sys.path.insert(0, "/home/zj/Apps/stream")

from xdsl.dialects.builtin import bf16
from xdsl.ir.affine import AffineMap
from stream.api import SolveOptions, evaluate_mapping
from stream.workload.models import AttentionConfig, build_attention_block
from stream.workload.node import InEdge, OutEdge
from stream.workload.tensor import Tensor
from stream.workload.workload import ComputationNode, Workload


def build_mobilebert_block(seq=128, heads=4, d_head=32, d_ff=512):
    """MobileBERT-like Transformer block: MHA + FFN (d_model -> d_ff -> d_model)."""
    attn = build_attention_block(AttentionConfig(batch=1, heads=heads, seq=seq, d_head=d_head, dtype=bf16))
    dm = heads * d_head
    nodes = [n for n in attn.nodes if not isinstance(n, OutEdge)]
    y_attn = next(n.output for n in nodes if isinstance(n, ComputationNode) and n.name == "out_proj")

    w1 = Tensor.create("W_ff1", bf16, (dm, d_ff))
    h1 = Tensor.create("h_ff1", bf16, (1, seq, d_ff))
    mm_maps = (
        AffineMap.from_callable(lambda b_, s_, o, k: (b_, s_, k)),
        AffineMap.from_callable(lambda b_, s_, o, k: (k, o)),
        AffineMap.from_callable(lambda b_, s_, o, k: (b_, s_, o)),
    )
    nodes.append(InEdge(name="W_ff1", outputs=(w1,), parameter=True))
    nodes.append(ComputationNode(type="MatMul", name="ffn1", inputs=(y_attn, w1), outputs=(h1,), operand_mapping=mm_maps))

    h1_act = Tensor.create("h_ff1_relu", bf16, (1, seq, d_ff))
    id3 = AffineMap.identity(3)
    nodes.append(ComputationNode(type="Relu", name="ffn_relu", inputs=(h1,), outputs=(h1_act,), operand_mapping=(id3, id3)))

    w2 = Tensor.create("W_ff2", bf16, (d_ff, dm))
    y_out = Tensor.create("y_out", bf16, (1, seq, dm))
    nodes.append(InEdge(name="W_ff2", outputs=(w2,), parameter=True))
    nodes.append(ComputationNode(type="MatMul", name="ffn2", inputs=(h1_act, w2), outputs=(y_out,), operand_mapping=mm_maps))
    nodes.append(OutEdge(name="y_out", inputs=(y_out,)))
    return Workload(nodes)


def extract_metrics(est):
    ctx = est.context
    # Inspect group-level memory / energy if present
    mem_by_group = ctx.get("group_memory_accesses", None)
    offchip_bits = 0.0
    total_energy = 0.0
    if isinstance(mem_by_group, dict):
        for g_mem in mem_by_group.values():
            if hasattr(g_mem, "offchip_bits"):
                offchip_bits += float(g_mem.offchip_bits)
            if hasattr(g_mem, "total_energy"):
                total_energy += float(g_mem.total_energy)
    # Also inspect allocation.solution if available
    alloc = ctx.get("allocation", None)
    last_sol_attrs = {}
    if alloc is not None and hasattr(alloc, "solution"):
        sol = alloc.solution
        last_sol_attrs = {
            "latency_total": float(sol.latency.total) if hasattr(sol, "latency") else None,
            "energy_total": float(sol.energy.total) if getattr(sol, "energy", None) is not None else None,
        }
    group_energies = ctx.get("group_energies", None)
    if isinstance(group_energies, dict):
        total_energy = sum(float(v) for v in group_energies.values())

    return {
        "total_cycles": float(est.cycles),
        "dispatch_cycles": float(est.dispatch_cycles),
        "group_cycles": [float(c) for c in est.group_cycles],
        "num_groups": len(est.group_cycles),
        "ctx_keys": sorted(list(ctx.keys())) if hasattr(ctx, "keys") else [],
        "total_energy": total_energy if total_energy > 0 else None,
        "offchip_bits": offchip_bits if offchip_bits > 0 else None,
        "last_sol_attrs": last_sol_attrs,
    }


def run_pair(name, workload, hw_path, out_root):
    node_names = [n.name for n in workload.get_computation_nodes()]
    print(f"\n================ {name} (nodes={len(node_names)}) ================")

    est_fused = evaluate_mapping(
        hw_path,
        workload,
        str(out_root / f"{name}_fused"),
        options=SolveOptions(backend="ortools_gscip", time_limit_s=60, artifacts=True),
    )
    m_fused = extract_metrics(est_fused)
    print(f"  [FUSED]          groups={m_fused['num_groups']} | cycles={m_fused['total_cycles']:>10,.1f} | group_cycles={m_fused['group_cycles']}")

    est_lbl = evaluate_mapping(
        hw_path,
        workload,
        str(out_root / f"{name}_layer_by_layer"),
        options=SolveOptions(
            backend="ortools_gscip",
            time_limit_s=60,
            artifacts=True,
            stage_options={"fusion_cut_points": node_names},
        ),
    )
    m_lbl = extract_metrics(est_lbl)
    print(f"  [LAYER-BY-LAYER] groups={m_lbl['num_groups']} | cycles={m_lbl['total_cycles']:>10,.1f} | group_cycles={m_lbl['group_cycles']}")
    speedup = m_lbl["total_cycles"] / m_fused["total_cycles"]
    print(f"  --> Latency ratio (LBL / Fused): {speedup:.2f}x  (Fused vs LBL: {(m_fused['total_cycles']/m_lbl['total_cycles'] - 1)*100:+.1f}%)")
    return {"name": name, "fused": m_fused, "layer_by_layer": m_lbl}


def main():
    hw = "/home/zj/Apps/stream/stream/inputs/examples/hardware/tpu_like_quad_core.yaml"
    out_root = Path("/home/zj/Apps/Da_thesis/experiments/stream_mobilebert")
    out_root.mkdir(parents=True, exist_ok=True)

    results = []
    # 1. MobileBERT Attention block (seq=128, heads=4, d_head=32, d_model=128)
    w_attn = build_attention_block(AttentionConfig(batch=1, heads=4, seq=128, d_head=32, dtype=bf16))
    results.append(run_pair("mobilebert_attn_s128_d128", w_attn, hw, out_root))

    # 2. MobileBERT Full block (MHA + FFN 128->512->128)
    w_full = build_mobilebert_block(seq=128, heads=4, d_head=32, d_ff=512)
    results.append(run_pair("mobilebert_full_s128_d128_ff512", w_full, hw, out_root))

    # 3. Larger Transformer / MobileBERT intra-bottleneck width (seq=128, heads=8, d_head=64, d_model=512, d_ff=2048)
    w_big = build_mobilebert_block(seq=128, heads=8, d_head=64, d_ff=2048)
    results.append(run_pair("mobilebert_large_s128_d512_ff2048", w_big, hw, out_root))

    (out_root / "results.json").write_text(json.dumps(results, indent=2))
    print(f"\nSaved results to {out_root / 'results.json'}")


if __name__ == "__main__":
    main()
