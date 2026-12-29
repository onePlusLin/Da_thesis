#!/usr/bin/env python3
"""Sweep per-core SRAM capacity (2MB -> 256KB -> 128KB -> 64KB) on MobileBERT blocks in Stream."""
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, "/home/zj/Apps/stream")

from stream.api import SolveOptions, evaluate_mapping
from run_stream_mobilebert import build_mobilebert_block

SRC_HW_DIR = Path("/home/zj/Apps/stream/stream/inputs/examples/hardware")
OUT_ROOT = Path("/home/zj/Apps/Da_thesis/experiments/stream_mobilebert/sram_sweep")


def make_hw_yaml(sram_kb: int) -> Path:
    hw_dir = OUT_ROOT / f"hw_{sram_kb}KB"
    cores_dir = hw_dir / "cores"
    cores_dir.mkdir(parents=True, exist_ok=True)
    for fname in ("pooling.yaml", "simd.yaml"):
        shutil.copy2(SRC_HW_DIR / "cores" / fname, cores_dir / fname)

    # Copy tpu_like.yaml and scale sram_2MB size (keeping name sram_2MB so top-level refs stay intact)
    core_txt = (SRC_HW_DIR / "cores" / "tpu_like.yaml").read_text()
    new_bits = sram_kb * 1024 * 8
    assert "size: 16777216" in core_txt
    core_txt = core_txt.replace("size: 16777216", f"size: {new_bits}")
    (cores_dir / "tpu_like.yaml").write_text(core_txt)

    top_txt = (SRC_HW_DIR / "tpu_like_quad_core.yaml").read_text()
    top_txt = top_txt.replace("name: tpu_like_quad_core", f"name: tpu_like_quad_core_{sram_kb}KB")
    top_path = hw_dir / f"tpu_like_quad_core_{sram_kb}KB.yaml"
    top_path.write_text(top_txt)
    return top_path


def run_case(model_name, workload, sram_kb):
    hw_path = make_hw_yaml(sram_kb)
    node_names = [n.name for n in workload.get_computation_nodes()]
    row = {"model": model_name, "sram_per_core_kb": sram_kb, "total_sram_kb": sram_kb * 4}

    for mode, stage_opts in [("fused", {}), ("layer_by_layer", {"fusion_cut_points": node_names})]:
        out_dir = OUT_ROOT / f"{model_name}_{sram_kb}KB_{mode}"
        try:
            est = evaluate_mapping(
                str(hw_path),
                workload,
                str(out_dir),
                options=SolveOptions(backend="ortools_gscip", time_limit_s=60, artifacts=False, stage_options=stage_opts),
            )
            row[mode] = {
                "status": "OK",
                "total_cycles": float(est.cycles),
                "num_groups": len(est.group_cycles),
                "group_cycles": [float(c) for c in est.group_cycles],
            }
        except Exception as e:
            row[mode] = {"status": "FAILED", "error": str(e)[:200]}

    f_s = f"{row['fused']['total_cycles']:>10,.0f}" if row["fused"]["status"] == "OK" else f"FAIL({row['fused']['error'][:40]})"
    l_s = f"{row['layer_by_layer']['total_cycles']:>10,.0f}" if row["layer_by_layer"]["status"] == "OK" else f"FAIL({row['layer_by_layer']['error'][:40]})"
    ratio = ""
    if row["fused"]["status"] == "OK" and row["layer_by_layer"]["status"] == "OK":
        r = row["layer_by_layer"]["total_cycles"] / row["fused"]["total_cycles"]
        ratio = f" | LBL/Fused = {r:.2f}x"
    print(f"  {model_name:24s} | SRAM={sram_kb:4d}KB/core ({sram_kb*4:4d}KB tot) | Fused={f_s} | LBL={l_s}{ratio}")
    return row


def main():
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    w_full = build_mobilebert_block(seq=128, heads=4, d_head=32, d_ff=512)
    w_large = build_mobilebert_block(seq=128, heads=8, d_head=64, d_ff=2048)

    results = []
    for sram_kb in (256, 128, 64):
        results.append(run_case("mobilebert_d128_ff512", w_full, sram_kb))
    for sram_kb in (512, 256, 128):
        results.append(run_case("mobilebert_d512_ff2048", w_large, sram_kb))

    (OUT_ROOT / "sram_sweep_results.json").write_text(json.dumps(results, indent=2))
    print(f"\nSaved to {OUT_ROOT / 'sram_sweep_results.json'}")


if __name__ == "__main__":
    main()
