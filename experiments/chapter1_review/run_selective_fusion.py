"""Re-evaluate fusion choices on the same synthetic blocks as the archived SRAM sweep.

Use /home/zj/Apps/.conda/stream/bin/python -B to run this file. Only a new output
directory is written. Stream is an analytical model. This does not execute an NN.
"""
import argparse
import hashlib
import json
import sys
import tempfile
from importlib.metadata import version
from pathlib import Path

EXPERIMENTS = Path(__file__).resolve().parents[1]
SWEEP = EXPERIMENTS / "stream_mobilebert/sram_sweep"
sys.path.insert(0, str(EXPERIMENTS))
from run_stream_mobilebert import build_mobilebert_block
from stream.api import SolveOptions, evaluate_mapping
from stream.ir.infeasibility import InfeasibleAllocationError


CASES = [(512, 512), (512, 256), (128, 64), (128, 128), (512, 128)]
MODES = ("ffn_only", "attention_only", "default", "layer_by_layer")
FFN = {"ffn1", "ffn_relu", "ffn2"}
CORE_CUTS = ["proj_k", "proj_q", "proj_v", "context", "out_proj"]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def evaluate(d, kib, mode, scratch):
    hw = SWEEP / f"hw_{kib}KB/tpu_like_quad_core_{kib}KB.yaml"
    heads = 8 if d == 512 else 4
    block = build_mobilebert_block(seq=128, heads=heads, d_head=d // heads, d_ff=4*d)
    names = [n.name for n in block.get_computation_nodes()]
    assert FFN <= set(names) and "out_proj" in names
    cuts = {
        "layer_by_layer": names,
        "default": None,
        "ffn_only": [n for n in names if n not in FFN],
        "attention_only": ["out_proj", "ffn1", "ffn_relu"],
        "core_only": [*CORE_CUTS, "ffn1", "ffn_relu"],
        "core_ffn": CORE_CUTS,
        "default_search": None,
    }[mode]
    opts = SolveOptions(backend="ortools_gscip", time_limit_s=60, artifacts=False,
                        tile_search=(mode == "default_search"),
                        stage_options={} if cuts is None else {"fusion_cut_points": cuts})
    out = scratch / f"d{d}_{kib}KiB_{mode}"
    row = dict(d=d, ffn=4*d, heads=heads, s=128, batch=1, dtype="bf16", sram_KiB_per_core=kib,
               hardware=str(hw), hw_hashes={str(p): digest(p) for p in sorted(hw.parent.rglob("*.yaml"))},
               mode=mode, cut_points=cuts)
    try:
        est = evaluate_mapping(str(hw), block, str(out), options=opts)
    except InfeasibleAllocationError as exc:
        if "TIME_LIMIT" in str(exc.report.status):
            raise
        return dict(row, status="infeasible", reason=str(exc), solve_status=str(exc.report.status))

    groups = []
    for i, cycles in enumerate(est.group_cycles):
        allocation = est.context.get("group_allocations")[i]
        perf = allocation["performance"]
        access = est.context.get("group_memory_accesses")[i]
        operators = [n.name for n in est.context.get("sub_workloads")[i].get_computation_nodes()]
        groups.append(dict(operators=operators, cycles=cycles, solve=allocation["solve"],
                           energy=perf.get("energy"), offchip=access["offchip"] if access else None,
                           mapping=(out / f"group_{i}/mapping.yaml").read_text()))
    if mode not in ("default", "default_search"):
        att = [g for g in groups if not (FFN & set(g["operators"]))]
        ff = [g for g in groups if FFN & set(g["operators"])]
        assert all(set(g["operators"]) <= FFN for g in ff)
        assert (len(att), len(ff)) == {"attention_only": (1, 3), "ffn_only": (7, 1),
                                       "layer_by_layer": (7, 3), "core_only": (5, 3), "core_ffn": (5, 1)}[mode]
        if mode in ("core_only", "core_ffn"):
            assert [g["operators"] for g in att if len(g["operators"]) > 1] == [
                ["scores", "softmax_max", "softmax_exp", "softmax_sum", "softmax_div", "context"]]
    if mode == "default_search":
        row["group_tile_choices"] = est.context.get("group_tile_choices")
    energy = (sum(g["energy"]["total_pj"] for g in groups) if all(g["energy"] for g in groups) else None)
    assert sum(g["cycles"] for g in groups) + est.dispatch_cycles == est.cycles
    return dict(row, status="solved", cycles=est.cycles, dispatch=est.dispatch_cycles,
                energy_pJ=energy, edp_pJ_cycles=energy*est.cycles if energy is not None else None, groups=groups)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="New output directory. Defaults to a temporary directory.")
    parser.add_argument("--extended", action="store_true", help="Check the attention core and Stream tile search on D=512.")
    args = parser.parse_args()
    if args.out:
        root = args.out.resolve()
        root.mkdir(parents=True, exist_ok=False)
    else:
        root = Path(tempfile.mkdtemp(prefix="stream-ch1-"))
    print(root, flush=True)
    results = dict(stream=version("stream-dse"), ortools=version("ortools"),
                   python=sys.version.split()[0], backend="ortools_gscip", seconds_per_group=60,
                   builder_sha256=digest(EXPERIMENTS / "run_stream_mobilebert.py"), rows=[])
    cases = CASES[:2] if args.extended else CASES
    modes = ("core_only", "core_ffn", "default_search") if args.extended else MODES
    for d, kib in cases:
        for mode in modes:
            print(d, kib, mode, flush=True)
            row = evaluate(d, kib, mode, root)
            results["rows"].append(row)
            print(row["status"], row.get("cycles"), row.get("energy_pJ"), flush=True)
            (root / "selective_fusion.json").write_text(json.dumps(results, indent=2, ensure_ascii=False)+"\n")


if __name__ == "__main__":
    main()
