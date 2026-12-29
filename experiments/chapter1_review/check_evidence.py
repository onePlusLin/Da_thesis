"""Recompute the numbers used in the chapter review without running a compiler.

Only the Python standard library is needed. A comparison checks against an
archived output vector, never against a task-level ground truth.
"""
import csv
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
E = EXP.parent / "experiments_deeploy_ethosu"
D = E / "deeploy_siracusa"
V = E / "executorch_ethosu"


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def test_result(path):
    s = path.read_text(errors="replace")
    t = int(re.search(r"Runtime:\s+(\d+) cycles", s)[1])
    n, count = map(int, re.search(r"Errors:\s+(\d+) out of (\d+)", s).groups())
    return t, n, count


def deeploy():
    trials = read_csv(D / "csv/deeploy_paper_repro_summary.csv")
    archived = Counter(test_result(f) for f in (D / "logs/paper_repro").glob("*.log"))
    assert archived == Counter((int(r["Runtime_Cycles"]), int(r["Errors"]), int(r["Total_Outputs"])) for r in trials)
    print("Deeploy Fig. 6–8 subset", len(trials), "zero-error cases", sum(int(r["Errors"]) == 0 for r in trials))
    for s in (1, 4, 8, 16, 32, 64):
        by_config = {r["Config"]: int(r["Runtime_Cycles"]) for r in trials
                     if r["Exp"] == "ExpC" and int(r["SeqLen"]) == s}
        t0, t1 = by_config["8-core"], by_config["8-core+NPU+NMS"]
        print("  KV", s, f"speedup {t0/t1:.3f}x, latency reduction {1-t1/t0:.2%}")
    for r in read_csv(D / "csv/cross_model_l3_optimization_summary.csv"):
        model = r["Model"]
        if model == "Transformer_8L":
            continue
        prefix = D / "logs/custom_models" / model
        base = test_result(Path(str(prefix) + "_base_unprof.log"))
        opt = test_result(Path(str(prefix) + "_actl2_async_unprof.log"))
        assert (base[0], opt[0]) == (int(r["Baseline_L3_Cycles"]), int(r["ActL2_Async_Cycles"]))
        print("  ", model, "base and optimized (cycles, mismatches, outputs)", base, opt,
              "exclude if either fails", bool(base[1] or opt[1]))
        alt = Path(str(prefix) + "_base_l2_1500k.log")
        if alt.is_file():
            print("     separate --l2=1500000 runs", test_result(alt),
                  test_result(Path(str(prefix) + "_actl2_l2_1500k.log")))
    tr = D / "logs/transformer_and_microllama"
    unprof = sorted(tr.glob("unprof_*.log"))
    for path in unprof:
        print("  ", path.name, test_result(path), re.search(r"--memAllocStrategy=(\w+)", path.read_text())[1])
    a, b, c, d = [test_result(p)[0] for p in unprof]
    print(f"  bundle {1-d/a:.3%} lower, async under each placement {1-b/a:.3%}, {1-d/c:.3%}")
    prof = read_csv(D / "csv/Transformer17M_L3_npu_profile.csv")
    def total(k, subset=prof):
        return sum(int(r[k]) for r in subset)
    dma = total("l3DmaCycles")
    three = dma + total("l2DmaCycles") + total("pureKernelCycles")
    outer = total("totalL3LayerCycles")
    runtime = test_result(tr / "Transformer17M_L3_npu_profile.log")[0]
    assert three + total("l3NestedOverhead") == outer
    print("  L3 numerator", dma, "denominators and ratios",
          [(n, f"{dma/n:.3%}") for n in [three, outer, runtime]])
    print("  non-Linear L3, Linear kernel",
          total("l3DmaCycles", [r for r in prof if not r["category"].startswith("Linear")]),
          total("pureKernelCycles", [r for r in prof if r["category"].startswith("Linear")]))
    kwt = D / "logs/custom_models/KWT2_Audio_actl2_prof.log"
    rx = r"^\[([^\]]+)_L([23])\]\[[SD]B\]\[\d+ ops\]\[Tile \d+\]\s+(Pre-Kernel|Kernel|Post-Kernel|Total)\s*:\s*(\d+) cycles"
    counters = defaultdict(Counter)
    for name, level, kind, t in re.findall(rx, kwt.read_text(), re.M):
        counters[name][level + kind] += int(t)
    linear = sum(g["3Pre-Kernel"] + g["3Post-Kernel"] for n, g in counters.items() if "GEMM_TO_PW" in n)
    att = sum(g["3Total"] or g["2Total"] for n, g in counters.items() if "GEMM_MATMUL_RQ" in n or "isoftmax" in n)
    print("  KWT proxy, Linear L3 pre/post, MatMul+Softmax outer, runtime", linear, att, test_result(kwt)[0])


def vela():
    print("Regor estimates, in bytes and cycles")
    for p in sorted((V / "logs/wrasc_ablation").glob("*/out_summary*.csv")):
        row = read_csv(p)[0]
        layers = read_csv(p.parent / "out_per-layer.csv")
        full = int(row["cycles_total"])
        assert sum(int(r["Op Cycles"]) for r in layers) == full
        conv = [int(r["Op Cycles"]) for r in layers if r["Original Operator"] == "Conv2D"]
        w = int(row["dram_weight_read_bytes"])
        fm = int(row["dram_feature_map_read_bytes"]) + int(row["dram_feature_map_write_bytes"])
        t = int(row["dram_total_bytes"])
        print("  ", p.parent.name, full, "first 7" if len(conv) == 8 else "n/a",
              sum(conv[:7]) if len(conv) == 8 else "-", "W,FM,other,total", w, fm, t-w-fm, t)
        if p.parent.name.startswith("FFN_S1024_H1024W1__upstream_"):
            mode = p.parent.name.split("_")[-1]
            ab = V / f"logs/mobilebert_cascade/cmp_casc_{mode}" / p.name
            pair = read_csv(ab)[0]
            for key in ["cycles_total", "dram_weight_read_bytes", "dram_total_bytes"]:
                assert pair[key] == row[key]
    for f in sorted((V / "logs/mobilebert").glob("*/output/out_per-layer.csv")):
        cycles, macs = Counter(), Counter()
        for r in read_csv(f):
            cycles[r["Original Operator"]] += int(r["Op Cycles"])
            macs[r["Original Operator"]] += int(r["MAC Count"])
        print("  ", f.parent.parent.name, "cycles by original op", dict(cycles),
              f"MatMul share {cycles['MatMul']/sum(cycles.values()):.3%}",
              f"MatMul MAC share {macs['MatMul']/sum(macs.values()):.3%}",
              f"model effective utilization {sum(macs.values())/(256*sum(cycles.values())):.3%}")


def duration(intervals):
    end, busy = 0, 0
    for start, stop, _ in sorted(intervals):
        busy += max(0, stop - max(start, end))
        end = max(stop, end)
    return 10 * busy  # Match the trace timebase used by analyze_all_thesis.py.


def carfield():
    print("Carfield, comparing decimal values in run-direct.log with the first configuration per model")
    references = {}
    for r in read_csv(EXP / "summary.csv"):
        model = r["model"]
        folder = EXP / r["group"]
        if r["group"] == "previous_repro":
            folder = folder / "logs"
        log = (folder / r["exp"] / "run-direct.log").read_text()
        intervals = [tuple(map(int, x)) for x in re.findall(r"Start: (\d+) - End: (\d+) - Interval: [\d.]+ - Dev: (\d+)", log)]
        elapsed = 10 * (max(t[1] for t in intervals) - min(t[0] for t in intervals))
        busy = duration(intervals)
        acc = duration([t for t in intervals if t[2] in (1, 2)])
        host, pulp, spatz = (duration([t for t in intervals if t[2] == k]) for k in range(3))
        actual = (elapsed, host, pulp, spatz, elapsed - busy, pulp + spatz - acc)
        keys = ["total_cycles", "host_cycles", "pulp_cycles", "spatz_cycles", "gap_cycles", "overlap_12_cycles"]
        assert actual == tuple(int(r[k]) for k in keys), r["exp"]
        raw = re.search(r"\[MATCH OUTPUT\] Values:\s*([^\n]+)", log)[1]
        out = [float(v) for v in raw.strip().rstrip(",").split(",") if v.strip()]
        base = references.setdefault(model, out)
        assert len(base) == len(out) == int(r["total_outputs"])
        diff = [abs(a-b) for a, b in zip(out, base)]
        assert sum(v == 0 for v in diff) == int(r["exact_matches"])
        assert math.isclose(max(diff), float(r["max_diff_vs_base"]), abs_tol=1e-6)
        print("  ", r["exp"], f"{sum(v == 0 for v in diff)}/{len(out)}", f"max {max(diff):.6g}",
              "time, host, accelerator union, host overlap, gap", elapsed, host, acc, host + acc - busy, elapsed - busy)


if __name__ == "__main__":
    deeploy()
    vela()
    carfield()
