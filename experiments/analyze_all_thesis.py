#!/usr/bin/env python3
import csv
import json
import re
from pathlib import Path

node_re = re.compile(r"\[(\d+)\] \(([^)]+)\) - Start: (\d+) - End: (\d+) - Interval: ([\d.]+) - Dev: (\d+)")
lbl_re = re.compile(r"Label predicted (\d+) with value ([-\d.]+)")
out_re = re.compile(r"\[MATCH OUTPUT\] Values:\s*(.+)")

EXPS = [
    ("AutoEncoder", "PULP-only",       "autoencoder-baseline-wfix",    "previous_repro"),
    ("AutoEncoder", "Spatz-only",      "autoencoder-spatz-only",       "single_device"),
    ("AutoEncoder", "Parallel 8:8",    "autoencoder-tiling-16-wfix",   "previous_repro"),
    ("AutoEncoder", "Parallel 8:13",   "autoencoder-tiling-16-8-13",   "calibrated_8_13"),

    ("DS-CNN",      "PULP-only",       "dscnn-baseline",               "previous_repro"),
    ("DS-CNN",      "Spatz-only",      "dscnn-spatz-only",             "single_device"),
    ("DS-CNN",      "Parallel 8:8",    "dscnn-tiling-sfix",            "previous_repro"),
    ("DS-CNN",      "Parallel 8:13",   "dscnn-tiling-8-13",            "calibrated_8_13"),

    ("MobileNet",   "Baseline (mixed)","mobilenet-baseline",           "previous_repro"),

    ("ResNet-8",    "Baseline (mixed)","resnet8-baseline",             "previous_repro"),
    ("ResNet-8",    "Parallel 8:8",    "resnet8-tiling",               "previous_repro"),
    ("ResNet-8",    "Parallel 8:13",   "resnet8-tiling-8-13",          "calibrated_8_13"),

    ("Transformer", "PULP-only",       "transformer-baseline",         "previous_repro"),
    ("Transformer", "Spatz-only",      "transformer-spatz-only",       "single_device"),
    ("Transformer", "Parallel 8:8",    "transformer-tiling",           "previous_repro"),
    ("Transformer", "Parallel 8:13",   "transformer-tiling-8-13",      "calibrated_8_13"),
]

def parse_log(path: Path):
    if not path.exists():
        return None
    txt = path.read_text(errors="replace")
    matches = node_re.findall(txt)
    if not matches:
        return None
    nodes = [(int(a), b, int(c), int(d), int(f)) for a, b, c, d, e, f in matches]
    s0 = min(n[2] for n in nodes)
    eN = max(n[3] for n in nodes)
    wall = eN - s0
    dsum = {0: 0, 1: 0, 2: 0}
    dcnt = {0: 0, 1: 0, 2: 0}
    for _, _, s, e, d in nodes:
        dsum[d] += e - s
        dcnt[d] += 1
    ivs = sorted((s, e) for _, _, s, e, _ in nodes)
    merged = []
    for s, e in ivs:
        if not merged or s > merged[-1][1]:
            merged.append([s, e])
        else:
            merged[-1][1] = max(merged[-1][1], e)
    busy_union = sum(e - s for s, e in merged)
    gap = wall - busy_union

    # Compute PULP & Spatz overlap
    d1 = [(s, e) for _, _, s, e, d in nodes if d == 1]
    d2 = [(s, e) for _, _, s, e, d in nodes if d == 2]
    overlap_12 = 0
    for s1, e1 in d1:
        for s2, e2 in d2:
            ov = min(e1, e2) - max(s1, s2)
            if ov > 0:
                overlap_12 += ov

    lbl_m = lbl_re.search(txt)
    lbl = int(lbl_m.group(1)) if lbl_m else -1
    lbl_val = float(lbl_m.group(2)) if lbl_m else None

    out_m = out_re.search(txt)
    vals = []
    if out_m:
        for v in out_m.group(1).strip().rstrip(",").split(","):
            v = v.strip()
            if v:
                try:
                    vals.append(float(v))
                except ValueError:
                    pass

    return dict(
        total_cycles=wall * 10,
        host_cycles=dsum[0] * 10,
        pulp_cycles=dsum[1] * 10,
        spatz_cycles=dsum[2] * 10,
        gap_cycles=gap * 10,
        overlap_12_cycles=overlap_12 * 10,
        host_nodes=dcnt[0],
        pulp_nodes=dcnt[1],
        spatz_nodes=dcnt[2],
        total_nodes=len(nodes),
        label=lbl,
        label_val=lbl_val,
        vals=vals,
    )

def main():
    elf_root = Path("/home/zj/Apps/match-repro/elf")
    thesis_exp_root = Path("/home/zj/Apps/Da_thesis/experiments")

    rows = []
    base_vals = {}
    for model, config, exp, group in EXPS:
        log_path = elf_root / exp / "gvsoc-work" / "run-direct.log"
        r = parse_log(log_path)
        if r is None:
            print(f"[MISSING] {model} / {config} ({exp})")
            continue
        if model not in base_vals:
            base_vals[model] = r["vals"]
        # Parity vs baseline
        bv = base_vals[model]
        exact = -1
        max_diff = -1.0
        mean_diff = -1.0
        if bv and r["vals"] and len(bv) == len(r["vals"]):
            diffs = [abs(a - b) for a, b in zip(bv, r["vals"])]
            exact = sum(1 for d in diffs if d == 0.0)
            max_diff = max(diffs)
            mean_diff = sum(diffs) / len(diffs)
        row = dict(
            model=model,
            config=config,
            exp=exp,
            group=group,
            total_cycles=r["total_cycles"],
            host_cycles=r["host_cycles"],
            pulp_cycles=r["pulp_cycles"],
            spatz_cycles=r["spatz_cycles"],
            gap_cycles=r["gap_cycles"],
            overlap_12_cycles=r["overlap_12_cycles"],
            host_nodes=r["host_nodes"],
            pulp_nodes=r["pulp_nodes"],
            spatz_nodes=r["spatz_nodes"],
            total_nodes=r["total_nodes"],
            label=r["label"],
            exact_matches=exact,
            total_outputs=len(r["vals"]),
            max_diff_vs_base=round(max_diff, 6) if max_diff >= 0 else None,
            mean_diff_vs_base=round(mean_diff, 6) if mean_diff >= 0 else None,
        )
        rows.append(row)

    # Save CSV & JSON
    csv_path = thesis_exp_root / "summary.csv"
    json_path = thesis_exp_root / "summary.json"
    with csv_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    with json_path.open("w") as f:
        json.dump(rows, f, indent=2)

    print(f"{'Model':12s} | {'Config':16s} | {'Total':>10s} | {'Host':>8s} | {'PULP':>9s} | {'Spatz':>9s} | {'Gap':>8s} | {'Ovlp12':>8s} | {'Nodes':>5s} | {'Lbl':>4s} | {'MaxDiff':>9s}")
    print("-" * 126)
    for r in rows:
        md = f"{r['max_diff_vs_base']:.4f}" if r['max_diff_vs_base'] is not None else "N/A"
        print(f"{r['model']:12s} | {r['config']:16s} | {r['total_cycles']:>10,d} | {r['host_cycles']:>8,d} | {r['pulp_cycles']:>9,d} | {r['spatz_cycles']:>9,d} | {r['gap_cycles']:>8,d} | {r['overlap_12_cycles']:>8,d} | {r['total_nodes']:>5d} | {r['label']:>4d} | {md:>9s}")

    print("\n=== Single-Device Accelerator Speed Ratios & Harmonic Rooflines ===")
    by_mc = {(r["model"], r["config"]): r for r in rows}
    for m in ["AutoEncoder", "DS-CNN", "Transformer"]:
        p = by_mc.get((m, "PULP-only"))
        s = by_mc.get((m, "Spatz-only"))
        if p and s:
            tp, ts, th, tg = p["pulp_cycles"], s["spatz_cycles"], p["host_cycles"], p["gap_cycles"]
            ratio = tp / ts
            ideal_acc = (tp * ts) / (tp + ts)
            print(f"{m:12s}: PULP_acc={tp:>10,d} | Spatz_acc={ts:>10,d} | PULP/Spatz = {ratio:.2f}x | Ideal_Acc = {ideal_acc:>10,.0f} | Ideal_E2E(0gap) = {th+ideal_acc:>10,.0f} | Ideal_E2E(bgap) = {th+tg+ideal_acc:>10,.0f}")

if __name__ == "__main__":
    main()
