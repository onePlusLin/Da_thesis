"""Read Stream reports, verify the accounting, and print a compact CSV to stdout."""
import csv
import json
import math
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "stream_mobilebert/sram_sweep/sram_sweep_results.json"
WEIGHTS = ("Wq", "Wk", "Wv", "Wo", "W_ff1", "W_ff2")
PER_BIT_PJ = 15.625   # read_energy and write_energy in the TPU-like offchip port
BITS_PER_MIB = 8 * 1024**2


def load(path):
    return json.loads(path.read_text())


def extract(row, baseline):
    rec = dict(d=row["d"], KiB_per_core=row["sram_KiB_per_core"], mode=row["mode"], status=row["status"])
    if row["status"] != "solved":
        assert row["status"] == "infeasible" and "infeasible" in row["reason"].lower()
        return rec
    groups = row["groups"]
    assert row["cycles"] == sum(g["cycles"] for g in groups) + row["dispatch"]
    assert math.isclose(row["energy_pJ"], sum(g["energy"]["total_pj"] for g in groups))
    assert math.isclose(row["edp_pJ_cycles"], row["cycles"] * row["energy_pJ"])
    op_names = [name for g in groups for name in g["operators"]]
    assert sorted(op_names) == sorted(["proj_k", "proj_q", "proj_v", "scores", "softmax_max",
                                       "softmax_exp", "softmax_sum", "softmax_div", "context", "out_proj",
                                       "ffn1", "ffn_relu", "ffn2"])
    counts = Counter()
    for group in groups:
        energy = group["energy"]
        reps = energy["total_pj"] / energy["per_iteration_pj"]
        assert math.isclose(reps, round(reps))
        port = sum(c["pj_per_iteration"] for c in energy["components"]
                   if c["resource"] == "offchip.rw_port_1") * reps
        bits = 0
        for t in group["offchip"]:
            size = t["read"] * t["read_bandwidth"] + t["write"] * t["write_bandwidth"]
            if t["tensor"] in WEIGHTS:
                assert t["write"] == 0
            counts[t["tensor"]] += size
            bits += size
        assert math.isclose(port, bits * PER_BIT_PJ), (rec, group["operators"], port, bits)
    assert all(counts[w] > 0 for w in WEIGHTS)
    w_bits = sum(counts[w] for w in WEIGHTS)
    total = sum(counts.values())
    assert row["cycles"] >= 0 and row["dispatch"] == 0
    rec.update(groups=len(groups), all_group_gaps_zero=int(all(g["solve"]["mip_gap"] == 0 for g in groups)),
               cycles=int(row["cycles"]), energy_uJ=round(row["energy_pJ"] / 1e6, 6),
               edp_pJ_cycles=round(row["edp_pJ_cycles"]), weight_read_MiB=w_bits / BITS_PER_MIB,
               other_rw_MiB=(total-w_bits) / BITS_PER_MIB, total_rw_MiB=total / BITS_PER_MIB)
    for k in ("cycles", "energy_pJ", "edp_pJ_cycles"):
        rec[k + "_pct_vs_lbl"] = round(100 * (row[k] / baseline[k] - 1), 4)
    for w in WEIGHTS:
        rec[w + "_MiB"] = counts[w] / BITS_PER_MIB
    return rec


def main(paths):
    raw = [row for path in paths for row in load(path)["rows"]]
    index = {(r["d"], r["sram_KiB_per_core"], r["mode"]): r for r in raw}
    assert len(index) == len(raw)
    for r in load(OLD):
        d = int(r["model"].split("_")[1][1:])
        for mode, key in (("layer_by_layer", "layer_by_layer"), ("default", "fused")):
            data = index.get((d, r["sram_per_core_kb"], mode))
            if data is not None:
                assert (data["status"] == "solved") == (r[key]["status"] == "OK")
                if data["status"] == "solved":
                    assert data["cycles"] == r[key]["total_cycles"]
                    assert [g["cycles"] for g in data["groups"]] == r[key]["group_cycles"]
    out = [extract(r, index[d, kb, "layer_by_layer"]) for (d, kb, _), r in index.items()]
    fields = list(dict.fromkeys(key for r in out for key in r))
    writer = csv.DictWriter(sys.stdout, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    writer.writerows(sorted(out, key=lambda r: (-r["d"], -r["KiB_per_core"], r["mode"])))


if __name__ == "__main__":
    main([Path(p) for p in sys.argv[1:]] or [HERE / "selective_fusion.json", HERE / "extended_fusion.json"])
