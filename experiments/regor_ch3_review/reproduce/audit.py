"""Read archived files only. Verify PMU counts, program identity and full-output equality."""

import csv
import hashlib
import re
from collections import Counter
from pathlib import Path
from statistics import geometric_mean as gm

import numpy as np

p = Path(__file__).resolve().parent
small = Path("/tmp/fvp_full_suite")
big = Path("/tmp/fvp_large_models_diag")


def rows(name):
    return list(csv.DictReader(next(p.glob(name)).open()))


def sha(b):
    return hashlib.sha256(b).hexdigest()


def save(name, x):
    with (p / name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(x[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(x)


main = rows("fvp_ablation*.csv")
cross = rows("fvp_cross*.csv")
large = rows("diag_large*.csv")
assert (len(main), len(cross), len(large)) == (40, 18, 63)
checks = []
cache = {}
baseline = {}


def read(suite, n, tier, d, label, pmu, ext, mac, vela, sram=None):
    m = int(tier.split("_")[0].split("-")[-1])
    src = sha((d / "out.tosa").read_bytes())
    inp = sha((d / "input.bin").read_bytes())
    with np.load(d / "output/out_vela.npz", allow_pickle=False) as f:
        sig = {k: sha(f[k].tobytes()) for k in sorted(f.files) if "quantization" not in k}
    with next((d / "output").glob("*summary*.csv")).open() as f:
        v = next(csv.DictReader(f))
    assert int(v["cycles_total"]) == int(vela)
    key = (tier, n, src, inp, tuple(sig.items()))
    if (d / "fvp.log").is_file():
        cache[key] = d
    actual = cache[key]
    s = (actual / "fvp.log").read_text()
    assert (
        "num_macs:" + str(m) in s
        and "overflow: 1" not in s
        and "NPU delegations: 1 (1.00 per inference)" in s
        and "Simulation complete, 0" in s
    )
    cyc = int(re.search(r"ethosu_pmu_cycle_cntr\s*:\s*(\d+)", s)[1])
    ev = {int(i): int(z) for i, z in re.findall(r"counter \d+ event (\d+): (\d+)", s)}
    assert (cyc, ev[85] + ev[91], ev[97]) == (int(pmu), int(ext), int(mac)), (d, cyc, pmu)
    assert sram is None or ev[166] + ev[172] == int(sram)
    out = (actual / "out-0.bin").read_bytes()
    a = np.frombuffer(out, dtype=np.float32)
    assert len(out) > 0 and np.isfinite(a).all()
    k = (suite, n, tier)
    if label == "base":
        baseline[k] = (src, inp, out)
    prev = baseline[k]
    assert (src, inp) == prev[:2] and len(prev[2]) == len(out)
    checks.append(
        dict(
            suite=suite,
            tier=tier,
            model=n,
            variant=label,
            pmu=cyc,
            ext_beats=ev[85] + ev[91],
            sram_beats=ev[166] + ev[172],
            mac_active=ev[97],
            vela=int(vela),
            outputs=len(a),
            unique_values=len(np.unique(a)),
            equal_bytes=prev[2] == out,
            max_error=float(np.max(np.abs(a - np.frombuffer(prev[2], np.float32)))),
            tosa=src,
            input=inp,
            cmd=sig["cmd_data"],
            weights=sig["weight_data"],
            output=sha(out),
            pte=sha((d / "model.pte").read_bytes()),
            path=str(d),
            measured_path=str(actual),
        )
    )


tier = "U85-256_384KB"
for x in main:
    n = x["model"]
    t = x["config"]
    read(
        "main",
        n,
        tier,
        small / "ablation" / n / t,
        ["base", "R", "RD", "PC", "RDPC"][int(t[0])],
        x["fvp_pmu_cycles"],
        x["fvp_ext_dram_beats"],
        x["fvp_mac_active"],
        x["regor_cycles"],
        x["fvp_sram_beats"],
    )
for x in cross:
    n = x["model"]
    t = x["hw_tier"]
    for tag, label, pre in [("base", "base", "base"), ("core4", "RDPC", "opt")]:
        read(
            "cross",
            n,
            t,
            small / "hw" / t / n / tag,
            label,
            x[pre + "_fvp_pmu_cycles"],
            x[pre + "_ext_dram_beats"],
            x[pre + "_mac_active"],
            x[pre + "_regor_cycles"],
        )
for x in large:
    n = x["model"]
    t = x["hw_tier"]
    u = x["config"]
    read(
        "large",
        n,
        t,
        big / t / n / u,
        ["base", "RD", "RDPC"][int(u[0])],
        x["fvp_pmu_cycles"],
        x["fvp_ext_beats"],
        x["fvp_mac_active"],
        x["regor_cycles"],
        x["fvp_sram_beats"],
    )
save("checked.csv", checks)
for suite in ["main", "cross", "large"]:
    sub = [r for r in checks if r["suite"] == suite]
    print(
        suite,
        len(sub),
        len({r["measured_path"] for r in sub}),
        sum(not r["equal_bytes"] for r in sub),
        set(r["model"] for r in sub if r["unique_values"] == 1),
    )
print(
    "Same inputs across three tiers",
    len({(r["model"], r["input"], r["tosa"]) for r in checks if r["suite"] == "cross"}),
)
a = {(r["suite"], r["tier"], r["model"], r["variant"]): r for r in checks}


def row(n, tag):
    return a["main", tier, n, tag]


names = list(dict.fromkeys(r["model"] for r in main))
for x in (names[:-1], names):
    print(
        "primary",
        len(x),
        sum(row(n, "base")["outputs"] for n in x),
        [gm(row(n, "base")["pmu"] / row(n, t)["pmu"] for n in x) for t in ["R", "RD", "PC", "RDPC"]],
    )
for t in dict.fromkeys(x["hw_tier"] for x in cross):
    for subset in (5, 6):
        rr = [x for x in cross if x["hw_tier"] == t][:subset]
        print(t, subset, gm(int(x["base_fvp_pmu_cycles"]) / int(x["opt_fvp_pmu_cycles"]) for x in rr))
summary = []
for x in large:
    if x["config"][0] != "2":
        continue
    n = x["model"]
    t = x["hw_tier"]
    u, d, c = [a["large", t, n, tag] for tag in ("base", "RD", "RDPC")]
    summary.append(
        dict(
            model=n,
            tier=t,
            category=x["category"],
            base=u["pmu"],
            RD=d["pmu"],
            core4=c["pmu"],
            speedup=u["pmu"] / c["pmu"],
            delta_cycles_pct_vs_RD=100 * (c["pmu"] / d["pmu"] - 1),
            ext_change_pct_vs_base=100 * (c["ext_beats"] / u["ext_beats"] - 1),
            same_cmd_as_RD=d["cmd"] == c["cmd"],
            same_weights_as_RD=d["weights"] == c["weights"],
            cascades=x["cascades"],
            unique_outputs=c["unique_values"],
        )
    )
save("large.csv", summary)
for sub in [summary, [z for z in summary if z["category"] != "Full-CNN"]]:
    print(
        len(sub),
        Counter(np.sign(z["core4"] - z["RD"]) for z in sub),
        sum(z["same_cmd_as_RD"] for z in sub),
    )
