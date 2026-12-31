"""Offline verification. Requires only Python 3.10+ and the files in this review."""

import csv
import hashlib
import json
import re
import statistics
import zipfile
from collections import Counter
from pathlib import Path

p = Path(__file__).resolve().parent.parent


def rows(file):
    with (p / file).open() as f:
        return list(csv.DictReader(f))


def sha(b):
    return hashlib.sha256(b).hexdigest()


def cycle_and_events(log):
    s = log.decode()
    assert "overflow: 1" not in s and "Simulation complete, 0" in s
    assert "NPU delegations: 1 (1.00 per inference)" in s and "PMU counters are simulated" in s
    c = int(re.search(r"ethosu_pmu_cycle_cntr\s*:\s*(\d+)", s)[1])
    ev = {int(i): int(z) for i, z in re.findall(r"counter \d+ event (\d+): (\d+)", s)}
    return c, ev[85] + ev[91], ev[166] + ev[172], ev[97]


def main():
    if not __debug__:
        raise RuntimeError("Please run without -O")
    versions = json.loads((p / "versions.json").read_text())
    paths = json.loads((p / "reproduce/paths.json").read_text())
    with zipfile.ZipFile(p / "inputs.zip") as z:
        assert z.testzip() is None
        assert sha(z.read("regor_opt_5passes.patch")) == versions["patch"]
        assert sha(z.read("current.md")) == versions["report"]
        for n, meta in paths.items():
            assert sha(z.read("data/" + n + ".tosa")) == meta["sha256"]
    data = rows("checked.csv")
    plans = rows("plans.csv")
    assert Counter(r["suite"] for r in data) == {"main": 40, "cross": 36, "large": 63}
    assert len(plans) == len(data)

    def plan_key(r):
        return r["suite"], r["tier"], r["model"], r["variant"]

    assert list(map(plan_key, plans)) == list(map(plan_key, data))
    by_path = {r["path"]: a["payload"] for r, a in zip(data, plans)}
    main_rows = {}
    unique = set()
    ref = {}
    with zipfile.ZipFile(p / "evidence.zip") as z:
        assert z.testzip() is None
        for r in data:
            assert by_path[r["path"]] == by_path[r["measured_path"]]
            unique.add(r["measured_path"])
            d = "cache/" + str(Path(r["measured_path"]).relative_to("/tmp")) + "/"
            assert cycle_and_events(z.read(d + "fvp.log")) == tuple(
                int(r[k]) for k in ("pmu", "ext_beats", "sram_beats", "mac_active")
            )
            out = z.read(d + "out-0.bin")
            assert sha(out) == r["output"] and len(out) == 4 * int(r["outputs"])
            key = plan_key(r)[:-1]
            if r["variant"] == "base":
                ref[key] = (out, r["input"], r["tosa"])
            assert ref[key] == (out, r["input"], r["tosa"])
            if r["suite"] == "main":
                main_rows[r["model"], r["variant"]] = r
                assert r["tosa"] == paths[r["model"]]["sha256"]
        assert len(unique) == 119
        print("139 archived configurations, 119 logs and identical paired output bytes.")
        for subset in [False, True]:
            ns = [n for n in paths if subset or "MobileNet" not in n]
            speed = statistics.geometric_mean(
                int(main_rows[n, "base"]["pmu"]) / int(main_rows[n, "RDPC"]["pmu"]) for n in ns
            )
            print(len(ns), sum(int(main_rows[n, "base"]["outputs"]) for n in ns), round(speed, 6))
        cells = {(r["model"], r["variant"]): r for r in rows("ablate.csv")}
        assert len(cells) == 144
        for key, r in main_rows.items():
            g = cells[key]
            assert g["cmd"] == r["cmd"] and g["weights"] == r["weights"] and g["cycles"] == r["vela"]
        assert len(rows("contrasts.csv")) == 256
        for a in rows("contrasts.csv"):
            x, y = [cells[a["model"], a[t]] for t in ["before", "after"]]
            assert a["changed"] == " ".join(
                k for k in ("cycles", "cmd", "weights", "dram", "cascades", "sram_kib") if x[k] != y[k]
            )
        archive = {plan_key(r)[1:]: r for r in data if r["suite"] == "large"}
        assert len(archive) == 63 and len(rows("big_grid.csv")) == 126 and len(rows("large.csv")) == 21
        for r in rows("big_grid.csv"):
            mem = {"1024": "1MB", "2048": "2MB", "3840": "3840KB"}[r["kib"]]
            tag = "base" if r["variant"] == "upstream" else r["variant"]
            if tag in {"base", "RD", "RDPC"}:
                src = archive[f"U85-{r['mac']}_{mem}", r["model"], tag]
                assert (r["cmd"], r["weights"], r["cycles"]) == (src["cmd"], src["weights"], src["vela"])
        for r in rows("large.csv"):
            base, rd, full = [archive[r["tier"], r["model"], t] for t in ("base", "RD", "RDPC")]
            assert [base["pmu"], rd["pmu"], full["pmu"]] == [r["base"], r["RD"], r["core4"]]
            assert (
                abs(100 * (int(full["pmu"]) / int(rd["pmu"]) - 1) - float(r["delta_cycles_pct_vs_RD"]))
                < 1e-8
            )
            assert (
                abs(
                    100 * (int(full["ext_beats"]) / int(base["ext_beats"]) - 1)
                    - float(r["ext_change_pct_vs_base"])
                )
                < 1e-8
            )
        for r in rows("micro.csv"):
            fn = f"extra/micro/MaxK{r['K']}/{r['variant']}/fvp.log"
            assert cycle_and_events(z.read(fn))[0] == int(r["pmu"])
        for r in rows("pairs.csv"):
            prefix = "extra/pairs/" + r["case"]
            result = z.read(prefix + "/" + r["variant"] + "/out-0.bin")
            assert result == z.read(prefix + ".ref") and len(result) == 65536
            assert cycle_and_events(z.read(prefix + "/" + r["variant"] + "/fvp.log"))[0] == int(r["pmu"])
        for r in rows("factors.csv"):
            prefix = "extra/" + (
                "micro/MaxK" + r["K"] + "/D"
                if r["chosen"] == "True"
                else "factors/MaxK" + r["K"] + "/c" + r["c1"]
            )
            assert cycle_and_events(z.read(prefix + "/fvp.log"))[:3] == tuple(
                int(r[k]) for k in ("pmu", "ext_beats", "sram_beats")
            )
        for file in ("residual.csv", "legacy_ffn.csv"):
            for r in rows(file):
                assert cycle_and_events(z.read("extra/" + r["log"]))[0] == int(r["pmu"])
        if not (p / "factorial.csv").exists():
            raise RuntimeError("Missing factorial results")
        f = rows("factorial.csv")
        assert len(f) == 45
        timings = {}
        fixed = {}
        for r in f:
            n, m, k, t = [r[c] for c in ["model", "mac", "kib", "variant"]]
            d = f"fresh/{n}/{m}_{k}/{t}/"
            assert cycle_and_events(z.read(d + "fvp.log")) == tuple(
                int(r[c]) for c in ["pmu", "beats", "sram_beats", "mac_active"]
            )
            assert sha(z.read(d + "out-0.bin")) == r["output_sha"] == r["ref_sha"]
            assert paths[n]["sha256"] == r["source"]
            assert r["input_sha"] == json.loads(z.read(d + "meta.json"))["input_sha"]
            assert fixed.setdefault(n, r["input_sha"]) == r["input_sha"] and r["ref_match"] == "True"
            timings[n, m, k, t] = int(r["pmu"])
        assert len(timings) == 45
        assert len(fixed) == 5 and len(rows("factorial_summary.csv")) == 4
        print(
            "45 FVP runs, reference output hashes matched. D-only speedup:",
            round(
                statistics.geometric_mean(
                    timings[n, "256", "384", "base"] / timings[n, "256", "384", "D"] for n in fixed
                ),
                6,
            ),
        )
        for r in rows("factorial_summary.csv"):
            m, k = r["mac"], r["kib"]
            ratios = []
            for n in set(v["model"] for v in f):
                ratio = timings[n, m, k, "base"] / timings[n, m, k, "RDPC"]
                assert abs(ratio - float(r[n])) < 1e-9
                ratios.append(ratio)
            assert abs(statistics.geometric_mean(ratios) - float(r["gm"])) < 1e-9
    print("All checks passed.")


if __name__ == "__main__":
    main()
