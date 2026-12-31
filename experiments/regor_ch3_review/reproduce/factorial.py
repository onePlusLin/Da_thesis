"""Cross MAC count and SRAM budget on the five common INT8 subgraphs."""

import csv
import hashlib
import json
import math
import os
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from statistics import geometric_mean

import numpy as np
from delegate import create
from ethosu.vela.tosa.TosaGraph import TosaGraph
from tosa_tools import tosa_reference_model as tm

from ethosu import regor

root = Path(__file__).resolve().parent
et = Path("/home/zj/Apps/executorch")
elf = et / "arm_test/ethos-u85-512_512kb_semihosting/cmake-out/arm_executor_runner"
sh = et / "backends/arm/scripts/run_fvp.sh"
assert Path(regor.__file__).parent == root.parent / "second/arch/ethosu"


def sha(b):
    return hashlib.sha256(b).hexdigest()


assert sha(elf.read_bytes()) == "e4d9f6310a5ad9334d8420315fb54064d7e193109dc567a3873581b9af3dbd81"


def trial(d, n, m, k, t, ref):
    log = d / "fvp.log"
    if not log.is_file():
        cmd = [
            sh,
            "--elf=" + str(elf),
            "--target=ethos-u85-" + str(m),
            "--timeout=1200",
            "--semihosting-cwd=" + str(d),
            "--semihosting-cmd-line=arm_executor_runner -m model.pte -i input.bin -o out",
        ]
        p = subprocess.run(
            cmd, cwd=d, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=1250
        )
        log.write_text(p.stdout)
        assert p.returncode == 0, (d, p.stdout[-400:])
    s = log.read_text()
    assert (
        "overflow: 1" not in s
        and "NPU delegations: 1 (1.00 per inference)" in s
        and "Simulation complete, 0" in s
        and "num_macs:" + str(m) in s
    )
    meta = json.loads((d / "meta.json").read_text())
    out = (d / "out-0.bin").read_bytes()
    assert len(ref) == len(out) and meta["input_sha"] == sha((d / "input.bin").read_bytes())
    assert meta["source"] == sha((root / "data" / (n + ".tosa")).read_bytes()) and meta["pte"] == sha(
        (d / "model.pte").read_bytes()
    )
    pmu = int(re.search(r"ethosu_pmu_cycle_cntr\s*:\s*(\d+)", s)[1])
    e = {int(i): int(c) for i, c in re.findall(r"counter \d+ event (\d+): (\d+)", s)}
    with next(d.glob("output/*summary*.csv")).open() as f:
        r = next(csv.DictReader(f))
    assert float(r["sram_memory_used"]) <= k and math.prod(meta["scratch_fast_shape"]) <= k * 1024
    print("DONE", n, m, k, t, pmu, out == ref, flush=True)
    return dict(
        model=n,
        mac=m,
        kib=k,
        variant=t,
        pmu=pmu,
        beats=e[85] + e[91],
        sram_beats=e[166] + e[172],
        mac_active=e[97],
        vela=r["cycles_total"],
        peak_kib=r["sram_memory_used"],
        ref_match=ref == out,
        output_sha=sha(out),
        ref_sha=sha(ref),
        **{j: meta[j] for j in ("source", "input_sha", "cmd_data", "weight_data")},
    )


def save(name, rows):
    with (root / name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def main():
    names = list(
        dict.fromkeys(
            r["model"]
            for r in csv.DictReader((root / "fvp_cross_hardware_sweep.csv").open())
            if "MobileNet" not in r["model"]
        )
    )
    cases = [(m, k, t) for m in (256, 512) for k in (384, 512) for t in ("base", "RDPC")] + [
        (256, 384, "D")
    ]
    jobs = []
    with ThreadPoolExecutor(max_workers=int(os.environ.get("FVP_JOBS", 5))) as pool:
        for n in sorted(names, key=lambda v: ("Tiny" not in v, v)):
            src = (root / "data" / (n + ".tosa")).read_bytes()
            block = TosaGraph.GetRootAs(src, 0).Regions(0).Blocks(0)
            inp = next(
                v
                for v in (block.Tensors(i) for i in range(block.TensorsLength()))
                if v.Name() == block.Inputs(0)
            )
            shape = inp.ShapeAsNumpy()
            a = np.random.default_rng(42).integers(-128, 128, shape, dtype=np.int8)
            rr, st = tm.run(src, [a], verbosity="NONE", threading_policy=tm.ThreadingPolicy.INHERIT)
            assert st == tm.GraphStatus.TOSA_VALID
            for m, k, t in cases:
                d = root / "fresh" / n / f"{m}_{k}" / t
                if not (d / "model.pte").exists():
                    create(n, t, src, d, m, k)
                assert (d / "input.bin").read_bytes() == a.tobytes()
                jobs.append(pool.submit(trial, d, n, m, k, t, rr[0].tobytes()))
        rows = []
        for j in as_completed(jobs):
            rows.append(j.result())
            save("partial.csv", rows)
    rows.sort(key=lambda r: (r["mac"], r["kib"], r["model"], r["variant"]))
    save("factorial.csv", rows)
    z = {(r["model"], r["mac"], r["kib"], r["variant"]): r for r in rows}
    summary = []
    for m, k in [(256, 384), (256, 512), (512, 384), (512, 512)]:
        o = dict(mac=m, kib=k)
        for n in names:
            o[n] = z[n, m, k, "base"]["pmu"] / z[n, m, k, "RDPC"]["pmu"]
        o["gm"] = geometric_mean(o[n] for n in names)
        print(o)
        summary.append(o)
    save("factorial_summary.csv", summary)


if __name__ == "__main__":
    main()
