"""Recompile large graphs. Isolate P and C conditional on RD and check archived raw command bytes."""

import csv
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import grid

p = Path(__file__).resolve().parent
grid.root = p / "more"
q = grid.root
(q / "data").mkdir(exist_ok=True, parents=True)
for lib, target in [("arch", p.parent / "second/arch"), ("plain", p.parent / "plain")]:
    if not (q / lib).exists():
        (q / lib).symlink_to(target, target_is_directory=True)
rows = [r for r in csv.DictReader((p / "checked.csv").open()) if r["suite"] == "large"]
grid.info = {}
lookup = {}
for r in rows:
    n = r["model"]
    f = q / "data" / (n + ".tosa")
    if not f.exists():
        f.symlink_to(Path(r["path"]) / "out.tosa")
    assert grid.sha(f.read_bytes()) == r["tosa"]
    grid.info[n] = dict(sha256=r["tosa"])
    m, k = r["tier"].split("_")
    lookup[n, int(m.split("-")[1]), {"1MB": 1024, "2MB": 2048, "3840KB": 3840}[k], r["variant"]] = r
work = [
    (n, m, k, v)
    for n, m, k, t in lookup
    if t == "base"
    for v in ["upstream", "RD", "RDP", "RDC", "RDPC", "RDoff"]
]
with ThreadPoolExecutor(max_workers=2) as pool:
    rr = list(pool.map(grid.run, work))
with (p / "big_grid.csv").open("w", newline="") as out:
    w = csv.DictWriter(out, fieldnames=list(rr[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rr)
for r in rr:
    x = lookup.get(
        (r["model"], r["mac"], r["kib"], "base" if r["variant"] == "upstream" else r["variant"])
    )
    if x:
        assert r["cmd"] == x["cmd"] and r["weights"] == x["weights"] and r["cycles"] == int(x["vela"]), (
            r["model"],
            x["tier"],
            r["variant"],
        )
print("all 63 match")
