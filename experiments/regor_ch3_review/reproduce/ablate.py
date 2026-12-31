"""Compile the current eight graphs. Each switch is tested with the other three held fixed."""

import csv
import itertools
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import grid

p = Path(__file__).resolve().parent
for nm, real in [("arch", p.parent / "second/arch"), ("plain", p.parent / "plain")]:
    if not (p / nm).exists():
        (p / nm).symlink_to(real, target_is_directory=True)


def save(f, rows):
    with (p / f).open("w", newline="") as s:
        w = csv.DictWriter(s, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def tags(chars):
    return [
        "".join(s) or "base"
        for size in range(len(chars) + 1)
        for s in itertools.combinations(chars, size)
    ]


work = [(n, 256, 384, k) for n in grid.info for k in ["upstream", "off"] + tags("RDPC")]
with ThreadPoolExecutor(max_workers=3) as ex:
    r = list(ex.map(grid.run, work))
save("ablate.csv", r)
a = {(v["model"], v["variant"]): v for v in r}


def changed(n, t, u):
    return [
        j
        for j in ("cycles", "cmd", "weights", "dram", "cascades", "sram_kib")
        if a[n, t][j] != a[n, u][j]
    ]


cont = []
for n in grid.info:
    assert not changed(n, "base", "upstream")
    for c in "RDPC":
        for t in tags("RDPC".replace(c, "")):
            u = "".join(ch for ch in "RDPC" if ch in t + c)
            cont.append(dict(model=n, code=c, before=t, after=u, changed=" ".join(changed(n, t, u))))
save("contrasts.csv", cont)
for c in "RDPC":
    print(c, sum(bool(e["changed"]) for e in cont if e["code"] == c))
for n in grid.info:
    print(n, changed(n, "RDPC", "RD"), a[n, "base"]["cascades"], a[n, "RDPC"]["cascades"])
