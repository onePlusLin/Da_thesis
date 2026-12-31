"""Vela ablation. Private Python extension paths prevent changing the user's Vela installation."""

import csv
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

root = Path(__file__).resolve().parent
info = json.loads((root / "paths.json").read_text())
cli = Path("/home/zj/Apps/executorch/.venv/bin/vela")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def run(job):
    name, mac, kib, tag = job
    folder = root / "grid" / name / ("%d_%d" % (mac, kib)) / tag
    folder.mkdir(parents=True, exist_ok=True)
    graph = root / "data" / (name + ".tosa")
    assert sha(graph.read_bytes()) == info[name]["sha256"]
    build = "plain" if tag == "upstream" else "arch"
    env = dict(
        os.environ,
        PYTHONPATH=str(root / build),
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        PYTHONDONTWRITEBYTECODE="1",
    )
    for code, op in zip("RDPCF", ("RESCALE", "REDUCE", "PACK", "CASC", "FOLD")):
        env["REGOR_OPT_" + op] = str(int(code in tag))
    cmd = [
        sys.executable,
        str(cli),
        str(graph),
        "--accelerator-config",
        f"ethos-u85-{mac}",
        "--system-config",
        "Ethos_U85_SYS_DRAM_Mid",
        "--memory-mode",
        f"Dedicated_Sram_{kib}KB",
        "--optimise",
        "Performance",
        "--verbose-schedule",
        "--verbose-performance",
        "--output-format",
        "raw",
        "--output-dir",
        str(folder),
    ]
    if mac >= 1024:
        cmd[cmd.index("--system-config") + 1] = "Ethos_U85_SYS_DRAM_High"
        cmd[cmd.index("--memory-mode") + 1] = (
            "Dedicated_Sram_" + {1024: "1MB", 2048: "2MB", 3840: "3840KB"}[kib]
        )
        cmd.extend(["--config", str(root.parent / "vela_u85_large_sram.ini"), "--enable-debug-db"])
    if tag.endswith("off"):
        cmd.append("--disable-cascading")
    log = folder / "compile.log"
    if not log.exists():
        pr = subprocess.run(
            cmd,
            env=env,
            text=True,
            stderr=subprocess.STDOUT,
            stdout=subprocess.PIPE,
            timeout=100,
            cwd=folder,
        )
        if pr.returncode:
            (folder / "failure.txt").write_text(pr.stdout)
            raise RuntimeError(f"{job}: {pr.stdout[-350:]}")
        log.write_text(pr.stdout)
    txt = log.read_text()
    row = next(csv.DictReader(next(folder.glob("*_summary_*.csv")).open()))
    in_cascade = False
    ncasc = 0
    for line in txt.splitlines():
        if line.strip() == "Cascades:":
            in_cascade = True
        elif in_cascade:
            if line.startswith("\t\t") and ":" in line and "->" in line:
                ncasc += 1
            elif not line.startswith("\t\t"):
                in_cascade = False
    with np.load(next(folder.glob("*_vela.npz")), allow_pickle=False) as f:
        hashes = [sha(f[k].tobytes()) for k in ("cmd_data", "weight_data")]
    return dict(
        model=name,
        mac=mac,
        kib=kib,
        variant=tag,
        cycles=int(row["cycles_total"]),
        dram=int(row["dram_total_bytes"]),
        weight=int(row["dram_weight_read_bytes"]),
        feature=int(row["dram_feature_map_read_bytes"]) + int(row["dram_feature_map_write_bytes"]),
        sram_kib=float(row["sram_memory_used"]),
        cascades=ncasc,
        cmd=hashes[0],
        weights=hashes[1],
    )
