"""Build pinned Regor in a fresh temporary tree. No package installation or changes to the original runs."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import zipfile
from pathlib import Path

src = Path(__file__).resolve().parent
et = Path("/home/zj/Apps/executorch")
vela = Path("/home/zj/Apps/ethos-u-vela")
rev = "50fc334eb778867ceeab92cb61bc5f74ff51d339"
py = Path(sys.executable)


def digest(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fvp", action="store_true", help="Simulate 45 programs of the crossed experiment")
    ap.add_argument("--jobs", type=int, choices=range(1, 7), default=3)
    ap.add_argument("--archives", action="store_true", help="Also check existing agy caches under /tmp")
    args = ap.parse_args()
    if not __debug__ or sys.version_info[:2] != (3, 12):
        raise RuntimeError("Use ExecuTorch Python 3.12 without -O")
    root = Path(tempfile.mkdtemp(prefix="u85_review_"))
    d = root / "update"
    d.mkdir()
    print("Replay folder", d, flush=True)
    env = dict(
        os.environ,
        PYTHONDONTWRITEBYTECODE="1",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        FVP_JOBS=str(args.jobs),
        GIT_CEILING_DIRECTORIES=str(root),
    )

    def cmd(*argv, **opts):
        return subprocess.run(argv, cwd=root, env=env, check=True, **opts)

    def run(script):
        print("Running", script, flush=True)
        with (d / (script + ".log")).open("w") as f:
            cmd(py, "-B", d / (script + ".py"), stdout=f, stderr=subprocess.STDOUT)

    for file in src.glob("*.py"):
        shutil.copy2(file, d / file.name)
    shutil.copy2(src / "paths.json", d)
    with zipfile.ZipFile(src.parent / "inputs.zip") as z:
        for name in z.namelist():
            if name.startswith("data/") or name.endswith((".patch", ".csv", ".ini")):
                assert not name.startswith("/") and ".." not in Path(name).parts
                dst = d / name
                dst.parent.mkdir(exist_ok=True, parents=True)
                dst.write_bytes(z.read(name))
    patch = d / "regor_opt_5passes.patch"
    assert digest(patch) == "fb90a0f28562e49ddfd8e3feef5003b7c745bd23763062b1d678ea6c3b06371a"
    for n, r in json.loads((d / "paths.json").read_text()).items():
        assert digest(d / "data" / (n + ".tosa")) == r["sha256"]
    code = root / "regor.tar"
    cmd("git", "-C", vela, "archive", rev, "ethosu/regor", "--output", code)
    for sources, build, dest in [("upstream", "plainbuild", "plain"), ("src", "build", "second/arch")]:
        mod_dir = root / dest / "ethosu"
        mod_dir.mkdir(parents=True)
        with tarfile.open(code) as t:
            t.extractall(root / sources, filter="data")
        if dest == "second/arch":
            cmd("git", "-C", root / sources, "apply", patch)
        with (root / (build + ".log")).open("w") as f:
            cmd(
                "/usr/bin/cmake",
                "-G",
                "Ninja",
                "-S",
                root / sources / "ethosu/regor",
                "-B",
                root / build,
                "-DCMAKE_BUILD_TYPE=Release",
                "-DPython3_EXECUTABLE=" + str(py),
                "-DREGOR_PYEXT_VERSION=5.3.0",
                "-DREGOR_PYTHON_BINDINGS_DESTINATION=" + str(mod_dir) + "/",
                "-DREGOR_ENABLE_TESTING=OFF",
                "-DREGOR_ENABLE_LTO=OFF",
                stdout=f,
                stderr=subprocess.STDOUT,
            )
            cmd(
                "/usr/bin/ninja",
                "-C",
                root / build,
                "-j3",
                "regor.cpython-312-x86_64-linux-gnu.so",
                stdout=f,
                stderr=subprocess.STDOUT,
            )
        shutil.copy2(next((root / build).glob("regor*.so")), mod_dir)
    env["PYTHONPATH"] = str(root / "second/arch")
    run("ablate")
    for f in ["ablate.csv", "contrasts.csv"]:
        assert digest(d / f) == digest(src.parent / f), f
    if args.archives:
        for key in ["audit", "plans", "big"]:
            run(key)
    if args.fvp:
        fvp = et / "examples/arm/arm-scratch/FVP-corstone320"
        env["PATH"] = str(py.parent) + ":" + str(fvp / "models/Linux64_GCC-9.3") + ":" + env["PATH"]
        env["LD_LIBRARY_PATH"] = str(fvp / "python/lib") + ":" + env.get("LD_LIBRARY_PATH", "")
        run("factorial")
    print("Finished", d)


if __name__ == "__main__":
    main()
