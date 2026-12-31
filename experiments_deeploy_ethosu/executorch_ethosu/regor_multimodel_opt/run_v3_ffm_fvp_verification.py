"""Real Non-Fast Corstone-320 FVP Verification for Regor V3 (FFM-Inspired Joint Layout-Cascade-Residency):
  - Connected-Component Token-Axis Layout Virtualization (REGOR_OPT_FOLD=2)
  - FFM True Cross-Op Live-Set Reservation + Weight-Pinned Pareto Cascade Co-Scheduling (REGOR_OPT_CASC=2)
  - Real Staging-Limit Capacity-Aware Unchaining incl. SwiGLU binary Mul (REGOR_OPT_PACK=3)
  - Compute-Hidden Multi-Refetch Global Weight Residency (REGOR_OPT_RESIDENCY=2)
  - Combined with V2 Pass 1 (REGOR_OPT_RESCALE=1) & Pass 2 (REGOR_OPT_REDUCE=2)

Compares Upstream vs V2 (FOLD=0, PACK=2, CASC=1, RESIDENCY=1) vs V3 (FFM Joint)
across 5 unmodified Transformer architectures on real non-fast Corstone-320 FVP
(U85-256/384KB and U85-512/512KB, plus full 4-layer MobileBERT_4L_S512 on U85-256/384KB).
Verifies 100% bit-exact numerical identity (MaxDiff == 0.000000) against Upstream.
"""
import concurrent.futures
import csv
import hashlib
import math
import os
import re
import subprocess
import sys
import time
import numpy as np
import torch

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
from export_multimodel_tosa import (
    ConformerStack,
    MiniViTStack,
    MobileBertEncoderWrap,
    TinyLlamaStack,
)

from executorch.backends.arm.arm_vela import vela_compile
from executorch.backends.arm.ethosu import EthosUCompileSpec, EthosUPartitioner
from executorch.backends.arm.quantizer import EthosUQuantizer, get_symmetric_quantization_config
from executorch.exir import EdgeCompileConfig, ExecutorchBackendConfig, to_edge_transform_and_lower
from executorch.exir.passes import MemoryPlanningPass
from torchao.quantization.pt2e.quantize_pt2e import convert_pt2e, prepare_pt2e

ET_ROOT = "/home/zj/Apps/executorch"
RUN_FVP_SH = f"{ET_ROOT}/backends/arm/scripts/run_fvp.sh"
VELA_INI = os.path.join(SCRIPT_DIR, "vela_u85_large_sram.ini")
WORK_ROOT = "/tmp/fvp_v3_ffm_verify"

TIERS = {
    "U85-256_384KB": {
        "target": "ethos-u85-256",
        "sys_cfg": "Ethos_U85_SYS_DRAM_Mid",
        "mem_mode": "Dedicated_Sram_384KB",
        "elf": f"{ET_ROOT}/arm_test/ethos-u85-256_semihosting/cmake-out/arm_executor_runner",
    },
    "U85-512_512KB": {
        "target": "ethos-u85-512",
        "sys_cfg": "Ethos_U85_SYS_DRAM_Mid",
        "mem_mode": "Dedicated_Sram_512KB",
        "elf": f"{ET_ROOT}/arm_test/ethos-u85-512_512kb_semihosting/cmake-out/arm_executor_runner",
    },
}

CONFIGS = [
    ("Upstream", {}),
    ("V2_NoFold", {
        "REGOR_OPT_RESCALE": "1",
        "REGOR_OPT_REDUCE": "2",
        "REGOR_OPT_PACK": "2",
        "REGOR_OPT_CASC": "1",
        "REGOR_OPT_RESIDENCY": "1",
        "REGOR_OPT_FOLD": "0",
    }),
    ("V3_FFM_Joint", {
        "REGOR_OPT_RESCALE": "1",
        "REGOR_OPT_REDUCE": "2",
        "REGOR_OPT_PACK": "2",
        "REGOR_OPT_CASC": "2",
        "REGOR_OPT_RESIDENCY": "2",
        "REGOR_OPT_FOLD": "2",
    }),
]


def set_env(ov):
    for k in ["REGOR_OPT_RESCALE", "REGOR_OPT_REDUCE", "REGOR_OPT_PACK", "REGOR_OPT_CASC", "REGOR_OPT_FOLD", "REGOR_OPT_RESIDENCY"]:
        os.environ[k] = ov.get(k, "0")


def count_cascades_cli(tosa_path, tier, env_ov):
    env = os.environ.copy()
    for k in ["REGOR_OPT_RESCALE", "REGOR_OPT_REDUCE", "REGOR_OPT_PACK", "REGOR_OPT_CASC", "REGOR_OPT_FOLD", "REGOR_OPT_RESIDENCY"]:
        env[k] = env_ov.get(k, "0")
    out_dir = os.path.join(WORK_ROOT, "_cli_tmp", hashlib.md5(f"{tosa_path}_{tier['target']}_{tier['mem_mode']}_{sorted(env_ov.items())}".encode()).hexdigest())
    os.makedirs(out_dir, exist_ok=True)
    cmd = [
        "/home/zj/Apps/executorch/.venv/bin/vela",
        tosa_path,
        "--accelerator-config", tier["target"],
        "--config", VELA_INI,
        "--system-config", tier["sys_cfg"],
        "--memory-mode", tier["mem_mode"],
        "--output-dir", out_dir,
        "--verbose-schedule",
    ]
    p = subprocess.run(cmd, env=env, capture_output=True, text=True)
    txt = p.stdout + "\n" + p.stderr
    casc_ids = set(l.strip() for l in txt.splitlines() if "Assigned Cascade =" in l and "Assigned Cascade = 0" not in l)
    casc_ops = sum(1 for l in txt.splitlines() if "Assigned Cascade =" in l and "Assigned Cascade = 0" not in l)
    return len(casc_ids), casc_ops


def exec_fvp(sub_dir, elf, target):
    out_bin = os.path.join(sub_dir, "out-0.bin")
    if os.path.exists(out_bin):
        os.remove(out_bin)
    cmd = [
        RUN_FVP_SH,
        f"--elf={elf}",
        f"--target={target}",
        "--timeout=1800",
        f"--semihosting-cwd={sub_dir}",
        "--semihosting-cmd-line=arm_executor_runner -m model.pte -i input.bin -o out",
    ]
    t0 = time.time()
    proc = subprocess.run(cmd, capture_output=True, text=True)
    dt = time.time() - t0
    log = proc.stdout + "\n" + proc.stderr
    with open(os.path.join(sub_dir, "fvp.log"), "w") as f:
        f.write(log)
    if proc.returncode != 0 or not os.path.exists(out_bin):
        raise RuntimeError(f"FVP failed in {sub_dir} (rc={proc.returncode}): {log[-500:]}")
    m_cyc = re.search(r"PMU cycles:\s*(\d+)", log)
    ev = {int(m.group(1)): int(m.group(2)) for m in re.finditer(r"PMU counter \d+ event (\d+):\s*(\d+)", log)}
    return {
        "pmu_cycles": int(m_cyc.group(1)),
        "sram_beats": ev.get(166, 0) + ev.get(172, 0),
        "ext_beats": ev.get(85, 0) + ev.get(91, 0),
        "mac_active": ev.get(97, 0),
        "outputs": np.fromfile(out_bin, dtype=np.float32),
        "wall_s": round(dt, 1),
    }


def main():
    os.makedirs(WORK_ROOT, exist_ok=True)
    torch.manual_seed(42)
    models = [
        ("MobileBERT_4L_S512", "Full-NLP", MobileBertEncoderWrap(4), torch.randn(1, 512, 512), ["U85-256_384KB"]),
        ("MobileBERT_1L_S512", "NLP-Block", MobileBertEncoderWrap(1), torch.randn(1, 512, 512), ["U85-256_384KB", "U85-512_512KB"]),
        ("TinyLlama_2L_S512", "LLM-SwiGLU", TinyLlamaStack(2, 256, 4, 768), torch.randn(1, 512, 256), ["U85-256_384KB", "U85-512_512KB"]),
        ("MiniViT_4L_S256", "ViT-Stack", MiniViTStack(4, 192, 3, 768), torch.randn(1, 256, 192), ["U85-256_384KB", "U85-512_512KB"]),
        ("Conformer_2L_S256", "Speech-Trans", ConformerStack(2), torch.randn(1, 256, 192), ["U85-256_384KB", "U85-512_512KB"]),
    ]

    compiled = {}
    unique_jobs = {}

    for mname, cat, model, x, tier_list in models:
        print(f">>> Exporting TOSA once for {mname} ({cat})...", flush=True)
        torch.manual_seed(42)
        model = model.eval()
        x_np = x.detach().cpu().contiguous().numpy().astype(np.float32)
        tosa_dir = os.path.join(WORK_ROOT, "_tosa", mname)
        os.makedirs(tosa_dir, exist_ok=True)
        set_env({})
        spec0 = EthosUCompileSpec(
            target="ethos-u85-256",
            system_config="Ethos_U85_SYS_DRAM_Mid",
            memory_mode="Dedicated_Sram_384KB",
            config_ini=VELA_INI,
        ).dump_intermediate_artifacts_to(tosa_dir)
        q = EthosUQuantizer(spec0)
        q.set_global(get_symmetric_quantization_config(is_per_channel=True))
        prep = prepare_pt2e(torch.export.export(model, (x,), strict=True).module(), q)
        with torch.no_grad():
            prep(x)
        qmod = convert_pt2e(prep)
        edge = to_edge_transform_and_lower(
            torch.export.export(qmod, (x,), strict=True),
            partitioner=[EthosUPartitioner(spec0)],
            compile_config=EdgeCompileConfig(_check_ir_validity=False),
        )
        tosa_files = [f for f in os.listdir(tosa_dir) if f.endswith(".tosa")]
        tosa_path = os.path.join(tosa_dir, tosa_files[0])
        tosa_bytes = open(tosa_path, "rb").read()
        lm = getattr(edge.exported_program().graph_module, "lowered_module_0")

        for tname in tier_list:
            tier = TIERS[tname]
            for cname, env_ov in CONFIGS:
                sub_dir = os.path.join(WORK_ROOT, tname, mname, cname)
                os.makedirs(sub_dir, exist_ok=True)
                x_np.tofile(os.path.join(sub_dir, "input.bin"))
                set_env(env_ov)
                spec = EthosUCompileSpec(
                    target=tier["target"],
                    system_config=tier["sys_cfg"],
                    memory_mode=tier["mem_mode"],
                    config_ini=VELA_INI,
                )
                res = vela_compile(tosa_bytes, spec.compiler_flags, intermediate_path=sub_dir)
                lm._processed_bytes = res.processed_bytes
                lm._compile_specs = spec._to_list()
                et = edge.to_executorch(
                    config=ExecutorchBackendConfig(
                        extract_delegate_segments=False,
                        memory_planning_pass=MemoryPlanningPass(alloc_graph_input=False),
                    )
                )
                with open(os.path.join(sub_dir, "model.pte"), "wb") as f:
                    f.write(et.buffer)
                sc = [f for f in os.listdir(os.path.join(sub_dir, "output")) if "summary" in f and f.endswith(".csv")][0]
                srow = list(csv.DictReader(open(os.path.join(sub_dir, "output", sc))))[0]
                n_casc, n_cops = count_cascades_cli(tosa_path, tier, env_ov)
                sha = hashlib.sha256(res.processed_bytes).hexdigest()
                compiled[(tname, mname, cname)] = {
                    "cat": cat,
                    "sha": sha,
                    "sub_dir": sub_dir,
                    "sram_kb": round(float(srow["sram_memory_used"]), 1),
                    "est_cycles": int(float(srow["cycles_total"])),
                    "cascades": n_casc,
                    "casc_ops": n_cops,
                }
                dk = (tname, sha)
                if dk not in unique_jobs:
                    unique_jobs[dk] = (dk, sub_dir, tier["elf"], tier["target"], f"{tname}/{mname}/{cname}")
                print(f"  Compiled {tname:13s} | {mname:18s} | {cname:12s} | casc={n_casc:2d}({n_cops:2d}) | SRAM={compiled[(tname, mname, cname)]['sram_kb']:5.1f}KB", flush=True)

    print(f"\n>>> Running {len(unique_jobs)} unique real non-fast Corstone-320 FVP simulations across 6 workers...", flush=True)
    fvp_res = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        futs = {ex.submit(exec_fvp, j[1], j[2], j[3]): (j[0], j[4]) for j in unique_jobs.values()}
        for fut in concurrent.futures.as_completed(futs):
            dk, tag = futs[fut]
            r = fut.result()
            fvp_res[dk] = r
            print(f"  Done FVP {tag:46s} ({r['wall_s']:5.1f}s): PMU={r['pmu_cycles']:11,} ExtBeats={r['ext_beats']:10,}", flush=True)

    rows = []
    print("\n==================== REAL NON-FAST CORSTONE-320 FVP: UPSTREAM vs V2 vs V3 (FFM JOINT) ====================")
    print("%-13s %-18s %4s %10s %10s %10s %6s %6s %6s %9s %9s %7s %8s" % (
        "Tier", "Model", "Casc", "Upst_PMU", "V2_PMU", "V3_PMU", "V2Spd", "V3Spd", "V3/V2", "V2_Ext", "V3_Ext", "ExtChg%", "MaxDiff"))
    for mname, cat, _, _, tier_list in models:
        for tname in tier_list:
            c_up = compiled[(tname, mname, "Upstream")]
            c_v2 = compiled[(tname, mname, "V2_NoFold")]
            c_v3 = compiled[(tname, mname, "V3_FFM_Joint")]
            f_up = fvp_res[(tname, c_up["sha"])]
            f_v2 = fvp_res[(tname, c_v2["sha"])]
            f_v3 = fvp_res[(tname, c_v3["sha"])]
            max_diff = float(np.max(np.abs(f_v3["outputs"] - f_up["outputs"])))
            v2_spd = f_up["pmu_cycles"] / f_v2["pmu_cycles"]
            v3_spd = f_up["pmu_cycles"] / f_v3["pmu_cycles"]
            v3_vs_v2 = (f_v2["pmu_cycles"] / f_v3["pmu_cycles"] - 1.0) * 100.0
            ext_red_v3_vs_v2 = (1.0 - f_v3["ext_beats"] / max(1, f_v2["ext_beats"])) * 100.0
            ext_red_v3_vs_up = (1.0 - f_v3["ext_beats"] / max(1, f_up["ext_beats"])) * 100.0
            print("%-13s %-18s %4d %10d %10d %10d %5.2fx %5.2fx %+5.1f%% %9d %9d %+6.1f%% %8.6f" % (
                tname, mname, c_v3["cascades"], f_up["pmu_cycles"], f_v2["pmu_cycles"], f_v3["pmu_cycles"],
                v2_spd, v3_spd, v3_vs_v2, f_v2["ext_beats"], f_v3["ext_beats"], -ext_red_v3_vs_v2, max_diff))
            rows.append({
                "hw_tier": tname,
                "model": mname,
                "category": cat,
                "v2_cascades": c_v2["cascades"],
                "v3_cascades": c_v3["cascades"],
                "v3_casc_ops": c_v3["casc_ops"],
                "upstream_fvp_pmu": f_up["pmu_cycles"],
                "v2_fvp_pmu": f_v2["pmu_cycles"],
                "v3_fvp_pmu": f_v3["pmu_cycles"],
                "v2_speedup": round(v2_spd, 4),
                "v3_speedup": round(v3_spd, 4),
                "v3_vs_v2_pct": round(v3_vs_v2, 2),
                "upstream_ext_beats": f_up["ext_beats"],
                "v2_ext_beats": f_v2["ext_beats"],
                "v3_ext_beats": f_v3["ext_beats"],
                "v3_vs_v2_ext_red_pct": round(ext_red_v3_vs_v2, 2),
                "v3_vs_up_ext_red_pct": round(ext_red_v3_vs_up, 2),
                "v2_sram_kb": c_v2["sram_kb"],
                "v3_sram_kb": c_v3["sram_kb"],
                "max_abs_diff": max_diff,
            })

    out_csv = os.path.join(SCRIPT_DIR, "fvp_v3_ffm_joint_transformers.csv")
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("\nSaved V3 FFM Joint FVP CSV:", out_csv, flush=True)


if __name__ == "__main__":
    main()
