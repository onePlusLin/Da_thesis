"""Full Real Arm Corstone-320 FVP Suite:
  Part A: 8 Unmodified Models x 5 Progressive Pass Ablation (Ethos-U85-256 / 384 KiB SRAM)
  Part B: 3 Hardware Tiers (U85-128/256KB, U85-256/384KB, U85-512/512KB) x 6 Architectures

Uses parallel FVP workers (6x speedup) and SHA-256 binary deduplication (never re-simulates
an identical .pte binary for the same target/ELF, preserving 100% exact FVP PMU measurements).
"""
import concurrent.futures
import csv
import hashlib
import math
import os
import re
import subprocess
import sys
import numpy as np
import torch
import torchvision.models as tvm

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
from export_multimodel_tosa import (
    ConformerStack,
    MiniViTStack,
    MobileBertEncoderWrap,
    MobileViTStage,
    TinyLlamaStack,
)

from executorch.backends.arm.ethosu import EthosUCompileSpec, EthosUPartitioner
from executorch.backends.arm.quantizer import EthosUQuantizer, get_symmetric_quantization_config
from executorch.exir import EdgeCompileConfig, ExecutorchBackendConfig, to_edge_transform_and_lower
from executorch.exir.passes import MemoryPlanningPass
from torchao.quantization.pt2e.quantize_pt2e import convert_pt2e, prepare_pt2e

ET_ROOT = "/home/zj/Apps/executorch"
RUN_FVP_SH = f"{ET_ROOT}/backends/arm/scripts/run_fvp.sh"
WORK_ROOT = "/tmp/fvp_full_suite"

HW_TIERS = {
    "U85-128_256KB": {
        "target": "ethos-u85-128",
        "mem_mode": "Dedicated_Sram_256KB",
        "elf": f"{ET_ROOT}/arm_test/ethos-u85-128_256kb_semihosting/cmake-out/arm_executor_runner",
    },
    "U85-256_384KB": {
        "target": "ethos-u85-256",
        "mem_mode": "Dedicated_Sram_384KB",
        "elf": f"{ET_ROOT}/arm_test/ethos-u85-256_semihosting/cmake-out/arm_executor_runner",
    },
    "U85-512_512KB": {
        "target": "ethos-u85-512",
        "mem_mode": "Dedicated_Sram_512KB",
        "elf": f"{ET_ROOT}/arm_test/ethos-u85-512_512kb_semihosting/cmake-out/arm_executor_runner",
    },
}

ABLATION_CFGS = [
    ("0_Upstream", {}),
    ("1_+Pass1_Rescale", {"REGOR_OPT_RESCALE": "1"}),
    ("2_+Pass1+2_Reduce", {"REGOR_OPT_RESCALE": "1", "REGOR_OPT_REDUCE": "1"}),
    ("3_+Pass3+4_PackCasc", {"REGOR_OPT_PACK": "1", "REGOR_OPT_CASC": "1"}),
    ("4_Core4_All", {"REGOR_OPT_RESCALE": "1", "REGOR_OPT_REDUCE": "1", "REGOR_OPT_PACK": "1", "REGOR_OPT_CASC": "1"}),
]


def set_env(ov):
    for k in ["REGOR_OPT_RESCALE", "REGOR_OPT_REDUCE", "REGOR_OPT_PACK", "REGOR_OPT_CASC", "REGOR_OPT_FOLD"]:
        os.environ[k] = ov.get(k, "0")


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na == 0.0 or nb == 0.0:
        return 1.0 if na == nb else 0.0
    return float(np.dot(a, b) / (na * nb))


def quantize_model(model, x, target, mem_mode):
    torch.manual_seed(42)
    model = model.eval()
    with torch.no_grad():
        fp32_out = model(x).detach().cpu().float().numpy().reshape(-1)
    spec = EthosUCompileSpec(
        target=target,
        system_config="Ethos_U85_SYS_DRAM_Mid",
        memory_mode=mem_mode,
    )
    q = EthosUQuantizer(spec)
    q.set_global(get_symmetric_quantization_config(is_per_channel=True))
    prep = prepare_pt2e(torch.export.export(model, (x,), strict=True).module(), q)
    with torch.no_grad():
        prep(x)
    quantized = convert_pt2e(prep)
    return quantized, fp32_out


def compile_pte(quantized, x, x_np, out_dir, target, mem_mode, env_ov):
    os.makedirs(out_dir, exist_ok=True)
    x_np.tofile(os.path.join(out_dir, "input.bin"))
    set_env(env_ov)
    spec = EthosUCompileSpec(
        target=target,
        system_config="Ethos_U85_SYS_DRAM_Mid",
        memory_mode=mem_mode,
    ).dump_intermediate_artifacts_to(out_dir)
    edge = to_edge_transform_and_lower(
        torch.export.export(quantized, (x,), strict=True),
        partitioner=[EthosUPartitioner(spec)],
        compile_config=EdgeCompileConfig(_check_ir_validity=False),
    )
    et = edge.to_executorch(
        config=ExecutorchBackendConfig(
            extract_delegate_segments=False,
            memory_planning_pass=MemoryPlanningPass(alloc_graph_input=False),
        )
    )
    pte_path = os.path.join(out_dir, "model.pte")
    with open(pte_path, "wb") as f:
        f.write(et.buffer)
    sha = hashlib.sha256(et.buffer).hexdigest()

    # Parse Regor summary CSV for reference
    sum_csv = [f for f in os.listdir(os.path.join(out_dir, "output")) if f.endswith(".csv") and "summary" in f][0]
    row = list(csv.DictReader(open(os.path.join(out_dir, "output", sum_csv))))[0]
    regor_cyc = int(float(row["cycles_total"]))
    regor_dram_mb = round(float(row["dram_total_bytes"]) / (1024 * 1024), 2)
    return sha, regor_cyc, regor_dram_mb


def exec_fvp_job(job):
    """Execute one FVP run (called inside ThreadPoolExecutor)."""
    key, sub_dir, elf, target = job
    out_bin = os.path.join(sub_dir, "out-0.bin")
    if os.path.exists(out_bin):
        os.remove(out_bin)
    cmd = [
        RUN_FVP_SH,
        f"--elf={elf}",
        f"--target={target}",
        "--timeout=600",
        f"--semihosting-cwd={sub_dir}",
        "--semihosting-cmd-line=arm_executor_runner -m model.pte -i input.bin -o out",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    log = proc.stdout + "\n" + proc.stderr
    with open(os.path.join(sub_dir, "fvp.log"), "w") as f:
        f.write(log)
    if proc.returncode != 0 or not os.path.exists(out_bin):
        raise RuntimeError(f"FVP failed for {key} (rc={proc.returncode})")

    m_cyc = re.search(r"PMU cycles:\s*(\d+)", log)
    ev = {int(m.group(1)): int(m.group(2)) for m in re.finditer(r"PMU counter \d+ event (\d+):\s*(\d+)", log)}
    out_arr = np.fromfile(out_bin, dtype=np.float32)
    return key, {
        "pmu_cycles": int(m_cyc.group(1)),
        "sram_rd": ev.get(166, 0),
        "sram_wr": ev.get(172, 0),
        "ext_rd": ev.get(85, 0),
        "ext_wr": ev.get(91, 0),
        "mac_active": ev.get(97, 0),
        "wd_active": ev.get(178, 0),
        "outputs": out_arr,
    }


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    torch.manual_seed(42)

    all_models = [
        ("MobileBERT_1L_S128", "NLP-Transformer", MobileBertEncoderWrap(1), torch.randn(1, 128, 512)),
        ("MobileBERT_1L_S256", "NLP-Transformer", MobileBertEncoderWrap(1), torch.randn(1, 256, 512)),
        ("MobileBERT_1L_S512", "NLP-Transformer", MobileBertEncoderWrap(1), torch.randn(1, 512, 512)),
        ("MiniViT_2L_S196", "Vision-Transformer", MiniViTStack(2, 256, 4, 1024), torch.randn(1, 196, 256)),
        ("TinyLlama_SwiGLU_2L_S256", "Edge-LLM", TinyLlamaStack(2, 256, 4, 768), torch.randn(1, 256, 256)),
        ("Conformer_2L_S256", "Speech-Hybrid", ConformerStack(2), torch.randn(1, 256, 192)),
        ("MobileViT_Stage_S256", "Vision-Hybrid", MobileViTStage(96, 144, 576, 2), torch.randn(1, 96, 16, 16)),
        ("MobileNetV2_050_160", "Pure-CNN", tvm.mobilenet_v2(weights=None, width_mult=0.5), torch.randn(1, 3, 160, 160)),
    ]

    hw_model_names = {
        "MobileBERT_1L_S256", "MiniViT_2L_S196", "TinyLlama_SwiGLU_2L_S256",
        "Conformer_2L_S256", "MobileViT_Stage_S256", "MobileNetV2_050_160",
    }

    # ---------------- PART A: 8-Model Per-Pass Real FVP Ablation ----------------
    if mode in ("all", "ablation"):
        print(">>> [Part A] Compiling 8 models x 5 ablation configs (Ethos-U85-256 / 384 KiB)...", flush=True)
        tier = HW_TIERS["U85-256_384KB"]
        compiled = {}   # (model, cfg) -> (sha, regor_cyc, regor_dram_mb, sub_dir)
        fp32_refs = {}
        unique_jobs = {}  # (target, sha) -> (key, sub_dir, elf, target)

        for name, cat, model, x in all_models:
            x_np = x.detach().cpu().contiguous().numpy().astype(np.float32)
            q_mod, fp32_out = quantize_model(model, x, tier["target"], tier["mem_mode"])
            fp32_refs[name] = fp32_out
            for cfg_name, ov in ABLATION_CFGS:
                sub_dir = os.path.join(WORK_ROOT, "ablation", name, cfg_name)
                sha, rcyc, rdram = compile_pte(q_mod, x, x_np, sub_dir, tier["target"], tier["mem_mode"], ov)
                compiled[(name, cfg_name)] = (sha, rcyc, rdram, sub_dir)
                dedup_key = (tier["target"], sha)
                if dedup_key not in unique_jobs:
                    unique_jobs[dedup_key] = (dedup_key, sub_dir, tier["elf"], tier["target"])
            print(f"  Compiled {name}", flush=True)

        print(f">>> [Part A] Running {len(unique_jobs)} unique real Corstone-320 FVP simulations across 6 workers...", flush=True)
        fvp_results = {}
        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
            futs = [ex.submit(exec_fvp_job, j) for j in unique_jobs.values()]
            for fut in concurrent.futures.as_completed(futs):
                k, res = fut.result()
                fvp_results[k] = res
                print(f"  Done FVP {k[0]} sha={k[1][:8]}: PMU={res['pmu_cycles']:,}", flush=True)

        rows = []
        print("\n================ [PART A] REAL CORSTONE-320 FVP PER-PASS ABLATION ================")
        print("%-25s %-20s %10s %7s %10s %8s %9s %7s" % (
            "Model", "Config", "FVP_PMU", "FVP_Spd", "ExtBeats", "ExtRed%", "MaxDiff", "Exact%"))
        print("-" * 104)
        for name, cat, _, _ in all_models:
            base_sha = compiled[(name, "0_Upstream")][0]
            base_res = fvp_results[(tier["target"], base_sha)]
            base_cyc = base_res["pmu_cycles"]
            base_ext = base_res["ext_rd"] + base_res["ext_wr"]
            base_out = base_res["outputs"]
            for cfg_name, _ in ABLATION_CFGS:
                sha, rcyc, rdram, _ = compiled[(name, cfg_name)]
                res = fvp_results[(tier["target"], sha)]
                cyc = res["pmu_cycles"]
                ext = res["ext_rd"] + res["ext_wr"]
                spd = base_cyc / cyc
                ext_red = (1.0 - ext / base_ext) * 100.0 if base_ext else 0.0
                diff = np.abs(res["outputs"] - base_out)
                max_diff = float(np.max(diff))
                exact_pct = float(100.0 * np.mean(diff == 0.0))
                cos_fp32 = cosine_sim(res["outputs"], fp32_refs[name])
                print("%-25s %-20s %10d %6.2fx %10d %+7.1f%% %9.6f %6.2f%%" % (
                    name, cfg_name, cyc, spd, ext, ext_red, max_diff, exact_pct))
                rows.append({
                    "model": name,
                    "category": cat,
                    "config": cfg_name,
                    "fvp_pmu_cycles": cyc,
                    "fvp_speedup": round(spd, 4),
                    "fvp_ext_dram_beats": ext,
                    "fvp_ext_dram_reduction_pct": round(ext_red, 2),
                    "fvp_sram_beats": res["sram_rd"] + res["sram_wr"],
                    "fvp_mac_active": res["mac_active"],
                    "regor_cycles": rcyc,
                    "regor_dram_mb": rdram,
                    "max_abs_diff": round(max_diff, 8),
                    "bit_exact_pct": round(exact_pct, 4),
                    "cos_vs_fp32": round(cos_fp32, 6),
                })
            print("-" * 104)

        out_a = os.path.join(SCRIPT_DIR, "fvp_ablation_8models_u85_256_384kb.csv")
        with open(out_a, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print("Saved Part A CSV:", out_a, flush=True)

    # ---------------- PART B: 3-Tier Cross-Hardware Real FVP Sweep ----------------
    if mode in ("all", "hw"):
        print("\n>>> [Part B] Compiling 3 hardware tiers x 6 models (Upstream vs Core4)...", flush=True)
        hw_compiled = {}
        hw_jobs = {}
        hw_fp32 = {}
        hw_models = [m for m in all_models if m[0] in hw_model_names]

        for tier_name, tier in HW_TIERS.items():
            for name, cat, model, x in hw_models:
                x_np = x.detach().cpu().contiguous().numpy().astype(np.float32)
                q_mod, fp32_out = quantize_model(model, x, tier["target"], tier["mem_mode"])
                hw_fp32[(tier_name, name)] = fp32_out
                for tag, ov in [("base", {}), ("core4", {"REGOR_OPT_RESCALE": "1", "REGOR_OPT_REDUCE": "1", "REGOR_OPT_PACK": "1", "REGOR_OPT_CASC": "1"})]:
                    sub_dir = os.path.join(WORK_ROOT, "hw", tier_name, name, tag)
                    sha, rcyc, rdram = compile_pte(q_mod, x, x_np, sub_dir, tier["target"], tier["mem_mode"], ov)
                    hw_compiled[(tier_name, name, tag)] = (sha, rcyc, rdram, sub_dir)
                    dk = (tier_name, sha)
                    if dk not in hw_jobs:
                        hw_jobs[dk] = (dk, sub_dir, tier["elf"], tier["target"])
            print(f"  Compiled tier {tier_name}", flush=True)

        print(f">>> [Part B] Running {len(hw_jobs)} unique real Corstone-320 FVP simulations across 6 workers...", flush=True)
        hw_res = {}
        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
            futs = [ex.submit(exec_fvp_job, j) for j in hw_jobs.values()]
            for fut in concurrent.futures.as_completed(futs):
                k, res = fut.result()
                hw_res[k] = res
                print(f"  Done FVP {k[0]} sha={k[1][:8]}: PMU={res['pmu_cycles']:,}", flush=True)

        hw_rows = []
        print("\n================ [PART B] REAL CORSTONE-320 FVP CROSS-HARDWARE SWEEP ================")
        for tier_name, tier in HW_TIERS.items():
            print(f"=== {tier_name} ({tier['target']} / {tier['mem_mode']}) ===")
            spds = []
            for name, cat, _, _ in hw_models:
                b_sha, b_rc, b_rd, _ = hw_compiled[(tier_name, name, "base")]
                o_sha, o_rc, o_rd, _ = hw_compiled[(tier_name, name, "core4")]
                br = hw_res[(tier_name, b_sha)]
                or_ = hw_res[(tier_name, o_sha)]
                spd = br["pmu_cycles"] / or_["pmu_cycles"]
                b_ext = br["ext_rd"] + br["ext_wr"]
                o_ext = or_["ext_rd"] + or_["ext_wr"]
                ext_red = (1.0 - o_ext / b_ext) * 100.0 if b_ext else 0.0
                diff = np.abs(br["outputs"] - or_["outputs"])
                md = float(np.max(diff))
                ep = float(100.0 * np.mean(diff == 0.0))
                if cat != "Pure-CNN":
                    spds.append(spd)
                print("  %-25s FVP %10d -> %10d (%5.2fx)  ExtBeats %8d -> %8d (%+5.1f%%)  MaxDiff=%.6f" % (
                    name, br["pmu_cycles"], or_["pmu_cycles"], spd, b_ext, o_ext, ext_red, md))
                hw_rows.append({
                    "hw_tier": tier_name,
                    "accelerator": tier["target"],
                    "memory_mode": tier["mem_mode"],
                    "model": name,
                    "category": cat,
                    "base_fvp_pmu_cycles": br["pmu_cycles"],
                    "opt_fvp_pmu_cycles": or_["pmu_cycles"],
                    "fvp_speedup": round(spd, 4),
                    "base_ext_dram_beats": b_ext,
                    "opt_ext_dram_beats": o_ext,
                    "ext_dram_reduction_pct": round(ext_red, 2),
                    "base_mac_active": br["mac_active"],
                    "opt_mac_active": or_["mac_active"],
                    "base_regor_cycles": b_rc,
                    "opt_regor_cycles": o_rc,
                    "max_abs_diff": round(md, 8),
                    "bit_exact_pct": round(ep, 4),
                })
            gm = math.exp(sum(math.log(x) for x in spds) / len(spds))
            print(f"  >> 5-Transformer Real FVP Geomean: {gm:.4f}x")

        out_b = os.path.join(SCRIPT_DIR, "fvp_cross_hardware_sweep.csv")
        with open(out_b, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(hw_rows[0].keys()))
            w.writeheader()
            w.writerows(hw_rows)
        print("Saved Part B CSV:", out_b, flush=True)


if __name__ == "__main__":
    main()
