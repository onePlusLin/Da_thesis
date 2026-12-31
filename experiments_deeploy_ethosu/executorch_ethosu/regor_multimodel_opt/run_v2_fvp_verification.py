"""Real Non-Fast Corstone-320 FVP Verification for V2 Upgrades:
  - Pass 2 V2 (REGOR_OPT_REDUCE=2): Hardware-Calibrated Cost Model (C_AO=8, U_C=16) +
                                    Idempotent Tail-Padding for Non-Divisible / Prime K (e.g., K=197)
  - Pass 3 V2 (REGOR_OPT_PACK=2):   Capacity-Aware Unchaining (50% SRAM, zero 192 KiB magic number)
  - Pass 5    (REGOR_OPT_RESIDENCY=1): LoopTree-Guided Global Per-Tensor Weight Residency
                                       (Bidirectional Shared-Weight Coalescing + Multi-Refetch Residency)

Part 1: Standalone Reduction Micro-Benchmark on Real FVP (K = 128, 196, 197 [prime], 256, 512)
        Comparing Upstream vs v1 Heuristic vs V2 Calibrated + Bit-Exact verification!
Part 2: 7 Full-Size Large Models x 3 High-Capacity Tiers (1MB / 2MB / 3.75MB) on Real FVP
        Comparing Upstream vs Old_Core4 (v1) vs New_V2 (calibrated + residency + capacity-aware pack),
        reusing archived Upstream/Old_Core4 FVP baselines & TOSA cache for fast turnaround!
"""
import concurrent.futures
import csv
import hashlib
import os
import re
import subprocess
import sys
import time
import numpy as np
import timm
import torch
import torch.nn as nn
import torchvision.models as tvm

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
from export_multimodel_tosa import MobileBertEncoderWrap, TinyLlamaStack

from executorch.backends.arm.arm_vela import vela_compile
from executorch.backends.arm.ethosu import EthosUCompileSpec, EthosUPartitioner
from executorch.backends.arm.quantizer import EthosUQuantizer, get_symmetric_quantization_config
from executorch.exir import EdgeCompileConfig, ExecutorchBackendConfig, to_edge_transform_and_lower
from executorch.exir.passes import MemoryPlanningPass
from torchao.quantization.pt2e.quantize_pt2e import convert_pt2e, prepare_pt2e

ET_ROOT = "/home/zj/Apps/executorch"
RUN_FVP_SH = f"{ET_ROOT}/backends/arm/scripts/run_fvp.sh"
VELA_INI = os.path.join(SCRIPT_DIR, "vela_u85_large_sram.ini")
PREV_ROOT = "/tmp/fvp_large_models_diag"
WORK_ROOT = "/tmp/fvp_v2_verify"

TIERS = {
    "U85-1024_1MB": {
        "target": "ethos-u85-1024",
        "sys_cfg": "Ethos_U85_SYS_DRAM_High",
        "mem_mode": "Dedicated_Sram_1MB",
        "elf": f"{ET_ROOT}/arm_test/ethos-u85-1024_1mb_semihosting/cmake-out/arm_executor_runner",
    },
    "U85-1024_2MB": {
        "target": "ethos-u85-1024",
        "sys_cfg": "Ethos_U85_SYS_DRAM_High",
        "mem_mode": "Dedicated_Sram_2MB",
        "elf": f"{ET_ROOT}/arm_test/ethos-u85-1024_2mb_semihosting/cmake-out/arm_executor_runner",
    },
    "U85-2048_3840KB": {
        "target": "ethos-u85-2048",
        "sys_cfg": "Ethos_U85_SYS_DRAM_High",
        "mem_mode": "Dedicated_Sram_3840KB",
        "elf": f"{ET_ROOT}/arm_test/ethos-u85-2048_3840kb_semihosting/cmake-out/arm_executor_runner",
    },
}

U85_256_ELF = f"{ET_ROOT}/arm_test/ethos-u85-256_semihosting/cmake-out/arm_executor_runner"


def set_env(ov):
    for k in ["REGOR_OPT_RESCALE", "REGOR_OPT_REDUCE", "REGOR_OPT_PACK", "REGOR_OPT_CASC", "REGOR_OPT_FOLD", "REGOR_OPT_RESIDENCY"]:
        os.environ[k] = ov.get(k, "0")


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


class ReduceMaxOnly(nn.Module):
    def forward(self, x):
        return torch.amax(x, dim=-1, keepdim=True)


def run_part1_reduce_micro():
    print(">>> [Part 1] Real FVP Reduction Micro-Benchmark (K=128, 196, 197 [prime!], 256, 512)...", flush=True)
    rows = []
    jobs = []
    meta = {}
    for K in [128, 196, 197, 256, 512]:
        torch.manual_seed(42)
        mod = ReduceMaxOnly().eval()
        x = torch.randn(1, 4, K, K)
        x_np = x.contiguous().numpy().astype(np.float32)
        base_dir = os.path.join(WORK_ROOT, "reduce_micro", f"K{K}_base")
        os.makedirs(base_dir, exist_ok=True)
        set_env({})
        spec = EthosUCompileSpec(target="ethos-u85-256", system_config="Ethos_U85_SYS_DRAM_Mid", memory_mode="Dedicated_Sram_384KB").dump_intermediate_artifacts_to(base_dir)
        q = EthosUQuantizer(spec)
        q.set_global(get_symmetric_quantization_config(is_per_channel=True))
        prep = prepare_pt2e(torch.export.export(mod, (x,), strict=True).module(), q)
        with torch.no_grad():
            prep(x)
        qmod = convert_pt2e(prep)
        edge = to_edge_transform_and_lower(torch.export.export(qmod, (x,), strict=True), partitioner=[EthosUPartitioner(spec)], compile_config=EdgeCompileConfig(_check_ir_validity=False))
        tosa_bytes = open(os.path.join(base_dir, "out.tosa"), "rb").read()
        for cname, ov in [("0_Upstream", {}), ("1_v1_Heuristic", {"REGOR_OPT_REDUCE": "1"}), ("2_v2_Calibrated", {"REGOR_OPT_REDUCE": "2"})]:
            sub_dir = os.path.join(WORK_ROOT, "reduce_micro", f"K{K}_{cname}")
            os.makedirs(sub_dir, exist_ok=True)
            x_np.tofile(os.path.join(sub_dir, "input.bin"))
            set_env(ov)
            s2 = EthosUCompileSpec(target="ethos-u85-256", system_config="Ethos_U85_SYS_DRAM_Mid", memory_mode="Dedicated_Sram_384KB")
            res = vela_compile(tosa_bytes, s2.compiler_flags, intermediate_path=sub_dir)
            lm = getattr(edge.exported_program().graph_module, "lowered_module_0")
            lm._processed_bytes = res.processed_bytes
            et = edge.to_executorch(config=ExecutorchBackendConfig(extract_delegate_segments=False, memory_planning_pass=MemoryPlanningPass(alloc_graph_input=False)))
            with open(os.path.join(sub_dir, "model.pte"), "wb") as f:
                f.write(et.buffer)
            sc = [f for f in os.listdir(os.path.join(sub_dir, "output")) if "summary" in f and f.endswith(".csv")][0]
            rcyc = int(float(list(csv.DictReader(open(os.path.join(sub_dir, "output", sc))))[0]["cycles_total"]))
            key = (K, cname)
            meta[key] = (sub_dir, rcyc)
            jobs.append((key, sub_dir, U85_256_ELF, "ethos-u85-256"))

    fvp_res = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        futs = {ex.submit(exec_fvp, j[1], j[2], j[3]): j[0] for j in jobs}
        for fut in concurrent.futures.as_completed(futs):
            k = futs[fut]
            fvp_res[k] = fut.result()

    print("\n=== [PART 1] REAL FVP REDUCTION MICRO-BENCHMARK (Ethos-U85-256 / 384KB) ===")
    print("%-5s %-18s %10s %7s %9s %9s %8s %8s" % ("K", "Config", "FVP_PMU", "Spd", "ExtBeats", "SRAMBeats", "VelaCyc", "MaxDiff"))
    print("-" * 82)
    for K in [128, 196, 197, 256, 512]:
        br = fvp_res[(K, "0_Upstream")]
        for cname in ["0_Upstream", "1_v1_Heuristic", "2_v2_Calibrated"]:
            r = fvp_res[(K, cname)]
            spd = br["pmu_cycles"] / r["pmu_cycles"]
            md = float(np.max(np.abs(r["outputs"] - br["outputs"])))
            rcyc = meta[(K, cname)][1]
            print("%-5d %-18s %10d %6.2fx %9d %9d %8d %8.6f" % (
                K, cname, r["pmu_cycles"], spd, r["ext_beats"], r["sram_beats"], rcyc, md))
            rows.append({
                "K": K, "config": cname, "fvp_pmu_cycles": r["pmu_cycles"], "fvp_speedup": round(spd, 4),
                "fvp_ext_beats": r["ext_beats"], "fvp_sram_beats": r["sram_beats"], "vela_cycles": rcyc,
                "max_abs_diff": round(md, 8),
            })
        print("-" * 82)
    out_csv = os.path.join(SCRIPT_DIR, "fvp_v2_reduce_calibration_micro.csv")
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("Saved Part 1 CSV:", out_csv, flush=True)


def run_part2_large_models():
    print("\n>>> [Part 2] Real FVP Verification of V2 (Calibrated Reduce + Residency + Capacity Pack) on 7 Large Models...", flush=True)
    # Load previous Upstream & Old_Core4 results from archived CSV
    prev_csv = os.path.join(SCRIPT_DIR, "diag_large_models_1mb_2mb_3840kb_fvp.csv")
    prev_map = {}
    for r in csv.DictReader(open(prev_csv)):
        prev_map[(r["hw_tier"], r["model"], r["config"])] = r

    torch.manual_seed(42)
    models = [
        ("DeiT_Tiny_12L_S197", "Full-ViT", timm.create_model("deit_tiny_patch16_224", pretrained=False), torch.randn(1, 3, 224, 224)),
        ("MobileViT_XXS_256", "Full-Hybrid", timm.create_model("mobilevit_xxs", pretrained=False), torch.randn(1, 3, 256, 256)),
        ("Llama_4L_D512_S256", "Large-LLM", TinyLlamaStack(4, 512, 8, 1376), torch.randn(1, 256, 512)),
        ("MobileBERT_4L_S512", "Large-NLP", MobileBertEncoderWrap(4), torch.randn(1, 512, 512)),
        ("MobileNetV2_100_224", "Full-CNN", tvm.mobilenet_v2(weights=None, width_mult=1.0), torch.randn(1, 3, 224, 224)),
        ("ResNet18_224", "Full-CNN", tvm.resnet18(weights=None), torch.randn(1, 3, 224, 224)),
        ("EfficientNet_B0_224", "Full-CNN", tvm.efficientnet_b0(weights=None), torch.randn(1, 3, 224, 224)),
    ]

    v2_env = {"REGOR_OPT_RESCALE": "1", "REGOR_OPT_REDUCE": "2", "REGOR_OPT_PACK": "2", "REGOR_OPT_CASC": "1", "REGOR_OPT_RESIDENCY": "1"}
    v2_jobs = {}
    compiled_v2 = {}

    for name, cat, model, x in models:
        x_np = x.detach().cpu().contiguous().numpy().astype(np.float32)
        # Re-export edge once to wrap fast Vela binaries into valid .pte matching cached TOSA
        torch.manual_seed(42)
        model = model.eval()
        set_env({})
        spec0 = EthosUCompileSpec(target="ethos-u85-1024", system_config="Ethos_U85_SYS_DRAM_High", memory_mode="Dedicated_Sram_1MB", config_ini=VELA_INI)
        q = EthosUQuantizer(spec0)
        q.set_global(get_symmetric_quantization_config(is_per_channel=True))
        prep = prepare_pt2e(torch.export.export(model, (x,), strict=True).module(), q)
        with torch.no_grad():
            prep(x)
        qmod = convert_pt2e(prep)
        edge = to_edge_transform_and_lower(torch.export.export(qmod, (x,), strict=True), partitioner=[EthosUPartitioner(spec0)], compile_config=EdgeCompileConfig(_check_ir_validity=False))
        tosa_bytes = open(os.path.join(PREV_ROOT, "_tosa_cache", name, "out.tosa"), "rb").read()
        lm = getattr(edge.exported_program().graph_module, "lowered_module_0")

        for tier_name, tier in TIERS.items():
            sub_dir = os.path.join(WORK_ROOT, "large_v2", tier_name, name)
            os.makedirs(sub_dir, exist_ok=True)
            x_np.tofile(os.path.join(sub_dir, "input.bin"))
            set_env(v2_env)
            spec = EthosUCompileSpec(target=tier["target"], system_config=tier["sys_cfg"], memory_mode=tier["mem_mode"], config_ini=VELA_INI)
            res = vela_compile(tosa_bytes, spec.compiler_flags, intermediate_path=sub_dir)
            lm._processed_bytes = res.processed_bytes
            lm._compile_specs = spec._to_list()
            et = edge.to_executorch(config=ExecutorchBackendConfig(extract_delegate_segments=False, memory_planning_pass=MemoryPlanningPass(alloc_graph_input=False)))
            with open(os.path.join(sub_dir, "model.pte"), "wb") as f:
                f.write(et.buffer)
            sc = [f for f in os.listdir(os.path.join(sub_dir, "output")) if "summary" in f and f.endswith(".csv")][0]
            srow = list(csv.DictReader(open(os.path.join(sub_dir, "output", sc))))[0]
            sha = hashlib.sha256(res.processed_bytes).hexdigest()
            compiled_v2[(tier_name, name)] = (sha, sub_dir, int(float(srow["cycles_total"])), round(float(srow["dram_total_bytes"]) / 1048576, 2), round(float(srow["sram_memory_used"]), 1))
            dk = (tier_name, sha)
            if dk not in v2_jobs:
                v2_jobs[dk] = (dk, sub_dir, tier["elf"], tier["target"])
        print(f"  Compiled V2 for {name:20s} across 3 tiers", flush=True)

    print(f">>> Running {len(v2_jobs)} unique real non-fast Corstone-320 FVP simulations for V2 across 6 workers...", flush=True)
    fvp_v2 = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        futs = {ex.submit(exec_fvp, j[1], j[2], j[3]): j[0] for j in v2_jobs.values()}
        for fut in concurrent.futures.as_completed(futs):
            k = futs[fut]
            res = fut.result()
            fvp_v2[k] = res
            print(f"  Done FVP V2 {k[0]:16s} sha={k[1][:8]} ({res['wall_s']:5.1f}s): PMU={res['pmu_cycles']:11,} ExtBeats={res['ext_beats']:10,}", flush=True)

    out_rows = []
    print("\n================ [PART 2] LARGE-MODEL REAL FVP: UPSTREAM vs OLD_CORE4 vs NEW_V2 ================")
    for tier_name in TIERS:
        print(f"\n=== {tier_name} ===")
        print("%-20s %10s %10s %10s %6s %6s %9s %9s %7s %8s" % (
            "Model", "Upst_PMU", "OldC4_PMU", "NewV2_PMU", "OldSpd", "V2Spd", "Upst_Ext", "V2_Ext", "V2Ext%", "MaxDiff"))
        print("-" * 114)
        for name, cat, _, _ in models:
            up = prev_map[(tier_name, name, "0_Upstream_ActFirst")]
            oc = prev_map[(tier_name, name, "2_Core4_WeightFirst")]
            sha, sub_dir, rcyc, rdram, rsram = compiled_v2[(tier_name, name)]
            r = fvp_v2[(tier_name, sha)]
            up_pmu = int(up["fvp_pmu_cycles"])
            oc_pmu = int(oc["fvp_pmu_cycles"])
            up_ext = int(up["fvp_ext_beats"])
            v2_spd = up_pmu / r["pmu_cycles"]
            oc_spd = up_pmu / oc_pmu
            v2_ext_red = (1.0 - r["ext_beats"] / up_ext) * 100.0 if up_ext else 0.0
            # Bit-exact check against archived Upstream out-0.bin
            up_bin = os.path.join(PREV_ROOT, tier_name, name, "0_Upstream_ActFirst", "out-0.bin")
            md = float(np.max(np.abs(r["outputs"] - np.fromfile(up_bin, dtype=np.float32)))) if os.path.exists(up_bin) else -1.0
            print("%-20s %10d %10d %10d %5.2fx %5.2fx %9d %9d %+6.1f%% %8.6f" % (
                name, up_pmu, oc_pmu, r["pmu_cycles"], oc_spd, v2_spd, up_ext, r["ext_beats"], v2_ext_red, md))
            out_rows.append({
                "hw_tier": tier_name, "model": name, "category": cat,
                "upstream_fvp_pmu": up_pmu, "old_core4_fvp_pmu": oc_pmu, "new_v2_fvp_pmu": r["pmu_cycles"],
                "old_core4_speedup": round(oc_spd, 4), "new_v2_speedup": round(v2_spd, 4),
                "v2_vs_old_core4_pct": round((oc_pmu / r["pmu_cycles"] - 1.0) * 100.0, 2),
                "upstream_ext_beats": up_ext, "old_core4_ext_beats": int(oc["fvp_ext_beats"]), "new_v2_ext_beats": r["ext_beats"],
                "new_v2_ext_red_pct": round(v2_ext_red, 2),
                "new_v2_sram_kb": rsram, "max_abs_diff": round(md, 8),
            })
        print("-" * 114)

    out_csv = os.path.join(SCRIPT_DIR, "fvp_v2_large_models_1mb_2mb_3840kb.csv")
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        w.writeheader()
        w.writerows(out_rows)
    print("Saved Part 2 CSV:", out_csv, flush=True)


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    if mode in ("all", "part1"):
        run_part1_reduce_micro()
    if mode in ("all", "part2"):
        run_part2_large_models()
