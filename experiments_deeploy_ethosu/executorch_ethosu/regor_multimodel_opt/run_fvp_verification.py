"""Real Arm Corstone-320 FVP (Cortex-M85 + Ethos-U85-256) bit-exactness & hardware PMU verification.

Exports unmodified PyTorch models with identical quantized weights & inputs under:
  1) Upstream Arm Regor 5.3.0 (all REGOR_OPT_* = 0)
  2) Core4 Optimized Regor (RESCALE=1, REDUCE=1, PACK=1, CASC=1)
Runs both .pte binaries on real FVP_Corstone_SSE-320 (semihosting mode), reads lossless
raw float32 binary outputs (out-0.bin) and real hardware Ethos-U85 PMU cycle counters, and compares:
  - Core4 FVP vs Upstream FVP (bit-exact match %, max_abs_diff, mean_abs_diff, cosine similarity)
  - Core4 FVP vs PyTorch FP32 reference & quantized eager reference
  - Real FVP Ethos-U85 PMU hardware cycles (Upstream vs Core4 speedup)
"""
import csv
import os
import re
import subprocess
import sys
import numpy as np
import torch
import torch.nn as nn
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
ELF_PATH = f"{ET_ROOT}/arm_test/ethos-u85-256_semihosting/cmake-out/arm_executor_runner"
RUN_FVP_SH = f"{ET_ROOT}/backends/arm/scripts/run_fvp.sh"
WORK_DIR = "/tmp/fvp_verify_runs"
OUT_CSV = os.path.join(SCRIPT_DIR, "fvp_corstone320_verification.csv")


class MobileBert4xFFN2D(nn.Module):
    """2D-folded 4x FFN residual chain ([1, 128, 64, 8]) to verify real 4-cascade PACK+CASC on FVP."""
    def __init__(self, d_in=128, d_mid=512, n_blocks=4):
        super().__init__()
        self.fc1 = nn.ModuleList([nn.Conv2d(d_in, d_mid, 1) for _ in range(n_blocks)])
        self.fc2 = nn.ModuleList([nn.Conv2d(d_mid, d_in, 1) for _ in range(n_blocks)])

    def forward(self, x):
        for f1, f2 in zip(self.fc1, self.fc2):
            x = x + f2(torch.relu(f1(x)))
        return x


def set_regor_env(opt_enabled: bool):
    val = "1" if opt_enabled else "0"
    for k in ["REGOR_OPT_RESCALE", "REGOR_OPT_REDUCE", "REGOR_OPT_PACK", "REGOR_OPT_CASC"]:
        os.environ[k] = val
    os.environ["REGOR_OPT_FOLD"] = "0"


def export_pte_pair(name: str, model: nn.Module, x: torch.Tensor):
    """Quantize once, then lower twice (Upstream vs Core4) into paired .pte files + raw input.bin."""
    model_dir = os.path.join(WORK_DIR, name)
    os.makedirs(model_dir, exist_ok=True)

    torch.manual_seed(42)
    model = model.eval()
    x_np = x.detach().cpu().contiguous().numpy().astype(np.float32)
    with torch.no_grad():
        fp32_out = model(x).detach().cpu().float().numpy().reshape(-1)

    base_spec = EthosUCompileSpec(
        target="ethos-u85-256",
        system_config="Ethos_U85_SYS_DRAM_Mid",
        memory_mode="Dedicated_Sram_384KB",
    )
    quantizer = EthosUQuantizer(base_spec)
    quantizer.set_global(get_symmetric_quantization_config(is_per_channel=True))

    exported = torch.export.export(model, (x,), strict=True).module()
    prepared = prepare_pt2e(exported, quantizer)
    with torch.no_grad():
        prepared(x)
    quantized = convert_pt2e(prepared)
    with torch.no_grad():
        q_ref_out = quantized(x).detach().cpu().float().numpy().reshape(-1)

    pte_dirs = {}
    for tag, opt_on in [("upstream", False), ("core4", True)]:
        set_regor_env(opt_on)
        sub_dir = os.path.join(model_dir, tag)
        os.makedirs(sub_dir, exist_ok=True)
        x_np.tofile(os.path.join(sub_dir, "input.bin"))

        spec = EthosUCompileSpec(
            target="ethos-u85-256",
            system_config="Ethos_U85_SYS_DRAM_Mid",
            memory_mode="Dedicated_Sram_384KB",
        ).dump_intermediate_artifacts_to(sub_dir)
        ep = torch.export.export(quantized, (x,), strict=True)
        edge = to_edge_transform_and_lower(
            ep,
            partitioner=[EthosUPartitioner(spec)],
            compile_config=EdgeCompileConfig(_check_ir_validity=False),
        )
        et_prog = edge.to_executorch(
            config=ExecutorchBackendConfig(
                extract_delegate_segments=False,
                memory_planning_pass=MemoryPlanningPass(alloc_graph_input=False),
            )
        )
        pte_path = os.path.join(sub_dir, "model.pte")
        with open(pte_path, "wb") as f:
            f.write(et_prog.buffer)
        pte_dirs[tag] = sub_dir

    return fp32_out, q_ref_out, pte_dirs


def run_on_fvp(sub_dir: str, timeout_s: int = 300):
    out_bin = os.path.join(sub_dir, "out-0.bin")
    if os.path.exists(out_bin):
        os.remove(out_bin)
    cmd = [
        RUN_FVP_SH,
        f"--elf={ELF_PATH}",
        "--target=ethos-u85-256",
        f"--timeout={timeout_s}",
        f"--semihosting-cwd={sub_dir}",
        "--semihosting-cmd-line=arm_executor_runner -m model.pte -i input.bin -o out",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    full_log = proc.stdout + "\n" + proc.stderr
    with open(os.path.join(sub_dir, "fvp.log"), "w") as f:
        f.write(full_log)

    out_arr = np.fromfile(out_bin, dtype=np.float32) if os.path.exists(out_bin) else np.array([], dtype=np.float32)

    pmu_cycles = None
    for pat in [
        r"ethosu_pmu_cycle_cntr\s*:\s*(\d+)",
        r"PMU\s+cycles\s*:\s*(\d+)",
        r"ethos-u\s*:\s*cycle_cnt\s*:\s*(\d+)",
    ]:
        m = re.search(pat, full_log)
        if m:
            pmu_cycles = int(m.group(1))
            break

    # Also read Regor's predicted total cycles from out_summary CSV for side-by-side validation
    regor_cycles = None
    sum_csvs = [f for f in os.listdir(os.path.join(sub_dir, "output")) if f.endswith(".csv") and "summary" in f] if os.path.isdir(os.path.join(sub_dir, "output")) else []
    if sum_csvs:
        with open(os.path.join(sub_dir, "output", sum_csvs[0])) as f:
            row = list(csv.DictReader(f))[0]
            regor_cycles = int(float(row["cycles_total"]))

    return {
        "rc": proc.returncode,
        "outputs": out_arr,
        "pmu_cycles": pmu_cycles,
        "regor_cycles": regor_cycles,
    }


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na == 0.0 or nb == 0.0:
        return 1.0 if na == nb else 0.0
    return float(np.dot(a, b) / (na * nb))


def main():
    only = set(sys.argv[1:]) if len(sys.argv) > 1 else None
    torch.manual_seed(42)
    workloads = [
        ("MobileBERT_1L_S128", MobileBertEncoderWrap(1), torch.randn(1, 128, 512)),
        ("MobileBERT_1L_S512", MobileBertEncoderWrap(1), torch.randn(1, 512, 512)),
        ("MiniViT_2L_S196", MiniViTStack(2, 256, 4, 1024), torch.randn(1, 196, 256)),
        ("TinyLlama_SwiGLU_2L_S256", TinyLlamaStack(2, 256, 4, 768), torch.randn(1, 256, 256)),
        ("Conformer_2L_S256", ConformerStack(2), torch.randn(1, 256, 192)),
        ("MobileViT_Stage_S256", MobileViTStage(96, 144, 576, 2), torch.randn(1, 96, 16, 16)),
        ("MobileNetV2_050_160", tvm.mobilenet_v2(weights=None, width_mult=0.5), torch.randn(1, 3, 160, 160)),
        ("FFN_4x_2D_S512_H64W8", MobileBert4xFFN2D(128, 512, 4), torch.randn(1, 128, 64, 8)),
    ]

    rows = []
    print(f"{'Model':<25} {'N_Out':>7} {'Up_PMU':>11} {'Opt_PMU':>11} {'FVP_Spd':>8} {'Regor_Spd':>9} {'MaxDiff':>9} {'Exact%':>7} {'Cos(Up,Opt)':>11} {'Cos(Opt,FP32)':>13}")
    print("-" * 124)
    for name, model, x in workloads:
        if only and name not in only:
            continue
        fp32_out, q_ref_out, dirs = export_pte_pair(name, model, x)
        r_up = run_on_fvp(dirs["upstream"])
        r_opt = run_on_fvp(dirs["core4"])

        a = r_up["outputs"]
        b = r_opt["outputs"]
        if len(a) == 0 or len(a) != len(b):
            print(f"{name:<25} ERROR: rc=({r_up['rc']},{r_opt['rc']}) len=({len(a)},{len(b)}) expected={len(fp32_out)}")
            continue

        diff = np.abs(a - b)
        max_diff = float(np.max(diff))
        mean_diff = float(np.mean(diff))
        exact_pct = float(100.0 * np.mean(diff == 0.0))
        cos_up_opt = cosine_sim(a, b)
        cos_up_fp32 = cosine_sim(a, fp32_out)
        cos_opt_fp32 = cosine_sim(b, fp32_out)
        cos_up_qref = cosine_sim(a, q_ref_out)
        cos_opt_qref = cosine_sim(b, q_ref_out)
        pmu_spd = (r_up["pmu_cycles"] / r_opt["pmu_cycles"]) if (r_up["pmu_cycles"] and r_opt["pmu_cycles"]) else 0.0
        reg_spd = (r_up["regor_cycles"] / r_opt["regor_cycles"]) if (r_up["regor_cycles"] and r_opt["regor_cycles"]) else 0.0

        print(
            f"{name:<25} {len(a):>7d} {str(r_up['pmu_cycles']):>11} {str(r_opt['pmu_cycles']):>11} "
            f"{pmu_spd:>7.2f}x {reg_spd:>8.2f}x {max_diff:>9.6f} {exact_pct:>6.2f}% {cos_up_opt:>11.7f} {cos_opt_fp32:>13.6f}"
        )
        rows.append({
            "model": name,
            "num_outputs": len(a),
            "upstream_pmu_cycles": r_up["pmu_cycles"],
            "core4_pmu_cycles": r_opt["pmu_cycles"],
            "fvp_pmu_speedup": round(pmu_spd, 4),
            "upstream_regor_cycles": r_up["regor_cycles"],
            "core4_regor_cycles": r_opt["regor_cycles"],
            "regor_pred_speedup": round(reg_spd, 4),
            "max_abs_diff_up_vs_core4": round(max_diff, 8),
            "mean_abs_diff_up_vs_core4": round(mean_diff, 8),
            "bit_exact_pct": round(exact_pct, 4),
            "cos_sim_up_vs_core4": round(cos_up_opt, 8),
            "cos_sim_up_vs_fp32": round(cos_up_fp32, 6),
            "cos_sim_core4_vs_fp32": round(cos_opt_fp32, 6),
            "cos_sim_up_vs_qref": round(cos_up_qref, 6),
            "cos_sim_core4_vs_qref": round(cos_opt_qref, 6),
        })

    if rows and not only:
        with open(OUT_CSV, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print(f"Saved FVP verification results to {OUT_CSV}")


if __name__ == "__main__":
    main()
