"""Reproducible benchmark & archive script for Regor single-NPU multi-model & cross-hardware evaluation."""
import csv
import glob
import math
import os
import re
import subprocess
from collections import defaultdict

VELA_BIN = "/home/zj/Apps/executorch/.venv/bin/vela"
TOSA_ROOT = "/home/zj/.gemini/antigravity-cli/brain/a671ebe6-de22-4a06-8d7c-86808dcaba0f/scratch/multimodel_tosa"
ARCHIVE_DIR = "/home/zj/Apps/Da_thesis/experiments_deeploy_ethosu/executorch_ethosu/regor_multimodel_opt"
RUN_TMP = "/tmp/regor_archive_runs"

WORKLOADS = [
    ("MobileBERT_1L_S128", "NLP-Transformer", glob.glob(f"{TOSA_ROOT}/MobileBERT_1L_S128/*.tosa")[0]),
    ("MobileBERT_1L_S256", "NLP-Transformer", glob.glob(f"{TOSA_ROOT}/MobileBERT_1L_S256/*.tosa")[0]),
    ("MobileBERT_1L_S512", "NLP-Transformer", glob.glob(f"{TOSA_ROOT}/MobileBERT_1L_S512/*.tosa")[0]),
    ("MiniViT_2L_S196", "Vision-Transformer", glob.glob(f"{TOSA_ROOT}/MiniViT_2L_S196/*.tosa")[0]),
    ("TinyLlama_SwiGLU_2L_S256", "Edge-LLM", glob.glob(f"{TOSA_ROOT}/TinyLlama_SwiGLU_2L_S256/*.tosa")[0]),
    ("TinyLlama_SwiGLU_2L_S512", "Edge-LLM", glob.glob(f"{TOSA_ROOT}/TinyLlama_SwiGLU_2L_S512/*.tosa")[0]),
    ("Conformer_2L_S256", "Speech-Hybrid", glob.glob(f"{TOSA_ROOT}/Conformer_2L_S256/*.tosa")[0]),
    ("MobileViT_Stage_S256", "Vision-Hybrid", glob.glob(f"{TOSA_ROOT}/MobileViT_Stage_S256/*.tosa")[0]),
    ("MobileNetV2_050_160", "Pure-CNN", glob.glob(f"{TOSA_ROOT}/MobileNetV2_050_160/*.tosa")[0]),
    ("FFN_S512_H64W8", "2D-Folded-FFN", "/home/zj/Apps/Da_thesis/experiments_deeploy_ethosu/executorch_ethosu/logs/mobilebert_cascade/ffn_S512_H64W8/out.tosa"),
    ("FFN_S1024_H128W8", "2D-Folded-FFN", "/home/zj/Apps/Da_thesis/experiments_deeploy_ethosu/executorch_ethosu/logs/mobilebert_cascade/ffn_S1024_H128W8/out.tosa"),
]

ABLATION_CONFIGS = [
    ("0_Upstream_CascOFF", {}, True),
    ("1_Upstream_CascON", {}, False),
    ("2_+Rescale", {"REGOR_OPT_RESCALE": "1"}, False),
    ("3_+Resc+Red", {"REGOR_OPT_RESCALE": "1", "REGOR_OPT_REDUCE": "1"}, False),
    ("4_+Pack+Casc", {"REGOR_OPT_PACK": "1", "REGOR_OPT_CASC": "1"}, False),
    ("5_Core4_Default", {"REGOR_OPT_RESCALE": "1", "REGOR_OPT_REDUCE": "1", "REGOR_OPT_PACK": "1", "REGOR_OPT_CASC": "1"}, False),
    ("6_All5_with_Fold", {"REGOR_OPT_RESCALE": "1", "REGOR_OPT_REDUCE": "1", "REGOR_OPT_PACK": "1", "REGOR_OPT_CASC": "1", "REGOR_OPT_FOLD": "1"}, False),
]

HW_CONFIGS = [
    ("Ethos-U85-128_SRAM256KB", "ethos-u85-128", "Dedicated_Sram_256KB"),
    ("Ethos-U85-256_SRAM256KB", "ethos-u85-256", "Dedicated_Sram_256KB"),
    ("Ethos-U85-256_SRAM384KB", "ethos-u85-256", "Dedicated_Sram_384KB"),
    ("Ethos-U85-512_SRAM512KB", "ethos-u85-512", "Dedicated_Sram_512KB"),
]

HW_MODELS = {
    "MobileBERT_1L_S256",
    "MiniViT_2L_S196",
    "TinyLlama_SwiGLU_2L_S256",
    "Conformer_2L_S256",
    "MobileViT_Stage_S256",
    "MobileNetV2_050_160",
}


def run_vela(tosa_path, out_dir, accel, mem_mode, env_overrides, disable_casc=False):
    os.makedirs(out_dir, exist_ok=True)
    env = os.environ.copy()
    for k in ["REGOR_OPT_RESCALE", "REGOR_OPT_REDUCE", "REGOR_OPT_FOLD", "REGOR_OPT_PACK", "REGOR_OPT_CASC"]:
        env[k] = env_overrides.get(k, "0")
    cmd = [
        VELA_BIN,
        tosa_path,
        "--accelerator-config", accel,
        "--system-config", "Ethos_U85_SYS_DRAM_Mid",
        "--memory-mode", mem_mode,
        "--optimise", "Performance",
        "--verbose-schedule",
        "--verbose-performance",
        "--output-dir", out_dir,
    ]
    if disable_casc:
        cmd.append("--disable-cascading")
    proc = subprocess.run(cmd, capture_output=True, text=True, env=env, check=True)
    log_text = proc.stdout + "\n" + proc.stderr

    num_casc = 0
    in_casc = False
    for line in log_text.splitlines():
        if line.strip() == "Cascades:":
            in_casc = True
            continue
        if in_casc:
            if line.startswith("\t\t") and ":" in line and "->" in line:
                num_casc += 1
            elif not line.startswith("\t\t"):
                in_casc = False

    sum_csv = glob.glob(os.path.join(out_dir, "*_summary_*.csv"))[0]
    with open(sum_csv) as f:
        row = list(csv.DictReader(f))[0]

    m_dram = re.search(r"Total\s+DRAM bandwidth\s+([0-9.]+)\s+MB/batch", log_text)
    m_w = re.search(r"Weight\s+DRAM bandwidth\s+([0-9.]+)\s+MB/batch", log_text)
    m_sram = re.search(r"Total\s+SRAM bandwidth\s+([0-9.]+)\s+MB/batch", log_text)
    m_macs = re.search(r"Neural network macs\s+(\d+)", log_text)

    return {
        "casc": num_casc,
        "cycles_total": int(float(row["cycles_total"])),
        "cycles_npu": int(float(row["cycles_npu"])),
        "cycles_dram": int(float(row["cycles_dram_access"])),
        "sram_kib": round(float(row["sram_memory_used"]), 2),
        "dram_mb": float(m_dram.group(1)) if m_dram else 0.0,
        "w_dram_mb": float(m_w.group(1)) if m_w else 0.0,
        "sram_bw_mb": float(m_sram.group(1)) if m_sram else 0.0,
        "macs": int(m_macs.group(1)) if m_macs else 0,
        "log_text": log_text,
    }


def parse_op_breakdown(log_text):
    ops = re.findall(
        r"\t(\d+): Operation (\w+)\s+- OFM ([^(]+)\((in \w+)\).*?Estimated Perf: Macs=(\d+) Cycles=(\d+)",
        log_text,
        re.S,
    )
    by_op = defaultdict(lambda: [0, 0])
    total_op_cyc = 0
    for _, op_name, _, _, _, cyc in ops:
        c = int(cyc)
        by_op[op_name][0] += 1
        by_op[op_name][1] += c
        total_op_cyc += c
    return by_op, total_op_cyc


def main():
    os.makedirs(ARCHIVE_DIR, exist_ok=True)
    ablation_rows = []
    breakdown_rows = []

    for m_name, category, tosa_path in WORKLOADS:
        up_cyc = None
        up_dram = None
        results_by_cfg = {}
        for cfg_name, env_ov, dis_casc in ABLATION_CONFIGS:
            out_dir = os.path.join(RUN_TMP, "ablation", m_name, cfg_name)
            r = run_vela(tosa_path, out_dir, "ethos-u85-256", "Dedicated_Sram_384KB", env_ov, dis_casc)
            results_by_cfg[cfg_name] = r
            if cfg_name == "1_Upstream_CascON":
                up_cyc = r["cycles_total"]
                up_dram = r["dram_mb"]
                # Record upstream operator breakdown for unmodified models
                by_op, tot_op_cyc = parse_op_breakdown(r["log_text"])
                for op_name, (cnt, cyc) in sorted(by_op.items(), key=lambda kv: -kv[1][1]):
                    breakdown_rows.append({
                        "model": m_name,
                        "category": category,
                        "op_type": op_name,
                        "op_count": cnt,
                        "op_cycles": cyc,
                        "pct_of_op_cycles": round(100.0 * cyc / tot_op_cyc, 2) if tot_op_cyc else 0.0,
                        "total_op_cycles": tot_op_cyc,
                    })

        for cfg_name, _, _ in ABLATION_CONFIGS:
            r = results_by_cfg[cfg_name]
            spd = up_cyc / r["cycles_total"]
            dram_red = (1.0 - r["dram_mb"] / up_dram) * 100.0 if up_dram > 0 else 0.0
            ablation_rows.append({
                "model": m_name,
                "category": category,
                "config": cfg_name,
                "cascades": r["casc"],
                "cycles_total": r["cycles_total"],
                "cycles_npu": r["cycles_npu"],
                "cycles_dram": r["cycles_dram"],
                "speedup_vs_upstream": round(spd, 4),
                "dram_mb": r["dram_mb"],
                "weight_dram_mb": r["w_dram_mb"],
                "dram_reduction_pct": round(dram_red, 2),
                "sram_kib": r["sram_kib"],
                "sram_bw_mb": r["sram_bw_mb"],
                "macs": r["macs"],
            })

    with open(os.path.join(ARCHIVE_DIR, "ablation_11workloads_u85_256_384kb.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(ablation_rows[0].keys()))
        w.writeheader()
        w.writerows(ablation_rows)

    with open(os.path.join(ARCHIVE_DIR, "baseline_op_breakdown.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(breakdown_rows[0].keys()))
        w.writeheader()
        w.writerows(breakdown_rows)

    # Cross-hardware sweep
    hw_rows = []
    env_core4 = {"REGOR_OPT_RESCALE": "1", "REGOR_OPT_REDUCE": "1", "REGOR_OPT_PACK": "1", "REGOR_OPT_CASC": "1"}
    for hw_label, accel, mem in HW_CONFIGS:
        for m_name, category, tosa_path in WORKLOADS:
            if m_name not in HW_MODELS:
                continue
            rb = run_vela(tosa_path, os.path.join(RUN_TMP, "hw", hw_label, m_name, "base"), accel, mem, {})
            ro = run_vela(tosa_path, os.path.join(RUN_TMP, "hw", hw_label, m_name, "opt"), accel, mem, env_core4)
            spd = rb["cycles_total"] / ro["cycles_total"]
            dram_red = (1.0 - ro["dram_mb"] / rb["dram_mb"]) * 100.0 if rb["dram_mb"] > 0 else 0.0
            hw_rows.append({
                "hw_config": hw_label,
                "accelerator": accel,
                "memory_mode": mem,
                "model": m_name,
                "category": category,
                "base_cycles": rb["cycles_total"],
                "opt_cycles": ro["cycles_total"],
                "speedup": round(spd, 4),
                "base_dram_mb": rb["dram_mb"],
                "opt_dram_mb": ro["dram_mb"],
                "dram_reduction_pct": round(dram_red, 2),
                "base_sram_kib": rb["sram_kib"],
                "opt_sram_kib": ro["sram_kib"],
                "base_casc": rb["casc"],
                "opt_casc": ro["casc"],
            })

    with open(os.path.join(ARCHIVE_DIR, "cross_hardware_sweep.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(hw_rows[0].keys()))
        w.writeheader()
        w.writerows(hw_rows)

    print("Archived all 3 CSVs successfully to", ARCHIVE_DIR)


if __name__ == "__main__":
    main()
