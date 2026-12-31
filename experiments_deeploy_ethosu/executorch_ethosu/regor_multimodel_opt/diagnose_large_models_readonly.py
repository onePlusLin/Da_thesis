"""Step 1 Read-Only Forensics for 7 Full-Size Large Models across 1MB / 2MB / 3.75MB SRAM.

STRICTLY READ-ONLY (no Regor source edits). Uses TOSA-cached fast Vela recompilation
(100% byte-identical Vela binary, ~40x faster compilation) + 6-worker parallel real non-fast
Arm Corstone-320 FVP simulation with SHA-256 deduplication.

Compares:
  - 0_Upstream_ActFirst  (stock Regor 5.3.0, Activation-First cascading)
  - 1_CanonOnly_ActFirst (Pass 1+2 only, stock Activation-First cascading)
  - 2_Core4_WeightFirst  (Pass 1-4, Naive All-Weight-First cascading)
across:
  - U85-1024_1MB     (ethos-u85-1024, Dedicated_Sram_1MB,    Ethos_U85_SYS_DRAM_High)
  - U85-1024_2MB     (ethos-u85-1024, Dedicated_Sram_2MB,    Ethos_U85_SYS_DRAM_High)
  - U85-2048_3840KB  (ethos-u85-2048, Dedicated_Sram_3840KB, Ethos_U85_SYS_DRAM_High)
"""
import concurrent.futures
import csv
import hashlib
import io
import os
import re
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
import numpy as np
import timm
import torch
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
WORK_ROOT = "/tmp/fvp_large_models_diag"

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

CFGS = [
    ("0_Upstream_ActFirst", {}),
    ("1_CanonOnly_ActFirst", {"REGOR_OPT_RESCALE": "1", "REGOR_OPT_REDUCE": "1"}),
    ("2_Core4_WeightFirst", {"REGOR_OPT_RESCALE": "1", "REGOR_OPT_REDUCE": "1", "REGOR_OPT_PACK": "1", "REGOR_OPT_CASC": "1"}),
]


def set_env(ov):
    for k in ["REGOR_OPT_RESCALE", "REGOR_OPT_REDUCE", "REGOR_OPT_PACK", "REGOR_OPT_CASC", "REGOR_OPT_FOLD"]:
        os.environ[k] = ov.get(k, "0")


def export_base_once(name, model, x):
    """Quantize and lower ONCE to get reusable EdgeProgramManager + serialized TOSA bytes."""
    t0 = time.time()
    torch.manual_seed(42)
    model = model.eval()
    base_dir = os.path.join(WORK_ROOT, "_tosa_cache", name)
    os.makedirs(base_dir, exist_ok=True)
    set_env({})
    spec = EthosUCompileSpec(
        target="ethos-u85-1024",
        system_config="Ethos_U85_SYS_DRAM_High",
        memory_mode="Dedicated_Sram_1MB",
        config_ini=VELA_INI,
    ).dump_intermediate_artifacts_to(base_dir)
    q = EthosUQuantizer(spec)
    q.set_global(get_symmetric_quantization_config(is_per_channel=True))
    prep = prepare_pt2e(torch.export.export(model, (x,), strict=True).module(), q)
    with torch.no_grad():
        prep(x)
    qmod = convert_pt2e(prep)
    edge = to_edge_transform_and_lower(
        torch.export.export(qmod, (x,), strict=True),
        partitioner=[EthosUPartitioner(spec)],
        compile_config=EdgeCompileConfig(_check_ir_validity=False),
    )
    tosa_path = os.path.join(base_dir, "out.tosa")
    if not os.path.exists(tosa_path):
        tosa_files = [f for f in os.listdir(base_dir) if f.endswith(".tosa")]
        tosa_path = os.path.join(base_dir, tosa_files[0])
    tosa_bytes = open(tosa_path, "rb").read()
    print(f"  Exported TOSA once for {name:20s} in {time.time()-t0:.1f}s (tosa={len(tosa_bytes)/1e6:.2f}MB)", flush=True)
    return edge, tosa_bytes


def parse_regor_artifacts(out_dir):
    out_sub = os.path.join(out_dir, "output")
    sum_csv = [f for f in os.listdir(out_sub) if f.endswith(".csv") and "summary" in f][0]
    row = list(csv.DictReader(open(os.path.join(out_sub, sum_csv))))[0]
    regor_cyc = int(float(row["cycles_total"]))
    regor_dram_mb = round(float(row["dram_total_bytes"]) / (1024 * 1024), 2)
    regor_sram_kb = round(float(row["sram_memory_used"]), 1)
    # Count cascades from out_debug.xml or verbose schedule
    casc_ids = set()
    op_counts = {}
    dbg_xml = os.path.join(out_sub, "out_debug.xml")
    if os.path.exists(dbg_xml):
        try:
            tree = ET.parse(dbg_xml)
            for tbl in tree.getroot().findall(".//table"):
                tname = tbl.attrib.get("name", "")
                if tname == "optimised" and tbl.text:
                    for r in csv.DictReader(io.StringIO(tbl.text.strip())):
                        op = r.get("operator", r.get("type", "UNK")).strip()
                        op_counts[op] = op_counts.get(op, 0) + 1
                if tbl.text:
                    hdr = tbl.text.strip().splitlines()[0].lower()
                    if "cascade" in hdr:
                        for r in csv.DictReader(io.StringIO(tbl.text.strip())):
                            for ck in ("cascade", "Cascade", "cascade_id"):
                                if ck in r and r[ck] and r[ck].strip() not in ("0", "-1", "None", ""):
                                    casc_ids.add(r[ck].strip())
        except Exception:
            pass
    top_ops = sorted(op_counts.items(), key=lambda kv: kv[1], reverse=True)[:5]
    top_str = "; ".join(f"{k}:{v}" for k, v in top_ops)
    return regor_cyc, regor_dram_mb, regor_sram_kb, len(casc_ids), top_str


def fast_compile_pte(edge, tosa_bytes, x_np, out_dir, tier, env_ov):
    os.makedirs(out_dir, exist_ok=True)
    x_np.tofile(os.path.join(out_dir, "input.bin"))
    set_env(env_ov)
    spec = EthosUCompileSpec(
        target=tier["target"],
        system_config=tier["sys_cfg"],
        memory_mode=tier["mem_mode"],
        config_ini=VELA_INI,
        extra_flags=["--enable-debug-db"],
    )
    res = vela_compile(tosa_bytes, spec.compiler_flags, intermediate_path=out_dir)
    lm = getattr(edge.exported_program().graph_module, "lowered_module_0")
    lm._processed_bytes = res.processed_bytes
    lm._compile_specs = spec._to_list()
    et = edge.to_executorch(
        config=ExecutorchBackendConfig(
            extract_delegate_segments=False,
            memory_planning_pass=MemoryPlanningPass(alloc_graph_input=False),
        )
    )
    pte_path = os.path.join(out_dir, "model.pte")
    with open(pte_path, "wb") as f:
        f.write(et.buffer)
    # Dedup by actual compiled Ethos-U binary payload
    sha = hashlib.sha256(res.processed_bytes).hexdigest()
    pte_mb = round(len(et.buffer) / (1024 * 1024), 2)
    rc, rd, rs, ncasc, top_str = parse_regor_artifacts(out_dir)
    return sha, pte_mb, rc, rd, rs, ncasc, top_str


def exec_fvp_job(job):
    key, sub_dir, elf, target = job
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
        raise RuntimeError(f"FVP failed for {key} (rc={proc.returncode}): {log[-600:]}")
    m_cyc = re.search(r"PMU cycles:\s*(\d+)", log)
    ev = {int(m.group(1)): int(m.group(2)) for m in re.finditer(r"PMU counter \d+ event (\d+):\s*(\d+)", log)}
    out_arr = np.fromfile(out_bin, dtype=np.float32)
    return key, {
        "pmu_cycles": int(m_cyc.group(1)),
        "sram_beats": ev.get(166, 0) + ev.get(172, 0),
        "ext_beats": ev.get(85, 0) + ev.get(91, 0),
        "mac_active": ev.get(97, 0),
        "outputs": out_arr,
        "wall_s": round(dt, 1),
    }


def main():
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

    compiled = {}
    unique_jobs = {}
    print(">>> [Fast TOSA-Cached] Exporting once & compiling 7 full-size models x 3 tiers x 3 configs...", flush=True)
    for name, cat, model, x in models:
        nparams_m = round(sum(p.numel() for p in model.parameters()) / 1e6, 2)
        x_np = x.detach().cpu().contiguous().numpy().astype(np.float32)
        edge, tosa_bytes = export_base_once(name, model, x)
        t_c = time.time()
        for tier_name, tier in TIERS.items():
            for cfg_name, ov in CFGS:
                sub_dir = os.path.join(WORK_ROOT, tier_name, name, cfg_name)
                sha, pte_mb, rc, rd, rs, ncasc, top_str = fast_compile_pte(edge, tosa_bytes, x_np, sub_dir, tier, ov)
                compiled[(tier_name, name, cfg_name)] = (nparams_m, sha, pte_mb, rc, rd, rs, ncasc, top_str, sub_dir)
                dk = (tier_name, sha)
                if dk not in unique_jobs:
                    unique_jobs[dk] = (dk, sub_dir, tier["elf"], tier["target"])
        print(f"  Recompiled all 9 Vela+PTE variants for {name:20s} ({nparams_m:5.2f}M) in {time.time()-t_c:.1f}s", flush=True)

    print(f">>> Running {len(unique_jobs)} unique real non-fast Corstone-320 FVP simulations across 6 workers...", flush=True)
    fvp_res = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        futs = [ex.submit(exec_fvp_job, j) for j in unique_jobs.values()]
        for fut in concurrent.futures.as_completed(futs):
            k, res = fut.result()
            fvp_res[k] = res
            print(f"  Done FVP {k[0]:16s} sha={k[1][:8]} ({res['wall_s']:5.1f}s): PMU={res['pmu_cycles']:11,}  ExtBeats={res['ext_beats']:10,}", flush=True)

    rows = []
    print("\n================ READ-ONLY LARGE-MODEL CORSTONE-320 FVP DIAGNOSTICS ================")
    for tier_name in TIERS:
        print(f"\n=== {tier_name} ===")
        print("%-20s %-22s %6s %11s %6s %10s %7s %7s %8s" % (
            "Model", "Config", "PTE_MB", "FVP_PMU", "Spd", "ExtBeats", "ExtRed", "SRAM_KB", "MaxDiff"))
        print("-" * 110)
        for name, cat, _, _ in models:
            base_sha = compiled[(tier_name, name, "0_Upstream_ActFirst")][1]
            br = fvp_res[(tier_name, base_sha)]
            for cfg_name, _ in CFGS:
                nparams_m, sha, pte_mb, rc, rd, rs, ncasc, top_str, _ = compiled[(tier_name, name, cfg_name)]
                r = fvp_res[(tier_name, sha)]
                spd = br["pmu_cycles"] / r["pmu_cycles"]
                ext_red = (1.0 - r["ext_beats"] / br["ext_beats"]) * 100.0 if br["ext_beats"] else 0.0
                md = float(np.max(np.abs(r["outputs"] - br["outputs"])))
                print("%-20s %-22s %5.1fM %11d %5.2fx %10d %+6.1f%% %7.1f %8.6f" % (
                    name, cfg_name, pte_mb, r["pmu_cycles"], spd, r["ext_beats"], ext_red, rs, md))
                rows.append({
                    "hw_tier": tier_name,
                    "model": name,
                    "category": cat,
                    "params_m": nparams_m,
                    "pte_mb": pte_mb,
                    "config": cfg_name,
                    "fvp_pmu_cycles": r["pmu_cycles"],
                    "fvp_speedup": round(spd, 4),
                    "fvp_ext_beats": r["ext_beats"],
                    "fvp_ext_red_pct": round(ext_red, 2),
                    "fvp_sram_beats": r["sram_beats"],
                    "fvp_mac_active": r["mac_active"],
                    "regor_cycles": rc,
                    "regor_dram_mb": rd,
                    "regor_sram_kb": rs,
                    "cascades": ncasc,
                    "max_abs_diff": round(md, 8),
                    "top_ops": top_str,
                })
        print("-" * 110)

    out_csv = os.path.join(SCRIPT_DIR, "diag_large_models_1mb_2mb_3840kb_fvp.csv")
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("Saved diagnostics CSV:", out_csv, flush=True)


if __name__ == "__main__":
    main()
