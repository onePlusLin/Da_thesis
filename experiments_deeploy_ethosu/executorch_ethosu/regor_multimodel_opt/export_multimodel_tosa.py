"""Export 7 diverse unmodified PyTorch models (Transformers, Hybrids, CNN) to TOSA and benchmark Upstream Regor."""
import csv
import glob
import os
import subprocess
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tvm
from transformers import MobileBertConfig, MobileBertModel

from executorch.backends.arm.ethosu import EthosUCompileSpec, EthosUPartitioner
from executorch.backends.arm.quantizer import EthosUQuantizer, get_symmetric_quantization_config
from executorch.exir import EdgeCompileConfig, to_edge_transform_and_lower
from torchao.quantization.pt2e.quantize_pt2e import convert_pt2e, prepare_pt2e

OUT_ROOT = "/home/zj/.gemini/antigravity-cli/brain/a671ebe6-de22-4a06-8d7c-86808dcaba0f/scratch/multimodel_tosa"
VELA_BIN = "/home/zj/Apps/executorch/.venv/bin/vela"


# 1 & 2. HuggingFace MobileBERT Encoder (Bottleneck + 4xFFN + NoNorm)
class MobileBertEncoderWrap(nn.Module):
    def __init__(self, num_layers=1):
        super().__init__()
        cfg = MobileBertConfig(
            num_hidden_layers=num_layers,
            hidden_size=512,
            intra_bottleneck_size=128,
            num_attention_heads=4,
            intermediate_size=512,
            num_feedforward_networks=4,
            hidden_act="relu",
            normalization_type="no_norm",
        )
        self.encoder = MobileBertModel(cfg).encoder

    def forward(self, x):
        return self.encoder(x).last_hidden_state


# 3. Standard ViT / DeiT-Tiny Block (LayerNorm + MHA + 4x MLP with GELU)
class ViTBlock(nn.Module):
    def __init__(self, d_model=256, n_heads=4, d_ff=1024):
        super().__init__()
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.scale = self.d_head ** -0.5
        self.norm1 = nn.LayerNorm(d_model)
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.o_proj = nn.Linear(d_model, d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, d_ff)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(d_ff, d_model)

    def forward(self, x):
        B, S, D = x.shape
        h = self.norm1(x)
        q = self.q_proj(h).reshape(B, S, self.n_heads, self.d_head).transpose(1, 2)
        k = self.k_proj(h).reshape(B, S, self.n_heads, self.d_head).transpose(1, 2)
        v = self.v_proj(h).reshape(B, S, self.n_heads, self.d_head).transpose(1, 2)
        attn = F.softmax(torch.matmul(q, k.transpose(-2, -1)) * self.scale, dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).reshape(B, S, D)
        x = x + self.o_proj(out)
        x = x + self.fc2(self.act(self.fc1(self.norm2(x))))
        return x


class MiniViTStack(nn.Module):
    def __init__(self, n_layers=2, d_model=256, n_heads=4, d_ff=1024):
        super().__init__()
        self.blocks = nn.ModuleList([ViTBlock(d_model, n_heads, d_ff) for _ in range(n_layers)])

    def forward(self, x):
        for b in self.blocks:
            x = b(x)
        return x


# 4. Modern Decoder SLM: Llama-style Block (RMSNorm + MHA + SwiGLU Gated FFN)
class RMSNormCompat(nn.Module):
    def __init__(self, d, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d))

    def forward(self, x):
        rms = torch.rsqrt(torch.mean(x * x, dim=-1, keepdim=True) + self.eps)
        return (x * rms) * self.weight


class LlamaSwiGLUBlock(nn.Module):
    def __init__(self, d_model=256, n_heads=4, d_ff=768):
        super().__init__()
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.scale = self.d_head ** -0.5
        self.norm1 = RMSNormCompat(d_model)
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.norm2 = RMSNormCompat(d_model)
        self.gate_proj = nn.Linear(d_model, d_ff, bias=False)
        self.up_proj = nn.Linear(d_model, d_ff, bias=False)
        self.down_proj = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x):
        B, S, D = x.shape
        h = self.norm1(x)
        q = self.q_proj(h).reshape(B, S, self.n_heads, self.d_head).transpose(1, 2)
        k = self.k_proj(h).reshape(B, S, self.n_heads, self.d_head).transpose(1, 2)
        v = self.v_proj(h).reshape(B, S, self.n_heads, self.d_head).transpose(1, 2)
        attn = F.softmax(torch.matmul(q, k.transpose(-2, -1)) * self.scale, dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).reshape(B, S, D)
        x = x + self.o_proj(out)
        h2 = self.norm2(x)
        gated = (self.gate_proj(h2) * torch.sigmoid(self.gate_proj_act(h2))) if False else F.silu(self.gate_proj(h2)) * self.up_proj(h2)
        x = x + self.down_proj(gated)
        return x


class TinyLlamaStack(nn.Module):
    def __init__(self, n_layers=2, d_model=256, n_heads=4, d_ff=768):
        super().__init__()
        self.blocks = nn.ModuleList([LlamaSwiGLUBlock(d_model, n_heads, d_ff) for _ in range(n_layers)])

    def forward(self, x):
        for b in self.blocks:
            x = b(x)
        return x


# 5. Speech Conformer Block (Macaron Half-FFN + MHA + Depthwise ConvModule + Half-FFN)
class ConformerBlock(nn.Module):
    def __init__(self, d_model=192, n_heads=3, d_ff=768, conv_k=15):
        super().__init__()
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.scale = self.d_head ** -0.5

        self.ffn1_norm = nn.LayerNorm(d_model)
        self.ffn1_fc1 = nn.Linear(d_model, d_ff)
        self.ffn1_fc2 = nn.Linear(d_ff, d_model)

        self.mha_norm = nn.LayerNorm(d_model)
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.o_proj = nn.Linear(d_model, d_model)

        self.conv_norm = nn.LayerNorm(d_model)
        self.pw1 = nn.Conv2d(d_model, 2 * d_model, 1)
        self.dw = nn.Conv2d(d_model, d_model, kernel_size=(conv_k, 1), padding=(conv_k // 2, 0), groups=d_model)
        self.bn = nn.BatchNorm2d(d_model)
        self.pw2 = nn.Conv2d(d_model, d_model, 1)

        self.ffn2_norm = nn.LayerNorm(d_model)
        self.ffn2_fc1 = nn.Linear(d_model, d_ff)
        self.ffn2_fc2 = nn.Linear(d_ff, d_model)
        self.final_norm = nn.LayerNorm(d_model)

    def forward(self, x):
        B, S, D = x.shape
        x = x + 0.5 * self.ffn1_fc2(F.silu(self.ffn1_fc1(self.ffn1_norm(x))))
        h = self.mha_norm(x)
        q = self.q_proj(h).reshape(B, S, self.n_heads, self.d_head).transpose(1, 2)
        k = self.k_proj(h).reshape(B, S, self.n_heads, self.d_head).transpose(1, 2)
        v = self.v_proj(h).reshape(B, S, self.n_heads, self.d_head).transpose(1, 2)
        attn = F.softmax(torch.matmul(q, k.transpose(-2, -1)) * self.scale, dim=-1)
        x = x + self.o_proj(torch.matmul(attn, v).transpose(1, 2).reshape(B, S, D))

        c = self.conv_norm(x).transpose(1, 2).unsqueeze(-1)  # [B, D, S, 1]
        c = self.pw1(c)
        c1, c2 = torch.chunk(c, 2, dim=1)
        c = c1 * torch.sigmoid(c2)
        c = self.pw2(F.silu(self.bn(self.dw(c)))).squeeze(-1).transpose(1, 2)
        x = x + c

        x = x + 0.5 * self.ffn2_fc2(F.silu(self.ffn2_fc1(self.ffn2_norm(x))))
        return self.final_norm(x)


class ConformerStack(nn.Module):
    def __init__(self, n_layers=2):
        super().__init__()
        self.blocks = nn.ModuleList([ConformerBlock() for _ in range(n_layers)])

    def forward(self, x):
        for b in self.blocks:
            x = b(x)
        return x


# 6. MobileViT Hybrid Stage (MBConv Inverted Residual + Unfold/Transformer/Fold + Fusion Conv)
class MBConv(nn.Module):
    def __init__(self, c_in, c_out, expand=4):
        super().__init__()
        mid = c_in * expand
        self.use_res = (c_in == c_out)
        self.net = nn.Sequential(
            nn.Conv2d(c_in, mid, 1, bias=False),
            nn.BatchNorm2d(mid),
            nn.SiLU(),
            nn.Conv2d(mid, mid, 3, padding=1, groups=mid, bias=False),
            nn.BatchNorm2d(mid),
            nn.SiLU(),
            nn.Conv2d(mid, c_out, 1, bias=False),
            nn.BatchNorm2d(c_out),
        )

    def forward(self, x):
        y = self.net(x)
        return x + y if self.use_res else y


class MobileViTStage(nn.Module):
    def __init__(self, c_in=96, d_model=144, d_ff=576, n_layers=2):
        super().__init__()
        self.mbconv1 = MBConv(c_in, c_in, expand=4)
        self.mbconv2 = MBConv(c_in, c_in, expand=4)
        self.conv_local = nn.Conv2d(c_in, c_in, 3, padding=1, groups=c_in, bias=False)
        self.proj_in = nn.Conv2d(c_in, d_model, 1)
        self.tr = nn.ModuleList([ViTBlock(d_model, n_heads=4, d_ff=d_ff) for _ in range(n_layers)])
        self.proj_out = nn.Conv2d(d_model, c_in, 1)
        self.fuse = nn.Sequential(
            nn.Conv2d(2 * c_in, c_in, 3, padding=1, bias=False),
            nn.BatchNorm2d(c_in),
            nn.SiLU(),
        )

    def forward(self, x):
        x = self.mbconv2(self.mbconv1(x))
        res = x
        y = self.proj_in(self.conv_local(x))
        B, D, H, W = y.shape
        tokens = y.flatten(2).transpose(1, 2)
        for blk in self.tr:
            tokens = blk(tokens)
        y = tokens.transpose(1, 2).reshape(B, D, H, W)
        y = self.proj_out(y)
        return self.fuse(torch.cat([res, y], dim=1))


def export_to_tosa(name: str, model: nn.Module, x: torch.Tensor):
    model_dir = os.path.join(OUT_ROOT, name)
    os.makedirs(model_dir, exist_ok=True)
    existing = glob.glob(os.path.join(model_dir, "*.tosa"))
    if existing:
        return existing[0], 0

    torch.manual_seed(42)
    model = model.eval()
    compile_spec = (
        EthosUCompileSpec(
            target="ethos-u85-256",
            system_config="Ethos_U85_SYS_DRAM_Mid",
            memory_mode="Dedicated_Sram_384KB",
        )
        .dump_intermediate_artifacts_to(model_dir)
    )
    quantizer = EthosUQuantizer(compile_spec)
    quantizer.set_global(get_symmetric_quantization_config(is_per_channel=True))

    exported = torch.export.export(model, (x,), strict=True).module()
    prepared = prepare_pt2e(exported, quantizer)
    with torch.no_grad():
        prepared(x)
    quantized = convert_pt2e(prepared)

    ep = torch.export.export(quantized, (x,), strict=True)
    edge = to_edge_transform_and_lower(
        ep,
        partitioner=[EthosUPartitioner(compile_spec)],
        compile_config=EdgeCompileConfig(_check_ir_validity=False),
    )
    gm = edge.exported_program().graph_module
    cpu_ops = [
        str(n.target) for n in gm.graph.nodes
        if n.op == "call_function"
        and "call_delegate" not in str(n.target)
        and "getitem" not in str(n.target)
        and "quantize" not in str(n.target)
        and "dequantize" not in str(n.target)
    ]
    tosa_files = sorted(glob.glob(os.path.join(model_dir, "*.tosa")))
    if not tosa_files:
        raise RuntimeError(f"No .tosa dumped for {name}")
    if len(tosa_files) > 1:
        # Pick largest main partition if multiple partitions
        tosa_files.sort(key=lambda p: os.path.getsize(p), reverse=True)
    return tosa_files[0], len(cpu_ops)


def run_vela(tosa_path: str, out_dir: str, disable_cascading: bool):
    os.makedirs(out_dir, exist_ok=True)
    cmd = [
        VELA_BIN,
        tosa_path,
        "--accelerator-config", "ethos-u85-256",
        "--system-config", "Ethos_U85_SYS_DRAM_Mid",
        "--memory-mode", "Dedicated_Sram_384KB",
        "--optimise", "Performance",
        "--verbose-schedule",
        "--verbose-performance",
        "--output-dir", out_dir,
    ]
    if disable_cascading:
        cmd.append("--disable-cascading")
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    log_text = proc.stdout + "\n" + proc.stderr
    with open(os.path.join(out_dir, "vela.log"), "w") as f:
        f.write(log_text)

    # Count cascades from verbose-schedule
    num_cascades = 0
    in_casc = False
    for line in log_text.splitlines():
        if line.strip() == "Cascades:":
            in_casc = True
            continue
        if in_casc:
            if line.startswith("\t\t") and ":" in line and "->" in line:
                num_cascades += 1
            elif not line.startswith("\t\t"):
                in_casc = False

    sum_csv = glob.glob(os.path.join(out_dir, "*_summary_*.csv"))[0]
    with open(sum_csv, "r") as f:
        row = list(csv.DictReader(f))[0]

    return {
        "num_cascades": num_cascades,
        "total_cycles": int(float(row["cycles_total"])),
        "npu_cycles": int(float(row["cycles_npu"])),
        "dram_cycles": int(float(row["cycles_dram_access"])),
        "sram_kib": float(row["sram_memory_used"]),
        "dram_w_mib": float(row["dram_bandwidth_weights"]) if "dram_bandwidth_weights" in row else 0.0,
        "row": row,
    }


def main():
    torch.manual_seed(42)
    workloads = [
        ("MobileBERT_1L_S128", MobileBertEncoderWrap(1), torch.randn(1, 128, 512)),
        ("MobileBERT_1L_S256", MobileBertEncoderWrap(1), torch.randn(1, 256, 512)),
        ("MobileBERT_1L_S512", MobileBertEncoderWrap(1), torch.randn(1, 512, 512)),
        ("MiniViT_2L_S196", MiniViTStack(2, 256, 4, 1024), torch.randn(1, 196, 256)),
        ("TinyLlama_SwiGLU_2L_S256", TinyLlamaStack(2, 256, 4, 768), torch.randn(1, 256, 256)),
        ("TinyLlama_SwiGLU_2L_S512", TinyLlamaStack(2, 256, 4, 768), torch.randn(1, 512, 256)),
        ("Conformer_2L_S256", ConformerStack(2), torch.randn(1, 256, 192)),
        ("MobileViT_Stage_S256", MobileViTStage(96, 144, 576, 2), torch.randn(1, 96, 16, 16)),
        ("MobileNetV2_050_160", tvm.mobilenet_v2(weights=None, width_mult=0.5), torch.randn(1, 3, 160, 160)),
    ]

    print(f"{'Model':<26} {'CPU_Ops':>7} {'Mode':<10} {'Casc':>4} {'Cycles':>12} {'NPU_Cyc':>11} {'DRAM_Cyc':>11} {'SRAM_KiB':>9}")
    print("-" * 98)
    for name, model, inp in workloads:
        try:
            tosa_path, n_cpu = export_to_tosa(name, model, inp)
            for mode_label, dis_casc in [("Casc_OFF", True), ("Casc_ON", False)]:
                res = run_vela(tosa_path, os.path.join(OUT_ROOT, name, f"upstream_{mode_label}"), dis_casc)
                print(
                    f"{name:<26} {n_cpu:>7} {mode_label:<10} {res['num_cascades']:>4} "
                    f"{res['total_cycles']:>12,} {res['npu_cycles']:>11,} {res['dram_cycles']:>11,} {res['sram_kib']:>9.2f}"
                )
        except Exception as e:
            print(f"{name:<26} ERROR: {e}")


if __name__ == "__main__":
    main()
