"""Test Regor Y-striping cascading on MobileBERT when sequence dim S is mapped to H (H=S, W=1) vs W (H=1, W=S)."""
import os
import re
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F

from executorch.backends.arm.ethosu import EthosUCompileSpec, EthosUPartitioner
from executorch.backends.arm.quantizer import EthosUQuantizer, get_symmetric_quantization_config
from executorch.exir import EdgeCompileConfig, to_edge_transform_and_lower
from torchao.quantization.pt2e.quantize_pt2e import convert_pt2e, prepare_pt2e


class NoNorm2d(nn.Module):
    """MobileBERT's NoNorm (affine scale + bias on channel dim C of [1, C, H, W])."""
    def __init__(self, channels: int):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(1, channels, 1, 1))
        self.bias = nn.Parameter(torch.zeros(1, channels, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.weight + self.bias


class MobileBertLayerHLayout(nn.Module):
    """Exact MobileBERT-1L architecture (hidden=512, intra=128, heads=4, 4xFFN),
    with sequence dim S mapped to H: input [1, 512, S, 1] and all Linear ops as 1x1 Conv2d."""
    def __init__(self, hidden=512, intra=128, heads=4, inter=512, num_ffn=4):
        super().__init__()
        self.heads = heads
        self.head_dim = intra // heads
        self.scale = self.head_dim ** -0.5

        # Input bottleneck (MobileBERT: shared_query_key=True, 2 bottlenecks: attention & input)
        self.in_bn = nn.Conv2d(hidden, intra, 1)
        self.in_norm = NoNorm2d(intra)
        self.attn_bn = nn.Conv2d(hidden, intra, 1)
        self.attn_norm = NoNorm2d(intra)

        # Q, K, V, O projections (1x1 Conv2d on [1, C, S, 1])
        self.q_proj = nn.Conv2d(intra, intra, 1)
        self.k_proj = nn.Conv2d(intra, intra, 1)
        self.v_proj = nn.Conv2d(hidden, intra, 1)
        self.o_proj = nn.Conv2d(intra, intra, 1)
        self.o_norm = NoNorm2d(intra)

        # 4 stacked FFN bottlenecks (128 -> 512 -> ReLU -> 128 + residual + NoNorm)
        self.ffns = nn.ModuleList([
            nn.ModuleDict({
                "fc1": nn.Conv2d(intra, inter, 1),
                "fc2": nn.Conv2d(inter, intra, 1),
                "norm": NoNorm2d(intra),
            })
            for _ in range(num_ffn)
        ])

        # Output bottleneck (128 -> 512 + residual + NoNorm)
        self.out_bn = nn.Conv2d(intra, hidden, 1)
        self.out_norm = NoNorm2d(hidden)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [1, 512, S, 1]
        S = x.shape[2]
        h_in = self.in_norm(self.in_bn(x))       # [1, 128, S, 1]
        h_qkv = self.attn_norm(self.attn_bn(x))  # [1, 128, S, 1]

        q = self.q_proj(h_qkv).squeeze(-1).view(1, self.heads, self.head_dim, S).transpose(2, 3)  # [1, H, S, d]
        k = self.k_proj(h_qkv).squeeze(-1).view(1, self.heads, self.head_dim, S)                  # [1, H, d, S]
        v = self.v_proj(x).squeeze(-1).view(1, self.heads, self.head_dim, S).transpose(2, 3)      # [1, H, S, d]

        scores = torch.matmul(q, k) * self.scale
        attn = F.softmax(scores, dim=-1)
        ctx = torch.matmul(attn, v).transpose(2, 3).contiguous().view(1, -1, S, 1)  # [1, 128, S, 1]

        h = self.o_norm(self.o_proj(ctx) + h_in)

        for ffn in self.ffns:
            y = ffn["fc2"](F.relu(ffn["fc1"](h)))
            h = ffn["norm"](y + h)

        out = self.out_norm(self.out_bn(h) + x)
        return out


class PureFFNChain(nn.Module):
    """Pure 4xFFN chain (128 -> 512 -> ReLU -> 128) without residual branches,
    to test whether Regor cascades 1x1 Conv2d chains when H=S vs W=S."""
    def __init__(self, intra=128, inter=512, num_ffn=4):
        super().__init__()
        layers = []
        for _ in range(num_ffn):
            layers.append(nn.Conv2d(intra, inter, 1))
            layers.append(nn.ReLU())
            layers.append(nn.Conv2d(inter, intra, 1))
            layers.append(nn.ReLU())
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def run_case(name: str, model: nn.Module, x: torch.Tensor, target: str = "ethos-u85-256",
             memory_mode: str = "Dedicated_Sram_384KB", opt_strategy: str = "Performance"):
    out_dir = f"/home/zj/Apps/Da_thesis/experiments_deeploy_ethosu/executorch_ethosu/logs/mobilebert_cascade/{name}"
    os.makedirs(out_dir, exist_ok=True)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"\n================ {name} (params={n_params:,}, shape={list(x.shape)}, opt={opt_strategy}) ================")

    compile_spec = (
        EthosUCompileSpec(
            target=target,
            system_config="Ethos_U85_SYS_DRAM_Mid",
            memory_mode=memory_mode,
            extra_flags=["--verbose-performance", "--verbose-schedule", f"--optimise={opt_strategy}"],
        )
        .dump_intermediate_artifacts_to(out_dir)
    )
    quantizer = EthosUQuantizer(compile_spec)
    quantizer.set_global(get_symmetric_quantization_config(is_per_channel=True))

    exported = torch.export.export(model.eval(), (x,), strict=True).module()
    prepared = prepare_pt2e(exported, quantizer)
    with torch.no_grad():
        prepared(x)
    quantized = convert_pt2e(prepared)

    ep = torch.export.export(quantized, (x,), strict=True)
    partitioner = EthosUPartitioner(compile_spec)
    edge = to_edge_transform_and_lower(
        ep,
        partitioner=[partitioner],
        compile_config=EdgeCompileConfig(_check_ir_validity=False),
    )
    et_prog = edge.to_executorch()
    print(f"DONE {name}: PTE bytes={len(et_prog.buffer):,}")


if __name__ == "__main__":
    case = sys.argv[1]
    torch.manual_seed(42)
    if case == "mbert_H128":
        run_case("mbert_H128_perf", MobileBertLayerHLayout(), torch.randn(1, 512, 128, 1), opt_strategy="Performance")
    elif case == "mbert_H128_size":
        run_case("mbert_H128_size", MobileBertLayerHLayout(), torch.randn(1, 512, 128, 1), opt_strategy="Size")
    elif case == "mbert_H512":
        run_case("mbert_H512_perf", MobileBertLayerHLayout(), torch.randn(1, 512, 512, 1), opt_strategy="Performance")
    elif case == "ffn_H128":
        run_case("ffn_H128_perf", PureFFNChain(), torch.randn(1, 128, 128, 1), opt_strategy="Performance")
    elif case == "ffn_H512":
        run_case("ffn_H512_perf", PureFFNChain(), torch.randn(1, 128, 512, 1), opt_strategy="Performance")
    elif case == "ffn_W512":
        run_case("ffn_W512_perf", PureFFNChain(), torch.randn(1, 128, 1, 512), opt_strategy="Performance")
    elif case == "ffn_H1024":
        run_case("ffn_H1024_perf", PureFFNChain(), torch.randn(1, 128, 1024, 1), opt_strategy="Performance")
    elif case == "ffn_W1024":
        run_case("ffn_W1024_perf", PureFFNChain(), torch.randn(1, 128, 1, 1024), opt_strategy="Performance")

