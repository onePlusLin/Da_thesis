"""Export and compile HuggingFace MobileBERT (1-layer encoder, S=128) via ExecuTorch -> TOSA -> Vela/Regor."""
import os
import sys
import torch
import torch.nn as nn
from transformers import MobileBertConfig, MobileBertModel

from executorch.backends.arm.ethosu import EthosUCompileSpec, EthosUPartitioner
from executorch.backends.arm.quantizer import EthosUQuantizer, get_symmetric_quantization_config
from executorch.exir import EdgeCompileConfig, to_edge_transform_and_lower
from torchao.quantization.pt2e.quantize_pt2e import convert_pt2e, prepare_pt2e


class MobileBertEncoderBlock(nn.Module):
    """Exact HuggingFace MobileBERT encoder stack (without vocab embedding)."""
    def __init__(self, num_layers: int = 1):
        super().__init__()
        cfg = MobileBertConfig(
            num_hidden_layers=num_layers,
            hidden_size=512,
            intra_bottleneck_size=128,
            num_attention_heads=4,
            intermediate_size=512,
            num_feedforward_networks=4,
            hidden_act="relu",
            normalization_type="no_norm",  # MobileBERT's actual default!
        )
        full = MobileBertModel(cfg)
        self.encoder = full.encoder
        self.eval()

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        # MobileBertEncoder expects (hidden_states, attention_mask=None)
        return self.encoder(hidden_states).last_hidden_state


def compile_target(target: str, memory_mode: str, num_layers: int, seq_len: int, out_dir: str):
    torch.manual_seed(42)
    model = MobileBertEncoderBlock(num_layers=num_layers).eval()
    n_params = sum(p.numel() for p in model.parameters())
    x = torch.randn(1, seq_len, 512)
    print(f"\n=== MobileBERT-{num_layers}L (S={seq_len}, params={n_params:,}) -> {target} ({memory_mode}) ===")

    compile_spec = (
        EthosUCompileSpec(
            target=target,
            system_config="Ethos_U85_SYS_DRAM_Mid" if "u85" in target else "Ethos_U65_High_End",
            memory_mode=memory_mode,
            extra_flags=["--verbose-performance", "--verbose-schedule"],
        )
        .dump_intermediate_artifacts_to(out_dir)
    )

    quantizer = EthosUQuantizer(compile_spec)
    quantizer.set_global(get_symmetric_quantization_config(is_per_channel=True))

    exported = torch.export.export(model, (x,), strict=True).module()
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

    # Count delegated vs CPU nodes
    gm = edge.exported_program().graph_module
    n_delegated = sum(1 for n in gm.graph.nodes if n.op == "call_function" and "call_delegate" in str(n.target))
    cpu_ops = [
        str(n.target) for n in gm.graph.nodes
        if n.op == "call_function"
        and "call_delegate" not in str(n.target)
        and "getitem" not in str(n.target)
        and "quantize" not in str(n.target)
        and "dequantize" not in str(n.target)
    ]
    print(f"Delegated partitions: {n_delegated}, Remaining non-Q/DQ CPU ops: {len(cpu_ops)}")
    if cpu_ops:
        from collections import Counter
        print("CPU ops:", Counter(cpu_ops))

    et_prog = edge.to_executorch()
    pte_path = os.path.join(out_dir, f"mobilebert_{num_layers}L_{target}.pte")
    with open(pte_path, "wb") as f:
        f.write(et_prog.buffer)
    print(f"Saved PTE: {pte_path} ({len(et_prog.buffer):,} bytes)")


if __name__ == "__main__":
    target = sys.argv[1]
    num_layers = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    seq_len = int(sys.argv[3]) if len(sys.argv) > 3 else 128
    base = "/home/zj/Apps/Da_thesis/experiments_deeploy_ethosu/executorch_ethosu/logs/mobilebert"
    out_dir = os.path.join(base, f"mobilebert_{num_layers}L_S{seq_len}_{target}")
    os.makedirs(out_dir, exist_ok=True)
    compile_target(target, "Dedicated_Sram_384KB", num_layers, seq_len, out_dir)
