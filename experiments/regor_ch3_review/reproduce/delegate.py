"""Create a one-delegate program for each exact INT8 TOSA graph. No replacement of the TOSA weights or operators."""

import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np
import torch
from executorch.backends.arm.ethosu import EthosUCompileSpec
from executorch.backends.arm.ethosu.backend import EthosUBackend
from executorch.exir import to_edge
from executorch.exir._serialize._program import deserialize_pte_binary
from executorch.exir.lowered_backend_module import LoweredBackendModule
from executorch.exir.passes import MemoryPlanningPass

root = Path(__file__).resolve().parent


class IODescription(torch.nn.Module):
    """Only gives the compiler the single input and output signatures. Its nodes are removed by LoweredBackendModule."""

    def __init__(self, shape):
        super().__init__()
        self.shape = tuple(shape)

    def forward(self, x):
        return x.flatten()[: math.prod(self.shape)].clone().reshape(self.shape)


def digest(b):
    return hashlib.sha256(b).hexdigest()


def create(name, tag, source, folder, mac, cap):
    assert not (folder / "model.pte").exists(), folder
    folder.mkdir(parents=True, exist_ok=True)
    for code, op in zip("RDPCF", ("RESCALE", "REDUCE", "PACK", "CASC", "FOLD")):
        os.environ["REGOR_OPT_" + op] = str(int(code in tag))
    spec = EthosUCompileSpec(
        target=f"ethos-u85-{mac}",
        system_config="Ethos_U85_SYS_DRAM_Mid",
        memory_mode=f"Dedicated_Sram_{cap}KB",
        extra_flags=["--optimise=Performance"] + (["--disable-cascading"] if tag == "off" else []),
    ).dump_intermediate_artifacts_to(str(folder))
    res = EthosUBackend._compile_tosa_flatbuffer(source, spec)
    assert not res.external_blocks and not spec.plan_delegate_scratch
    with np.load(folder / "output/out_vela.npz", allow_pickle=False) as npz:

        def shape(pre):
            shape = npz[pre + "_shape"]
            assert len(shape) == 1 and npz[pre + "_elem_size"].tolist() == [1]
            return tuple(int(d) for d in shape[0][-4:])

        ishape, oshape = shape("input"), shape("output")
        meta = {k: digest(npz[k].tobytes()) for k in ("cmd_data", "weight_data")}
        meta["scratch_fast_shape"] = npz["scratch_fast_shape"].tolist()
    assert math.prod(ishape) >= math.prod(oshape)
    a = np.random.default_rng(42).integers(-128, 128, ishape, dtype=np.int8)
    ep = to_edge(
        torch.export.export(IODescription(oshape), (torch.from_numpy(a),), strict=True)
    ).exported_program()
    delegate = LoweredBackendModule(ep, "EthosUBackend", res.processed_bytes, [])
    buf = delegate.buffer(memory_planning=MemoryPlanningPass(alloc_graph_input=False))
    plan = deserialize_pte_binary(buf).program.execution_plan[0]
    assert len(plan.delegates) == 1 and plan.delegates[0].id == "EthosUBackend" and not plan.operators
    assert len(plan.inputs) == len(plan.outputs) == 1
    assert len(plan.chains) == 1 and len(plan.chains[0].instructions) == 1
    meta.update(
        model=name,
        tag=tag,
        source=digest(source),
        input_sha=digest(a.tobytes()),
        input_shape=ishape,
        output_shape=oshape,
        pte=digest(buf),
        out_nbytes=math.prod(oshape),
    )
    (folder / "input.bin").write_bytes(a.tobytes())
    (folder / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    (folder / "model.pte").write_bytes(buf)
    print(name, tag, ishape, oshape, len(buf), meta["cmd_data"][:9], flush=True)
