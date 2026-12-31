"""Inspect the serialized ExecuTorch graphs, including host-side preprocessing."""

import csv
import hashlib
from pathlib import Path

from executorch.exir._serialize._program import deserialize_pte_binary

p = Path(__file__).resolve().parent
data = list(csv.DictReader((p / "checked.csv").open()))
res = []
for r in data:
    f = Path(r["path"]) / "model.pte"
    plan = deserialize_pte_binary(f.read_bytes()).program
    ep = plan.execution_plan[0]
    assert (
        len(plan.execution_plan) == 1
        and len(ep.delegates) == 1
        and ep.delegates[0].id == "EthosUBackend"
    )
    assert len(plan.backend_delegate_data) == 1
    sig = hashlib.sha256(plan.backend_delegate_data[0].data).hexdigest()
    names = [o.name + "." + o.overload for o in ep.operators]
    res.append(
        dict(
            suite=r["suite"],
            tier=r["tier"],
            model=r["model"],
            variant=r["variant"],
            ops=" | ".join(names),
            payload=sig,
        )
    )
    if r["variant"] == "base" and r["suite"] != "cross":
        print(r["model"], names, flush=True)
with (p / "plans.csv").open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(res[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(res)
