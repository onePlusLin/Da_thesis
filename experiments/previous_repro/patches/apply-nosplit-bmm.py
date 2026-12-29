"""Keep nn.batch_matmul on Host (matching baseline, since ZigZag has no valid
loop ordering for it on Carfield) while still splitting dense layers."""
from pathlib import Path

root = Path("/match/match/matcha")

g = root / "graph.py"
s = g.read_text()
old = "                self.super_nodes.append(SuperNode("
assert s.count(old) == 1
s = s.replace(old, "                _is_bmm = main_node_op.op.name == \"nn.batch_matmul\"\n" + old)
old = "                    sub_nids = list(nid for nid in matched_nids),\n                ))"
assert s.count(old) == 1
s = s.replace(old, old + "\n                self.super_nodes[-1].is_bmm = _is_bmm")
g.write_text(s)

o = root / "optimize.py"
s = o.read_text()
# Disable accelerator super-nodes for batch_matmul
old = "        node_vars.append((start, end, duration, interval, active, chunks))\n"
assert s.count(old) == 1
s = s.replace(old, "        if getattr(node, 'is_bmm', False):\n"
                   "            model.add(active == 0)\n" + old)
# Allow base node to stay on Host when all its super-nodes are batch_matmul
old = "            # Do not split an accelerator-matched layer onto scalar Host fallback.\n" \
      "            model.add(node_active_vars[n] == 0)"
assert s.count(old) == 1
s = s.replace(old, "            if not any(getattr(super_nodes[sid - len(nodes)], 'is_bmm', False) for sid in graph.nid_to_sid[n]):\n"
                   "                # Do not split an accelerator-matched layer onto scalar Host fallback.\n"
                   "                model.add(node_active_vars[n] == 0)")
o.write_text(s)
print("keep-bmm-host applied")
