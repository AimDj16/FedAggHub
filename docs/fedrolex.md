# FA-05 · FedRolex

[Alam et al., NeurIPS 2022](https://proceedings.neurips.cc/paper_files/paper/2022/file/bf5311df07f3efce97471921e6d2f159-Paper-Conference.pdf)
specify rolling extraction in Equation 4 and selective averaging in Section 3.
The [authors’ server](https://github.com/AIoT-MLSys-Lab/FedRolex/blob/813510997e1802eb756d53baa4229c90ce5ac008/resnet_server.py)
and [driver](https://github.com/AIoT-MLSys-Lab/FedRolex/blob/813510997e1802eb756d53baa4229c90ce5ac008/main_resnet.py)
use different conventions. Record the chosen mode with every experiment.

| For hidden width K, relative rate r and zero-based round j | official (default) | paper |
| --- | --- | --- |
| First channel with unit step | (-j) mod K | j mod K |
| Number of channels | ceil(K × r) | floor(K × r), reject zero |
| Width 5, rate 0.5, round 1 | 4, 0, 1 | 1, 2 |
| Hidden matrix or convolution | Uniform | Uniform |
| Affine vectors and classifier | Sequential counters | Uniform |
| Persistent state | Carry forward history | None |

Both modes use consecutive wrapped indices, preserve the order of raw inputs
and class outputs, and propagate selected outputs to the next input. The
relative rate is the client rate divided by global_rate. Supply explicit
client rates, using a new plan for every round. Full-width layers also rotate.
Optional labels restrict classifier aggregation. Omit labels for all classes.
Sample counts are diagnostic only. Uncovered parameters retain their values.

## Why order matters

With the authors’ defaults (overlap=None and weighting=avg), the first
convolution uses equal weights. Inside ResnetServerRoll.combine the server
assigns its counter copy back to self.tmp_counts after each field. Subsequent
vectors and classifier fields therefore read counters incremented earlier
in the same round. Given initial counter 1, uploads 2 then 8 produce
(1 × 2 + 2 × 8) / 3 = 6. Reversing the clients gives 4. Paper mode gives 5
in either order. Preserve the submission order and checkpoint history with
the parent model in official mode. An omitted history is valid only at round 0.

For experiments isolating static versus rolling selection, match rounding,
rotation direction, client order and aggregation explicitly. Equal coverage
of channels over a cycle does not imply equal coverage of all connections
between layers. Non-unit step is an extension and can skip starting positions.

## Example

Install with `python -m pip install ".[numpy]"`. This two-round example uses
synthetic updates. Set convention to "paper" to use the published rule.

```python
import numpy as np
from fedagghub.backends.numpy import NumPyBackend
from fedagghub.core import (ArchitectureRelation, Assignment, Contribution,
                            ModelSpec, ModelState, RoundPlan)
from fedagghub.fedrolex import FedRolex, Layer

backend = NumPyBackend()
state = {"hidden": np.zeros((5, 3), "f4"), "head": np.zeros((2, 5), "f4")}
spec = ModelSpec("p", "dense", 0, tuple(backend.describe(state)))
parent, history = ModelState(spec, state), None
rates = {"small": .5, "large": 1.}
for j in range(2):
    clients = tuple(Assignment(k, parent.spec) for k in rates)
    plan = RoundPlan(str(j), j, ArchitectureRelation.STRUCTURALLY_RELATED, clients)
    strategy = FedRolex.prepare(plan, (Layer("hidden"), Layer("head")), rates,
                               convention="official")
    updates = []
    for client in clients:
        local = strategy.extract(parent, client.client_id, backend=backend)
        local["hidden"] += 1
        updates.append(Contribution(plan.plan_id, j, client, 10, local))
    out = strategy.aggregate(parent, updates, backend=backend, history=history)
    parent, history = out.result.models[0], out.history
np.testing.assert_array_equal(parent.state["hidden"], 2)
```

## Validation and limits

Use ordered layers as in [HeteroFL](heterofl.md). For a projection, supply
`shortcuts=(Shortcut("proj.weight", "block.conv1.weight", "block.conv2.weight"),)`
with Shortcut imported from fedagghub.fedrolex. The projection uses the block
input and final output indices. The caller must ensure skip-path compatibility.

The optional comparison requires PyTorch and the pinned resnet_server.py.
The harness checks its digest, substitutes a local identity for Ray object
retrieval, and runs the original distribute and step methods.

```sh
python validation/compare_fedrolex.py /path/to/resnet_server.py
```

Using NumPy 2.3.5 and PyTorch 2.15.0+cpu, six 20-round sequences passed
with exact indices, tracked counters and zero maximum absolute reconstruction
error. Fixtures include widths 5, 8 and 16, four rates, alternating partial
participation, affine vectors, a residual projection, and full or restricted
labels. Tests use float32 uploads. Paper mode is checked separately against
hand calculations. Dense models are an adaptation. This validation excludes
training, Transformer models, overlap-based shuffling and alternative weighting.
