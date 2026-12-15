# FA-06 · NeFL and NeFedAvg

## Method and source review

Kang et al., [NeFL, Algorithm 2](https://arxiv.org/pdf/2308.07761),
distinguish consistent parameters shared across eligible clients from
inconsistent parameters held separately for each submodel type. The
[project page](https://honggkang.github.io/nefl/) links to the
[reference repository](https://github.com/honggkang/nested-federated-learning/tree/7a969136ffdde1d4a3a10cdf6864e8e5bee04bee).
We reviewed NeFL-toy.py, NeFL-pre-resnet.py, utils/util.py and the
ResNet NeFedAvg function in utils/NeFedAvg.py at that revision.

| State | Aggregation rule |
| --- | --- |
| Shared weights | Average each coordinate equally over clients containing its block and that coordinate. |
| Batch normalisation affine parameters and floating statistics | Average within each submodel type. |
| Learned residual step sizes | Average within each submodel type. |
| num_batches_tracked | Add submitted counters to the previous type counter as in the reference. |
| Inactive submodel type | Preserve its specific state. Shared weights can still change. |

Client sample counts are recorded for diagnostics. An architecture with two
participants contributes twice as many terms as a single participant on
shared coordinates. The method does not average the group means equally.

## Width and depth

The plan references a single parent containing only consistent fields.
Declare width-scaled axes by name. The server takes the first ceil(rate × size)
positions along each declared axis. All other axes retain their full extent.
Use axis 0 for stem outputs, axes 0 and 1 for hidden convolution channels,
axis 1 for the classifier input, and no axes for the classifier bias.
A block ID on Shared makes the entire field conditional on block membership.
Declare all tensors of a removable residual branch with the same ID.

The caller provides compatible submodel architectures, masks, and per-type
schemas. Always include a full-width, full-depth type, even when no client
is assigned to it. The caller must ensure that removal preserves tensor
compatibility, residual paths and class semantics. This interface cannot
align independently designed networks automatically.

## Example

Install with `python -m pip install ".[numpy]"`. This synthetic example uses a
narrow client without a residual block and a wide client with that block.

```python
import numpy as np
from fedagghub.backends.numpy import NumPyBackend
from fedagghub.core import (ArchitectureRelation, Assignment, Contribution,
                            ModelSpec, ModelState, RoundPlan)
from fedagghub.nefl import NeFL, Shared, Submodel

backend = NumPyBackend()
shared = {"stem": np.zeros((4, 3)), "res": np.zeros((4, 4)), "head": np.zeros((2, 4))}
layout = {"stem": Shared((0,)), "res": Shared((0, 1), "r"), "head": Shared((1,))}
spec = ModelSpec("global", "net", 0, tuple(backend.describe(shared)))
parent = ModelState(spec, shared)
types = {"small": Submodel(.5), "full": Submodel(1., {"r"})}
specific = {"small": {"bn": np.ones(2)}, "full": {"bn": np.ones(4), "step": np.ones(1)}}
schemas = {k: tuple(backend.describe(v)) for k, v in specific.items()}
clients = (Assignment("a", spec), Assignment("b", spec))
plan = RoundPlan("first", 0, ArchitectureRelation.STRUCTURALLY_RELATED, clients)
server = NeFL(plan, layout, types, {"a": "small", "b": "full"}, schemas)
updates = []
for client, value in zip(clients, (2., 8.)):
    upload = server.extract(parent, specific, client.client_id, backend=backend)
    for field in upload.values():
        field.fill(value)
    updates.append(Contribution("first", 0, client, 10, upload))
out = server.aggregate(parent, specific, updates, backend=backend)
np.testing.assert_array_equal(out.parent.state["stem"][:, 0], [5, 5, 8, 8])
np.testing.assert_array_equal(out.parent.state["res"], 8)
np.testing.assert_array_equal(out.specific["small"]["bn"], 2)
```

Checkpoint out.parent and out.specific together. Rebuild the next plan with
the updated parent spec and a fresh plan ID. Specific payloads are checked
against schemas but carry no independent version. For integer BN counters,
pass their full names to NumPyBackend(buffers=...). Counters are exceptions
to the usual server-owned buffer policy. Omit them if using static BN.

## Uncovered coordinates

The official code clears the prefix of each shared block up to the largest
participating width before checking which clients enabled that block. If
only shallow clients participate, an omitted deep block can therefore lose
part of its prior state. FedAggHub preserves uncovered values by default.
For comparison with the pinned routine, set `official_zeroing=True` on NeFL.
This setting also clears uncovered prefix coordinates in partially trained
blocks. Record the policy with experimental results.

## Reference validation

With the installed wheel, PyTorch, NumPy and the pinned checkout, run

```sh
python validation/compare_nefl.py /path/to/nested-federated-learning/utils
```

The harness verifies source digests and uses the authors' extraction and
aggregation functions. It omits disabled tensors from extracted dictionaries
before comparison because FedAggHub represents depth by absent fields.
It compares the shared state, separate BN dictionaries and step dictionaries.
The official global BN copy is redundant with the largest type and is not
stored separately. The adapter uses float64 accumulation before casting back.

All 36 seeded float32 fixtures passed with official zeroing, absolute and
relative tolerance 1e-6 and maximum absolute error 2.3841858e-7. They cover
width-only, depth-only and combined scaling, widths 5 and 8, several
participation patterns and unequal sample counts. The default preservation
policy produced different omitted-block values in 12 fixtures. These are
constructed cases, not an estimate of frequency in real training.

The scope is server aggregation. The validation excludes model construction,
local optimisation of residual steps, end-to-end accuracy and the separate
vision transformer implementation.
