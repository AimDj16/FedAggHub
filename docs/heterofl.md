# FA-04 · HeteroFL server aggregation

## Source review

Diao, Ding and Tarokh, [HeteroFL, ICLR 2021](https://openreview.net/pdf?id=TNkPBBYFkXg),
Section 3.1, equations (1)–(3), defines nested subsets of a global model.
Each coordinate is averaged over the clients whose submodels contain it.
Sections 3.2 and 3.3 describe static batch normalisation and activation
scaling. The non-IID classification experiments exclude untrained output rows.

We reviewed the authors' implementation at revision
[cc40f3e](https://github.com/diaoenmao/HeteroFL-Computation-and-Communication-Efficient-Federated-Learning-for-Heterogeneous-Clients/tree/cc40f3e46b0fab5364d62a1bb623d3764daf179d),
including [src/fed.py](https://github.com/diaoenmao/HeteroFL-Computation-and-Communication-Efficient-Federated-Learning-for-Heterogeneous-Clients/blob/cc40f3e46b0fab5364d62a1bb623d3764daf179d/src/fed.py),
[the convolutional model](https://github.com/diaoenmao/HeteroFL-Computation-and-Communication-Efficient-Federated-Learning-for-Heterogeneous-Clients/blob/cc40f3e46b0fab5364d62a1bb623d3764daf179d/src/models/conv.py)
and [the training driver](https://github.com/diaoenmao/HeteroFL-Computation-and-Communication-Efficient-Federated-Learning-for-Heterogeneous-Clients/blob/cc40f3e46b0fab5364d62a1bb623d3764daf179d/src/train_classifier_fed.py).

| Reference behaviour | FedAggHub implementation |
| --- | --- |
| Federation.split_model, conv branch | Each hidden width is ceil(parent width × local rate / global rate). Prefix indices propagate to the next input axis. |
| Federation.distribute | Keep all original input features, spatial kernel positions and class outputs. Slice biases and normalisation affine vectors with their channels. |
| Federation.combine | Give each eligible client one vote per coordinate. Preserve the parent where coverage is zero. |
| Class-specific output aggregation | Optional server-provided class IDs restrict output weight and bias contributions. All classes are eligible by default. |
| Rate assignment | The caller supplies one rate per planned client. For dynamic allocation, prepare a new plan with a fresh ID each round. |

The denominator is the contributor count. Sample totals remain diagnostics.
For example, values 2 and 10 with 1 and 9 samples give 6 under HeteroFL and
9.2 under [FA-03 sample weighting](mapping.md). Calling run_mapped_round
directly would also bypass classifier restrictions. Use HeteroFL.aggregate.

## Runnable example

Install with `python -m pip install ".[numpy]"`. This example substitutes constant
uploads for client training to make the numerical result easy to verify.

```python
import numpy as np
from fedagghub.backends.numpy import NumPyBackend
from fedagghub.core import (ArchitectureRelation, Assignment, Contribution,
                             ModelSpec, ModelState, RoundPlan)
from fedagghub.heterofl import HeteroFL, Layer

backend = NumPyBackend()
state = {"hidden": np.zeros((4, 3)), "head": np.zeros((2, 4)), "bias": np.zeros(2)}
spec = ModelSpec("parent", "mlp", 0, tuple(backend.describe(state)))
parent = ModelState(spec, state)
a, b = Assignment("a", spec), Assignment("b", spec)
plan = RoundPlan("first", 0, ArchitectureRelation.STRUCTURALLY_RELATED, (a, b))
strategy = HeteroFL.prepare(
    plan, (Layer("hidden"), Layer("head", ("bias",))),
    rates={"a": 0.5, "b": 1.0}, labels={"a": (0,), "b": (0, 1)},
)
updates = []
for client, samples, value in [(a, 1, 2.), (b, 9, 10.)]:
    local = strategy.extract(parent, client.client_id, backend=backend)
    for array in local.values():
        array.fill(value)
    updates.append(Contribution(plan.plan_id, plan.round_id, client, samples, local))

out = strategy.aggregate(parent, updates, backend=backend)
model = out.result.models[0]
np.testing.assert_array_equal(model.state["head"], [[6, 6, 10, 10], [10]*4])
np.testing.assert_array_equal(model.state["bias"], [6, 10])
np.testing.assert_array_equal(out.contributor_counts["bias"], [2, 1])
```

## Scope

Declare layers in forward order. Use weights in (output, input, kernel...)
order and associate one-dimensional affine vectors with their producing layer.
The sequential dense layout is an adaptation of the convolutional rule.
The final classifier is linear. Convolutional features must reduce to one
feature per channel before a dense head. The caller supplies compatible
networks with common initialisation and label ordering. The server cannot
infer these properties from shapes.

This release excludes residual shortcuts, grouped convolutions, attention,
running buffers and depth changes. Local optimisation, static batch
normalisation, activation scaling, masked loss and inference calibration
belong to the caller. Do not infer training accuracy from these numerical tests.

## Reproducing the reference check

In a separate validation environment install NumPy, PyTorch and this package.
Check out the official revision above and supply its local file path.

```sh
python validation/compare_heterofl.py /path/to/official/src/fed.py
```

The harness checks the source digest before importing the authors' class
and supplies its configuration directly. PyTorch is only needed for this
optional check. The standard suite runs with NumPy alone.

On Python 3.12, NumPy 2.3.5 and PyTorch 2.15.0+cpu, all 24 seeded synthetic
rounds passed. The fixtures combine parent widths 5, 8 and 16, five assigned
rates from 1 to 1/16, complete and partial participation, unequal sample
counts, and full or restricted label sets. The global rate was 1. Every
distributed tensor matched exactly. Maximum absolute reconstruction error
was 1.1920929e-7 with absolute and relative tolerances of 1e-6.
The authors accumulate float32 sums and divide afterwards. FedAggHub
accumulates normalised contributions in float64 and restores the source dtype.
