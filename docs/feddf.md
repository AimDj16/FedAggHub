# FA-07 · FedDF ensemble distillation

## Source review

Lin et al., [NeurIPS 2020, Algorithm 1 and AVGLOGITS](https://proceedings.neurips.cc/paper/2020/file/18df51b97ccd68128e994804f3eccc87-Paper.pdf)
and [Appendix B, Algorithm 3](https://proceedings.neurips.cc/paper/2020/file/18df51b97ccd68128e994804f3eccc87-Supplemental.pdf)
describe one student per model prototype. The server initialises each student
from compatible uploads and distils the ensemble of all participating clients
on unlabelled reference inputs.

The [EPFL implementation](https://github.com/epfml/federated-learning-public-code/tree/44dd5551071969eb354ee2ed091a9ba36c1d5b08/codes/FedDF-code)
groups clients by architecture in pcode/master.py. Its README selects
noise_knowledge_transfer with update_student_scheme=avg_logits. We follow
that example explicitly because the solver also offers other objectives.

| Choice | Behaviour in FedAggHub |
| --- | --- |
| Distillation(initialisation="paper"), default | Weight initial parameters by sample count within the prototype as in Algorithm 3, line 11. |
| Distillation(initialisation="official") | Uniform mean within the prototype as in pcode/aggregation/fedavg.py. |
| Classifier targets | One vote per uploaded model across all active prototypes, including the student's own group. |
| Persistent buffers | Initialise from the last submitted model of the group. Training may subsequently update BN statistics. |
| Inactive prototypes | Preserve their original state and version. |

For logits z from m teachers, the target is softmax((sum of z / m) / T).
Minimise KL(target || student) using batch-mean reduction, with temperature
T applied to both distributions and no extra T-squared multiplier. Averaging
probabilities would generally produce a different target. Client sample counts
affect only the paper initialisation. A group with three uploads contributes
three votes to the teacher ensemble even if another group has just one.

## Runnable two-architecture example

Install with `python -m pip install ".[torch]"`. The synthetic models below
stand in for trusted client uploads. In experiments, clients sharing a source
must start from that source's distributed parameters.

```python
import torch
from torch import nn
from fedagghub.backends.torch import TorchBackend
from fedagghub.core import (ArchitectureRelation, Assignment, Contribution,
                            ModelSpec, ModelState, RoundPlan, run_round)
from fedagghub.feddf import Distillation, FedDF

torch.manual_seed(42)
backend = TorchBackend()
factories = {
    "small": lambda: nn.Linear(4, 2),
    "deep": lambda: nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 2)),
}
models = {}
for key, build in factories.items():
    net = build()
    spec = ModelSpec(key, key, 0, tuple(backend.describe(net)))
    models[key] = ModelState(spec, net)

keys = ("small", "small", "deep")
clients = tuple(Assignment(str(i), models[k].spec) for i, k in enumerate(keys))
plan = RoundPlan("first", 0, ArchitectureRelation.ARBITRARY, clients)
updates = [Contribution("first", 0, a, n, factories[k]())
           for a, n, k in zip(clients, (10, 30, 15), keys)]
strategy = FedDF(backend, [torch.randn(16, 4) for _ in range(3)],
                 class_orders={k: ("normal", "attack") for k in models},
                 config=Distillation(initialisation="paper"))
out = run_round(plan, models, updates, backend=backend, strategy=strategy)
assert len(out.models) == 2 and all(m.spec.version == 1 for m in out.models)
```

## Operational contract

- Use one source ID per prototype and the same backend instance throughout.
  Supply trusted in-memory nn.Module instances that support deep copying.
  Never deserialise or execute untrusted client code. Load validated tensor
  states into server-owned architectures before calling FedAggHub.
- Input preprocessing, feature meanings and ordered class names must agree.
  The adapter checks declared orders and output shapes. It cannot infer
  semantic alignment. Models must return raw floating logits shaped
  [batch, classes]. Use float32 or float64 parameters with compatible inputs.
- Supply a finite iterable of unlabelled tensor batches. It is materialised
  on construction. Keep reference inputs separate from held-out test data.
  Each batch gives one Adam update per active student. All students use the
  same batches and frozen evaluation-mode teachers. The backend defaults to
  CPU, learning rate 0.001, temperature 1, cosine annealing over the supplied
  batches and gradient norm clipping at 5. Each round starts fresh optimisers.
- Active outputs are evaluation-mode modules on the backend device. The
  caller controls random seeds, training-mode batch size constraints and
  reference sampling. This fixed-budget implementation returns the last
  iterate. It omits validation-based checkpoint selection, early stopping,
  generated data and the original distributed training infrastructure.

## Reproducing the numerical comparison

Install PyTorch and FedAggHub, then use the pinned checkout above.

```sh
python validation/compare_feddf.py /path/to/federated-learning-public-code/codes/FedDF-code
```

The harness verifies four source digests and compiles only ModuleState,
_fedavg, BaseKTSolver's constructor and divergence, and
NoiseKTSolver.update_student. A local adapter supplies the unpacked model
states. The harness controls batches, Adam and the cosine schedule. This
isolates the referenced arithmetic from the original distributed runtime.

Thirty seeded CPU cases covered one or two prototypes, unequal sample counts,
one to five batches, temperatures 1 and 2, and ordinary or amplified inputs.
With PyTorch 2.15.0+cpu, initial states, ensemble mean logits and final
parameters had zero maximum absolute error in official mode. These synthetic
comparisons do not establish accuracy or convergence on a real dataset.
Separate tests cover paper weighting, inactive models and input isolation.
