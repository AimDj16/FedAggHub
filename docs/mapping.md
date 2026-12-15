# FA-03 · Mapping local states to a shared parent

Install with `python -m pip install ".[numpy]"`. The following example uses
two overlapping selections and leaves the fourth coordinate untouched.

```python
import numpy as np
from fedagghub.backends.numpy import NumPyBackend
from fedagghub.core import (ArchitectureRelation, Assignment, Contribution,
                             ModelSpec, ModelState, RoundPlan)
from fedagghub.mapping import (ClientMap, FieldMap, MappedPlan, extract_submodel,
                                run_mapped_round)

backend = NumPyBackend()
state = {"w": np.array([1., 2., 3., 4.])}
spec = ModelSpec("global", "parent", 0, tuple(backend.describe(state)))
parent = ModelState(spec, state)
a, b = Assignment("a", spec), Assignment("b", spec)
plan = RoundPlan("selection-0", 0, ArchitectureRelation.STRUCTURALLY_RELATED, (a, b))
mapped = MappedPlan(plan, (
    ClientMap("a", (FieldMap("w", ((0, 1),)),)),
    ClientMap("b", (FieldMap("w", ((1, 2),)),)),
))
updates = []
for assignment, count, value in [(a, 1, 2.), (b, 3, 10.)]:
    local = extract_submodel(mapped, parent, assignment.client_id, backend=backend)
    local["w"].fill(value)  # Stand-in for local training
    updates.append(Contribution(plan.plan_id, plan.round_id, assignment, count, local))

out = run_mapped_round(mapped, parent, updates, backend=backend)
np.testing.assert_array_equal(out.result.models[0].state["w"], [2, 8, 10, 4])
np.testing.assert_array_equal(out.sample_totals["w"], [1, 4, 3, 0])
np.testing.assert_array_equal(out.contributor_counts["w"], [1, 2, 1, 0])
```

Each assignment references the parent. The server retains the same immutable
map for distribution and reconstruction. Issue a fresh plan ID whenever
indices change. A shape check cannot detect a client permuting its values.

Each field uses the Cartesian product of ordered, distinct indices per axis.
For example, ((2, 0), (1, 0)) selects rows 2 and 0 and columns 1 and 0
in that order. Scalars use (). Every field needs a map, including buffers.
The caller is responsible for consistent neuron correspondence across layers.

For each covered parameter, divide the weighted sum by the participating
sample count at that coordinate. Counts and sample totals exclude buffers.
The NumPy backend preserves uncovered coordinates and server buffers, uses
float64 accumulation and bounds total samples to signed int64. It allocates
dense diagnostics, which may be costly for large parent models.

This interface supports partial participation with a single shared parent.
It does not select indices, omit whole layers or infer model compatibility.
For static prefixes see [HeteroFL](heterofl.md). For rolling windows see [FedRolex](fedrolex.md). For optional blocks see [NeFL](nefl.md).
