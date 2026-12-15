# FA-02 · Full-state averaging

Use the same backend instance for validation and arithmetic. Construct each
ModelSpec with `tuple(backend.describe(source))`. Supply full states through
the [round contract](contracts.md).

```python
from fedagghub.averaging import FedAvg, ClusterFedAvg
from fedagghub.backends.numpy import NumPyBackend
from fedagghub.core import run_round

backend = NumPyBackend(buffers={"counter"})
result = run_round(plan, models, contributions, backend=backend,
                   strategy=ClusterFedAvg(backend))
```

FedAvg requires one shared source. ClusterFedAvg groups by source model ID.
Assign one source per architecture for architecture-wise averaging. Two
independently initialised sources remain separate even with identical shapes.
The caller must establish common initialisation within a group.

For each active group the weight of client i is its sample count divided by
the sum of counts in that group. For example, [2, 8] and [6, 0] with counts
1 and 3 produce [5, 2]. An inactive group retains its source and version.

NumPy states map names to plain arrays. Finite float16/32/64 parameters use
float64 accumulation and return to the source dtype. Explicitly named buffers
retain server values, including floating buffers. Integer and boolean fields
must be declared buffers. Use run_round for validation before arithmetic.
