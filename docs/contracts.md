# FA-01 · Full-state round contracts

Import the public types from `fedagghub.core`. The caller owns the current
round plan and source model collection. Use a fresh plan ID for every
distribution, including retries with different assignments.

1. Describe named fields with `FieldSpec(name, shape, dtype, role)`. Use
   an empty shape for a scalar. Dtype and role strings must use the same
   vocabulary as the backend. Field order is canonicalised by name.
2. Define a `ModelSpec(model_id, architecture_id, version, fields)` for each
   source and wrap the payload in `ModelState(spec, state)`. Distinct model
   IDs may share an architecture. Each architecture ID has one schema.
3. Bind one source to each client with `Assignment(client_id, source)`.
   Create a `RoundPlan(plan_id, round_id, relation, assignments)`.
   Include a planned assignment for every source. Only a subset of clients
   needs to return a contribution.
4. Supply `Contribution(plan_id, round_id, assignment, sample_count, state)`
   for each participant. Use full model states and positive integer counts.
5. Execute the round with a backend and a strategy supplied by the caller.

```python
from fedagghub.core import run_round

result = run_round(plan, models, contributions, backend=backend, strategy=strategy)
next_models = {model.spec.model_id: model for model in result.models}
```

The [executable tests](../tests/test_contracts.py) show a two-architecture
cohort and a deliberately mutating test strategy. It exercises isolation
without implementing an averaging algorithm.

## Responsibilities and guarantees

`Backend.describe` must inspect the complete state without modifying it.
`Backend.clone` must return independent storage, including nested tensors.
The core checks names, shapes, dtypes and roles. The backend must validate
payload integrity. The strategy must establish semantic compatibility,
including common initialisation where required, and handle buffers explicitly.

`Strategy.aggregate` receives the immutable plan, cloned source payloads
keyed by model ID and a tuple of cloned contributions in submission order.
It returns a mapping with exactly the original model IDs. The core checks
active outputs against the source schema and increments each active version
once. For sources with no contributors it discards the strategy output and
copies the original state and version. Results follow first assignment order.

`AggregationResult` records plan ID, round ID, model states, contributor IDs,
total submitted samples and inactive model IDs. Counts describe participation,
not effective strategy weights. Metadata is frozen. Returned payloads are
caller-owned and may be mutable.

## Limits

This contract checks consistency against the supplied plan. The caller must
track freshness across calls and authenticate client identities. Matching
metadata cannot prove the provenance of a payload. The core does not retain
round history. Mapped submodels and knowledge transfer to inactive groups
will require explicit extensions before those strategies are supported.
