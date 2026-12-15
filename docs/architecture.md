# FA-00 · Aggregation architecture

## Scope and boundaries

The caller controls client selection, local training, datasets, defence decisions
and evaluation. FedAggHub will consume caller-selected contributions and return
one model or a collection of models with diagnostics. Any reference data for
distillation must be supplied explicitly by the caller.

FA-00 established the architecture vocabulary. FA-01 implements the
[full-state round contract](contracts.md). HeteroFL now supports sequential prefix selection. [FedRolex](fedrolex.md) adds rolling selection.
[NeFL](nefl.md) supports optional blocks and type-specific state. [FedDF](feddf.md) supports cross-architecture ensemble distillation.

## Compatibility

| Declared relationship | Required evidence for aggregation | Candidate strategy |
| --- | --- | --- |
| Identical | Matching named state, shapes, semantics and compatible initialisation | FedAvg |
| Structurally related | Explicit mapping into a parent state for each shared coordinate | HeteroFL, FedRolex, NeFL |
| Arbitrary | Compatible state within each declared group, or aligned task outputs for transfer | Group-wise FedAvg or FedDF |

The relationship describes the cohort. Each strategy independently checks
its own requirements. Never infer neuron correspondence from tensor shape.
For example, the Small, Medium and Deep networks of an intrusion detector
can use separate group models. Their different hidden layers do not
automatically define nested subnetworks. A shared seven-class output also
requires the same ordering and meaning of the seven classes for distillation.

## Component responsibilities

- **Core** owns identifiers, round metadata, validation and result descriptions.
  It uses the Python standard library and treats model payloads as opaque values.
- **Backends** inspect model state and perform tensor operations. They own
  device handling, precision and framework-specific buffer management.
  Importing the core must never initialise a backend.
- **Strategies** choose the distribution plan, compatibility rules, aggregation
  procedure and reconstruction policy. They request backend operations explicitly.
- **Diagnostics** record contributing clients, weight totals and coverage where
  defined. Measurements unavailable to a strategy remain unspecified.

## Round design across development stages

1. Prepare a distribution plan from the round identifier, model collection and
   client assignments. Record the source model version and any index maps.
2. The caller trains locally and returns full model states with client identifiers,
   sample counts and plan references. Reject stale plans, duplicate clients,
   unknown assignments, non-positive counts and empty input before aggregation.
3. Validate named state, shape, dtype and mapping bounds through the backend.
   Require explicit policies for buffers and non-floating state. Never silently
   truncate arrays, substitute zero values or switch strategy.
4. Aggregate into fresh state. For sample-weighted mapped averaging, divide
   each coordinate by the sum of sample counts of its contributors. Preserve
   the previous value when no client contributed and report its lack of coverage.
   Method-specific rules must be documented and tested separately.
5. Return versioned state and diagnostics without modifying caller-owned inputs.
   Grouped averaging keeps distinct model identifiers and reports inactive groups.
   Distillation requires aligned predictions, reference inputs and an explicit
   optimisation configuration.

## Development and evidence

| Stage | Deliverable | Minimum verification |
| --- | --- | --- |
| FA-00 | Installable foundation and specification | Clean wheel installation, isolated import, architecture vocabulary tests |
| FA-01 | Core contracts and backend boundary | Fake backend, invalid inputs, round consistency, immutability |
| FA-02 | FedAvg and architecture-wise FedAvg | Hand-calculated unequal weights, group isolation, single-group equivalence |
| FA-03 | Parameter mapping | Extraction and reconstruction, overlap, uncovered coordinates |
| FA-04 | [HeteroFL](heterofl.md) | Static subnetwork mapping and method-specific state handling |
| FA-05 | FedRolex | Round-dependent selection, wraparound and coverage |
| FA-06 | NeFL | Width and depth correspondence, block-specific aggregation |
| FA-07 | FedDF | Class alignment, ensemble targets and distillation behaviour |
| FA-08 | Comparative validation | Reproducible configurations, numerical tolerances and measured overhead |

Before claiming reproduction, record the paper, reference implementation
revision where available, test fixtures, expected outputs and deviations.
Keep adaptations distinguishable from reproductions. A passing package test
does not establish empirical equivalence.
