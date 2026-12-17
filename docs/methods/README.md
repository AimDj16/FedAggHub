# Aggregation methods

[Project home](../../README.md) · [Paper evidence](paper-evidence.md) · [Validation and replay](validation.md) · [Numerical checks](../../validation/check_method_examples.py)

Start with the relationship between the client models. A shared output vocabulary permits knowledge transfer. Averaging weights also requires a meaningful correspondence between parameters.

| Method | When to use it | What the example shows |
| --- | --- | --- |
| [FedAvg](fedavg.md) | One aligned model | How sample counts change the mean |
| [Cluster-wise FedAvg](cluster-fedavg.md) | Independent source models | Why two groups remain separate even with identical architectures |
| [HeteroFL](heterofl.md) | Nested widths | Which clients train each prefix |
| [FedRolex](fedrolex.md) | Nested widths with rotating selections | How channel coverage can hide untouched connections |
| [NeFL](nefl.md) | Compatible widths and removable blocks | Which weights are shared and which stay specific to a type |
| [FedDF](feddf.md) | Different models with common inputs and class order | How one ensemble teaches several students |
| [DC-FL S4](../dcfl.md) | A shared unlabelled pool and separate labelled validation | How one frozen source teaches the others and candidates are accepted or restored |

## Read the examples together

For two uploads of 2 and 10 with sample counts 1 and 3, FedAvg gives 8. HeteroFL gives 6 on a shared coordinate. In the FedRolex reference path, a shared classifier coordinate with an initial counter of one gives 7.33 in this order or 4.67 in reverse order. These values follow different aggregation rules.

## Package conventions

The first six pages describe the [FA-07 implementation](https://github.com/AimDj16/FedAggHub/tree/bd74d93ebc5a87cc50b96611139145f3aff421bb) and link to the relevant API examples and primary sources. Each algorithm describes one server round. The caller controls client training, data partitioning and participation.

- FedAvg, ClusterFedAvg and FedDF use `run_round`.
- HeteroFL and FedRolex use `prepare`, `extract` and `aggregate`. The general mapped averaging routine has different weighting semantics.
- NeFL requires a shared parent plus separate state for each submodel type.

When changing an algorithm, update its worked example, pseudocode, defaults, tests and pinned evidence together. Record which behaviours come from a paper, an authors’ implementation or a FedAggHub adaptation.
