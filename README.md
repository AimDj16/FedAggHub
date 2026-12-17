# FedAggHub

FedAggHub is a standalone Python library for federated aggregation. The first
development milestone focuses on model heterogeneity.

[**Explore all seven aggregation methods**](docs/methods/README.md) · [Validation and replay](docs/methods/validation.md) ·
[FA-08A CIFAR-10 pilot and FA-08B readiness](benchmarks/fa08/README.md)

**FA-09A/B** adds [master-free DC-FL S4](docs/dcfl.md) with accuracy as
the primary validation metric and macro-F1 as a supplementary ablation.
Install both extras with `python -m pip install ".[numpy,torch]"`.

**FA-07** adds [FedDF ensemble distillation](docs/feddf.md) through the optional
PyTorch backend. Install it with `python -m pip install ".[torch]"`.

The [NumPy backend](docs/averaging.md) supports sample-weighted averaging,
[explicit parameter maps](docs/mapping.md), [HeteroFL](docs/heterofl.md),
[FedRolex](docs/fedrolex.md) and [NeFL](docs/nefl.md).
Install it with `python -m pip install ".[numpy]"`. The core remains dependency-free.

The optional [client experiment package](docs/attacks/README.md) requires the NumPy extra.

## Install from a checkout

Use Python 3.11 or later in an activated virtual environment. From the repository root run

```sh
python -m pip install .
python -c "import fedagghub as f; print(f.__version__)"
python -m unittest discover -s tests -v
```

The core installation skips tests for optional backends. To run the complete
suite and the worked examples, install both extras in the same environment.

```sh
python -m pip install ".[numpy,torch]"
python -I -m unittest discover -s tests -v
python -I validation/check_method_examples.py
```

For development, use `python -m pip install -e .`. The package has no runtime
dependencies. Building it requires setuptools.

## Describe a cohort

```python
from fedagghub import ArchitectureRelation

relation = ArchitectureRelation("structurally_related")
print(relation.value)
```

Use this value only when the models have a known structural correspondence.
For example, two subnetworks extracted from a common parent may share mapped
coordinates. Independently designed networks with the same output classes
can be described as `arbitrary`. A shared label space alone does not justify
parameter averaging.

See the [architecture specification](docs/architecture.md) for compatibility
rules, development stages and validation criteria.
