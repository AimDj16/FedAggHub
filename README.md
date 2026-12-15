# FedAggHub

FedAggHub is a standalone Python library for federated aggregation. The first
development milestone focuses on model heterogeneity.

**FA-03** adds [parameter mapping](docs/mapping.md) alongside sample-weighted FedAvg and cluster-wise FedAvg to the
[round contracts](docs/contracts.md). Install the optional reference backend
with `python -m pip install ".[numpy]"`. See [averaging](docs/averaging.md).

## Install from a checkout

Use Python 3.11 or later in an activated virtual environment. From the repository root run

```sh
python -m pip install .
python -c "import fedagghub as f; print(f.__version__)"
python -m unittest discover -s tests -v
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
