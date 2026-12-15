# FedAggHub

FedAggHub is a standalone Python library for federated aggregation. The first
development milestone focuses on model heterogeneity.

[**Explore the six aggregation methods**](docs/methods/README.md) · [Validation and replay](docs/methods/validation.md)

The FA-00 checkout provides the core architecture vocabulary. For the six
implemented methods, use the [FA-07 source](https://github.com/AimDj16/FedAggHub/tree/bd74d93ebc5a87cc50b96611139145f3aff421bb).
The guide includes worked examples, diagrams, pseudocode and implementation
limits for each method.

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
