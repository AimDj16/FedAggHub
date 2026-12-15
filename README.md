# FedAggHub

FedAggHub is a standalone Python library for federated aggregation. The first
development milestone focuses on model heterogeneity.

**FA-06** adds [NeFL width and depth aggregation](docs/nefl.md). Earlier stages provide [FedRolex rolling selection](docs/fedrolex.md) alongside [HeteroFL server aggregation](docs/heterofl.md) for sequential
classifiers. The package also supports [sample-weighted averaging](docs/averaging.md)
and [explicit parameter maps](docs/mapping.md). Install the numerical backend with
`python -m pip install ".[numpy]"`. The core remains dependency-free.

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
