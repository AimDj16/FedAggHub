# Poisoning Attacks for FedAggHub

Client-side poisoning attacks that compose with every aggregation strategy in
`fedagghub`. The package is deliberately independent of `fedagghub`; it only
assumes the update contract `parameter_name -> numpy array` (the shape of
`fedagghub.core.Contribution.state`).

## Status

Canonical baseline set complete and verified end-to-end against
`fedagghub.core.run_round` (96 tests OK).

| Family | Attack | Hook | Registry name |
|---|---|---|---|
| Data poisoning | Label flipping (targeted) | `poison_data` | `label_flipping_targeted` |
| Data poisoning | Label flipping (untargeted) | `poison_data` | `label_flipping_untargeted` |
| Data poisoning | Backdoor (BadNets-style, tabular) | `poison_data` | `backdoor` |
| Model poisoning | Scaling / model replacement | `poison_update` | `scaling` |
| Model poisoning | Sign flipping | `poison_update` | `sign_flipping` |
| Model poisoning | Gaussian noise | `poison_update` | `gaussian` |

## Layout


## Design contract

Every attack subclasses `attacks.base.PoisoningAttack`:

* **Data poisoning** overrides `poison_data(features, labels, sample_ids)` and
  returns modified `(features, labels)`. `poison_update` stays the default no-op.
* **Model poisoning** overrides `poison_update(local_update, global_update)` and
  returns a modified update mapping. `poison_data` stays the default no-op.

Every attack also implements `describe()`, returning a JSON-serializable audit
record (parameters + hashes of selected positions / triggers / parameter names).

## Reproducibility

* Deterministic selection via SHA-256 priority over
  `(dataset_id, seed, client_id, position)`.
* Deterministic Gaussian noise seeded from
  `SHA-256("gaussian|dataset_id|seed|client_id")`.
* Audit hashes exposed via `describe()`:
  `LabelFlippingPlan.positions_sha256()`, `BackdoorPlan.positions_sha256()`,
  `BackdoorPlan.trigger_sha256()`, `ScalingPlan.parameters_sha256()`.

## Quick start

```python
from attacks import build_attack

attack = build_attack(
    "backdoor",
    source_class_index=1,
    target_class_index=0,
    trigger_indices=(0, 40, 908),
    trigger_values=(-1.0, 0.0, 2.0),
    poison_fraction=0.10,
    client_id=3,
    seed=17,
    dataset_id="ton_iot",
)

features, labels = attack.poison_data(features, labels, sample_ids)
poisoned_state = attack.poison_update(local_contribution.state)

python -m unittest discover -s tests -v
# Ran 96 tests ... OK

