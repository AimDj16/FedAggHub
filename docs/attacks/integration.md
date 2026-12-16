# Integration with FedAggHub Aggregation

The `attacks` package is deliberately independent of `fedagghub`. The active model
hooks require NumPy mappings. Contribution.state is generic and may instead
be a Torch module. Only the NumPy FedAvg combination is exercised here.

## How an attack composes with a round

A data-poisoning attack (`label_flipping`, `backdoor`) changes the client's
local data *before* local training. Its `poison_update` is a no-op, because the
update it uploads is whatever local training produced on the poisoned data.

A model-poisoning attack (`scaling`, `sign_flipping`, `gaussian`) changes the
update *after* local training, before upload.

## Verified in tests

`tests/test_attack_integration.py` builds a real `RoundPlan` + `Contribution`
cohort and calls `fedagghub.core.run_round` with `FedAvg`. It checks:

* `scaling` — aggregated model differs from the clean baseline.
* `gaussian` — aggregated model differs from the clean baseline.
* `sign_flipping` — aggregated model differs from the clean baseline.
* `label_flipping` — `poison_update` is a no-op; aggregated model equals the
  clean baseline (confirming the attack is on the data path, not update path).

## Adding a new attack

1. Subclass `attacks.base.PoisoningAttack`.
2. Implement `poison_data` and/or `poison_update`, and `describe`.
3. Register the attack in `src/attacks/__init__.py:_REGISTRY`.
4. Add unit tests in `tests/test_<name>.py` and, when it touches updates, an
   integration assertion in `tests/test_attack_integration.py`.
