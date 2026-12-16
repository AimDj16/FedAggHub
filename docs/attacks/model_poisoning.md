# Model Poisoning: Scaling and Sign Flipping

**Type:** Model poisoning (MPA)
**Threat model:** A subset of clients modify the **update** they upload. The
local training data is untouched. This models an attacker who can control
the client binary (gradient manipulation) rather than only the data.

## Scaling (model replacement)

Each coordinate of the local update `Δθ` is multiplied by a scalar `η`:


For FedAvg with `|S_t|` participants out of `N` total clients, the classic
choice `η = N / |S_t|` makes the single malicious contribution equal to the
full global step in expectation, effectively replacing the global model with
the attacker's model (Bagdasaryan et al. 2020). Other values of `η` give
amplification (`η > 1`) or damping (`0 < η < 1`).

## Sign flipping

A special case of scaling with `η = -1`: every coordinate is negated. This
models an **untargeted** availability attack that disrupts convergence without
aiming at a specific class.

## Parameters

- `factor` — scalar `η` (scaling).
- `client_id`, `seed`, `dataset_id` — audit metadata.
- `SignFlippingAttack` takes no `factor`; it fixes `η = -1`.

## Compatibility with FedAggHub

The attack expects a mapping `parameter_name -> numpy array` (same shape as
`fedagghub.core.Contribution.state`). It returns a new mapping with the same
keys, shapes and dtypes, so it composes with any aggregation strategy that
consumes `Contribution.state`. For FedDF (PyTorch tensors) an adapter would be
needed; the NumPy-backed strategies work out of the box.

## Reproducibility

Scaling is deterministic; the only recorded metadata is `factor` and the list
of parameter names, hashed by `ScalingPlan.parameters_sha256()`.

## Literature

Bagdasaryan, Veit, Hua, Estrin, Shmatikov. "How to Backdoor Federated
Learning." AISTATS 2020.
