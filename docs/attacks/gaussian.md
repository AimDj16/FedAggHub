# Gaussian Noise (Model Poisoning)

**Type:** Model poisoning (MPA), untargeted / availability
**Threat model:** A subset of clients add zero-mean Gaussian noise to their
uploaded update:


The local data is untouched. The goal is to **degrade global convergence**, not
to force a specific class — an availability attack, complementary to scaling
(targeted model replacement) and sign flipping (untargeted negation).

## Parameters

- `sigma` — noise standard deviation, `σ >= 0`. `0` is a no-op.
- `client_id`, `seed`, `dataset_id` — deterministic RNG + audit.

## Determinism

The RNG is seeded from `SHA-256("gaussian|dataset_id|seed|client_id")`, so the
same client + seed always produces the same noise vector. This matches
FedAggHub's reproducibility expectations.

## Dtype handling

Draws are cast to the floating array dtype before addition. Non-floating
arrays are copied and listed as skipped. Floating buffers are not distinguished
from parameters. The mapping order affects which values correspond to each name.

## Compatibility

Only NumPy mappings are accepted. See [validation scope](README.md).
