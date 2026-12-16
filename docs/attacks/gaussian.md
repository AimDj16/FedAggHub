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

Noise is generated in the parameter's own floating dtype and added without
promotion — `float32` parameters stay `float32`. Non-floating arrays (e.g.
integer buffers) raise `TypeError` because adding Gaussian noise to them is
undefined for this attack.

## Compatibility with FedAggHub

Expects the same mapping `parameter_name -> numpy array` contract as
`fedagghub.core.Contribution.state`. Returns a new mapping with identical
keys/shapes/dtypes, so it composes with any NumPy-backed aggregation strategy
(FedAvg, ClusterFedAvg, HeteroFL, FedRolex, NeFL).

## Role in the canonical triad

| Attack | Direction | Target |
|---|---|---|
| Scaling / model replacement | Amplify | Targeted misclassification |
| Sign flipping | Negate | Untargeted disruption |
| **Gaussian noise** | Perturb | Untargeted disruption |

Reporting all three gives reviewers the standard MPA baseline set.
