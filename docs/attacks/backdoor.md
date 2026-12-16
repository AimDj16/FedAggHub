# Backdoor (BadNets-style, tabular)

**Type:** Data poisoning (DPA), targeted + conditional
**Threat model:** A subset of clients stamp a fixed feature-space trigger into
a fraction of their source-class samples and relabel them to a target class.
At inference, any input carrying the trigger is classified as the target class.

## Mechanism

For each selected source-class row `x`:


After training + aggregation the global model learns the shortcut
`trigger => target_class`. Clean source-class inputs keep their original class,
which is what distinguishes a backdoor from pure label flipping.

## Why tabular/IDS

Network features have no spatial correlation, so a trigger is a sparse set of
(feature_index, value) pairs rather than a pixel patch. In-bounds triggers
(values within the normal feature distribution) are stealthier; out-of-bounds
triggers (values clearly outside the range) are stronger but easier to detect
with feature-distribution analysis.

## Parameters

- `source_class_index` / `target_class_index` — class pair.
- `trigger_indices` / `trigger_values` — sparse trigger definition.
- `poison_fraction` — fraction of eligible rows to poison.
- `client_id` / `seed` / `dataset_id` — deterministic selection + audit.

## Compatibility with FedAggHub

Like label flipping, the backdoor only modifies client-local data before local
training, so it composes with every aggregation method (FedAvg, ClusterFedAvg,
HeteroFL, FedRolex, NeFL, FedDF) without changes to aggregation code.

## Reproducibility

Selection uses a SHA-256 priority over `(dataset_id, seed, client_id, position)`.
`BackdoorPlan` exposes `positions_sha256()` and `trigger_sha256()`; both are
reported by `describe()` for replay checks.

## Literature

BadNets (Gu et al. 2017) is the canonical backdoor. For FL: Bagdasaryan et al.
2020 ("How to Backdoor Federated Learning") and Sun et al. 2019 (targeted
poisoning). Tabular/IDS backdoor evaluations on ToN-IoT / 5G-NIDD / CICIoT2023
commonly use UDPFlood->Benign or DDoS->Benign with 3 sparse features.
