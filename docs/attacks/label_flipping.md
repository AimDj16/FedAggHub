# Label Flipping Attack

**Type:** Data poisoning (DPA)
**Threat model:** A subset of clients are malicious and control the labels in
their own local training data. They cannot see other clients' data or the
server's aggregation logic.

## Mechanism

Before local training, a malicious client finds all samples whose label equals
`source_class_index` and relabels them to `target_class_index` (targeted mode).
The features are not modified — only the labels.

## Variants

| Variant | Behaviour | Typical goal |
|---|---|---|
| Targeted | `source -> target` | Misclassify a specific class (e.g. backdoor traffic as benign) |
| Untargeted | `label -> (label + 1) mod C` | Degrade overall accuracy |

## Parameters

- `source_class_index` — class whose labels are flipped.
- `target_class_index` — class the source becomes (targeted mode only).
- `poison_fraction` — fraction of eligible samples to flip, in `[0, 1]`.
- `client_id` — deterministic seed component; same client + seed = same samples.
- `seed` — master reproducibility seed.
- `num_classes` — number of classes (untargeted shift only).
- `dataset_id` — dataset tag for audit logs.

## Compatibility with FedAggHub

Label flipping is purely client-side; it does not touch the update format
FedAggHub aggregates. It therefore composes with **every** aggregation method
(FedAvg, ClusterFedAvg, HeteroFL, FedRolex, NeFL, FedDF) without modification.

## Reproducibility

Selection uses a SHA-256 priority over `(dataset_id, seed, client_id, position)`
so runs are deterministic across machines and Python versions. The selected
positions are hashed (`LabelFlippingPlan.positions_sha256()`) and recorded by
`describe()` so a run can be replayed.

## Literature

Label flipping is the canonical data-poisoning baseline in federated learning
surveys (e.g. Tolpegin et al. 2020 on targeted label flipping in FL).
