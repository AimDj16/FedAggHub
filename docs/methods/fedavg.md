[All methods](README.md) · [Validation](validation.md)

# FedAvg

One shared model is distributed to all clients. Each client trains locally and the server averages compatible parameter values in proportion to local sample counts.

## Worked example

```mermaid
flowchart LR
    A["Client A · value 2 · n = 1"] --> C["¼ × 2 = 0.5"]
    B["Client B · value 10 · n = 3"] --> D["¾ × 10 = 7.5"]
    C --> E["Global value = 8"]
    D --> E
```

The weights sum to one over participating clients. A uniform client mean would give 6.

## Server algorithm

U denotes participating uploads. Wᵢ is client i’s trained state, nᵢ its sample count and q a scalar coordinate. Each round uses a validated client assignment and a versioned source.

```text
Require one source model and at least one valid upload.
Check client IDs, round, model version, schema and positive counts.
N ← sum of nᵢ over U
For each trainable coordinate q
    Wnew[q] ← sum of (nᵢ / N) × Wᵢ[q] over U
Copy explicitly declared server buffers from the previous state.
Return Wnew and advance the source version once.
```

## Implementation

FedAvg in averaging.py delegates arithmetic to NumPyBackend.weighted_mean. The accumulator is float64 and the result returns to the source dtype. Integer and Boolean fields must be declared buffers.

## What can go wrong

Equal shapes do not establish neuron correspondence. Two independently trained networks may assign different meanings to the same coordinate. The library checks metadata but cannot prove how a client initialised its weights.

## Evaluation guidance

Keep the global checkpoint and client sample-count provenance. In an extreme cancellation probe, the same three float32 values produced 1 or 0 when reordered. Use a stable order and tolerances for replay.

## Implementation and sources

- [Server code](https://github.com/AimDj16/FedAggHub/blob/bd74d93ebc5a87cc50b96611139145f3aff421bb/src/fedagghub/averaging.py) · [API and configuration](https://github.com/AimDj16/FedAggHub/blob/bd74d93ebc5a87cc50b96611139145f3aff421bb/docs/averaging.md)
- [McMahan et al. (2017) · Federated Averaging, Algorithm 1](https://proceedings.mlr.press/v54/mcmahan17a.html)

[Next: Cluster-wise FedAvg](cluster-fedavg.md)
