[All methods](README.md) · [Validation](validation.md)

# Cluster-wise FedAvg

Each source model has its own aggregation group. The caller assigns clients to groups. The library does not infer clusters from update similarity.

## Worked example

```mermaid
flowchart LR
    A["A · 2 · n = 1"] --> P["Source P · weighted mean"]
    B["B · 10 · n = 3"] --> P
    C["C · 20 · n = 1"] --> Q["Source Q · single upload"]
    P --> X["P = 8"]
    Q --> Y["Q = 20"]
    R["No uploads for R"] --> Z["R retains its state and version"]
```

P and Q can share an architecture ID and remain independent. The first two rows were replayed in the audit. R illustrates the inactive-source rule.

## Server algorithm

U denotes participating uploads. Wᵢ is client i’s trained state, nᵢ its sample count and q a scalar coordinate. Each round uses a validated client assignment and a versioned source.

```text
Partition U by assigned source model ID g.
For each planned source g
    If U[g] is empty, retain W[g] and its version.
    Otherwise set N[g] ← sum of nᵢ over U[g].
    For each trainable coordinate q of g
        Wnew[g,q] ← (sum of nᵢ × Wᵢ[q] over U[g]) / N[g]
    Preserve server buffers and advance the active version.
Return the model collection and inactive source IDs.
```

## Implementation

ClusterFedAvg uses the source model ID, not the architecture name. One source per architecture implements architecture-wise averaging. The inactive rule requires the group to be represented in the round plan.

## Interpretation

A singleton group returns its only upload. An overall mean can conceal weak learning in a small group. In the example, pooling all three uploads into a single source would instead produce 10.4.

## Evaluation guidance

Treat this as an isolation baseline. Match client IDs, sample counts and participation with FedDF. Report results by group, including singleton and inactive rounds, before computing a pooled outcome.

## Implementation and sources

- [Server code](https://github.com/AimDj16/FedAggHub/blob/bd74d93ebc5a87cc50b96611139145f3aff421bb/src/fedagghub/averaging.py) · [API and configuration](https://github.com/AimDj16/FedAggHub/blob/bd74d93ebc5a87cc50b96611139145f3aff421bb/docs/averaging.md)
- [FedAvg baseline](fedavg.md). Grouping by a supplied source ID is a FedAggHub policy.

[Next: HeteroFL](heterofl.md)
