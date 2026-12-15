[All methods](README.md) · [Validation](validation.md)

# NeFL and NeFedAvg

The server shares compatible coordinates across widths and depths. Batch normalisation and learned residual step sizes are stored separately for each submodel type.

## Worked example

```mermaid
flowchart TD
    S["Shallow clients S1 = 2 and S2 = 4"] --> A["Shared stem · mean of 2, 4 and 12 = 6"]
    L["Full client L = 12"] --> A
    S --> B["Small-type BN · mean = 3"]
    L --> C["Full-type BN · value = 12"]
    L --> D["Deep block · only L contributes 12"]
```

S₁ and S₂ are narrow, shallow clients. L is a full-depth client. The stem prefix averages individual clients. Averaging the two group means instead would give 7.5.

## Server algorithm

U denotes participating uploads. Wᵢ is client i’s trained state, nᵢ its sample count and q a scalar coordinate. Each round uses a validated client assignment and a versioned source.

```text
Declare each type’s width, enabled blocks and specific state.
For each assigned client, extract the enabled shared fields.
    Scale only declared axes by ceiling-rounded width prefixes.
    Attach its type-specific BN and residual step parameters.
For each shared coordinate q
    Average only clients whose enabled tensors cover q.
    If uncovered, preserve q by default. Reference mode clears the prefix
    up to the widest participating rate, retaining the remainder.
Average floating specific fields within type. Accumulate BN counters.
Return shared parent, per-type state and coverage counts.
```

## Edge case verified

In the audit fixture the old residual matrix is filled with 9. With only shallow half-width clients, default preservation leaves it intact. Reference zeroing clears the upper-left 2 × 2 region even though nobody uploaded the block.

## Scope

The caller defines removable blocks and residual compatibility. An omitted block is not a zero update. Per-type state is schema-checked but has no independent version. Learned step optimisation is external.

## Evaluation guidance

Use preservation for the primary experiment and disclose it. Repeat with official_zeroing=True as a sensitivity check. Save the shared parent and all specific states atomically, including the BN counter policy.

## Implementation and sources

- [Server code](https://github.com/AimDj16/FedAggHub/blob/bd74d93ebc5a87cc50b96611139145f3aff421bb/src/fedagghub/nefl.py) · [API and configuration](https://github.com/AimDj16/FedAggHub/blob/bd74d93ebc5a87cc50b96611139145f3aff421bb/docs/nefl.md)
- [Kang et al. · NeFL, Algorithm 2](https://arxiv.org/pdf/2308.07761)
- [NeFedAvg and extraction utilities · 7a96913](https://github.com/honggkang/nested-federated-learning/tree/7a969136ffdde1d4a3a10cdf6864e8e5bee04bee/utils) · [Comparison harness](https://github.com/AimDj16/FedAggHub/blob/bd74d93ebc5a87cc50b96611139145f3aff421bb/validation/compare_nefl.py)

[Next: FedDF](feddf.md)
