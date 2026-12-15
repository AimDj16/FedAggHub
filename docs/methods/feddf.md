[All methods](README.md) · [Validation](validation.md)

# FedDF

Each active architecture receives a student initialised from its own clients. All uploaded models then teach every active student on the same unlabelled reference inputs.

## Worked example

For one reference input, the first two uploads belong to prototype A and the third to B.

```mermaid
flowchart TD
    A["A1 · logits (0, 0)"] --> M["Mean logits (2/3, 0)"]
    B["A2 · logits (4, 0)"] --> M
    C["B1 · logits (−2, 0)"] --> M
    M --> P["Softmax target (0.661, 0.339)"]
    P --> S["Update student A"]
    P --> T["Update student B"]
```

At temperature 1 each upload receives one vote. The two A clients have sample counts 1 and 3. Their first-class logits come from biases alone in this fixture. The initial first-class bias is 3 under Algorithm 3 and 2 under uniform reference initialisation.

## Server algorithm

U denotes participating uploads. Wᵢ is client i’s trained state, nᵢ its sample count and q a scalar coordinate. Each round uses a validated client assignment and a versioned source.

```text
For each active source g, initialise its student from U[g].
    Use sample counts (paper) or equal client weights (official).
Freeze an evaluation-mode teacher for each upload in U.
For each unlabelled batch X
    z ← arithmetic mean of teacher logits on X
    p ← softmax(z / T)
    For each student g, minimise KL(p || softmax(student[g](X) / T)).
    Clip gradient norm at 5, take an Adam step and update the schedule.
Return the final active students. Retain inactive models unchanged.
```

## What was compared

The reference harness isolates the official averaging, divergence and student-update routines. The server uses batch-mean forward KL. Averaging probabilities or averaging architecture means would define a different teacher.

## Experimental cost

FedDF needs common feature semantics, aligned class order and reference inputs. The current backend uses the final iterate, clones trusted modules and initialises persistent buffers from the last upload in each group.

## Evaluation guidance

Freeze reference IDs, batch order and budget. Exclude validation and test samples. Compare with ClusterFedAvg using identical initial weights, then vary distillation alone. Record teacher forwards and student steps.

## Implementation and sources

- [Server code](https://github.com/AimDj16/FedAggHub/blob/bd74d93ebc5a87cc50b96611139145f3aff421bb/src/fedagghub/feddf.py) · [API and configuration](https://github.com/AimDj16/FedAggHub/blob/bd74d93ebc5a87cc50b96611139145f3aff421bb/docs/feddf.md)
- [Lin et al. (2020) · FedDF, Appendix B, Algorithm 3](https://proceedings.neurips.cc/paper/2020/file/18df51b97ccd68128e994804f3eccc87-Supplemental.pdf)
- [EPFL FedDF-code · 44dd555](https://github.com/epfml/federated-learning-public-code/tree/44dd5551071969eb354ee2ed091a9ba36c1d5b08/codes/FedDF-code) · [Comparison harness](https://github.com/AimDj16/FedAggHub/blob/bd74d93ebc5a87cc50b96611139145f3aff421bb/validation/compare_feddf.py)

[Next: Validation and replay](validation.md)
