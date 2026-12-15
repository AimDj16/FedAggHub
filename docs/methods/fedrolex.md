[All methods](README.md) · [Validation](validation.md)

# FedRolex

The selected channels move between rounds. The paper and the authors’ ResNet implementation use different directions, width rounding and treatment of some weights.

## Worked example

One half-width client selects the same two indices on both axes of a 4 × 4 hidden weight matrix. Each cell below counts how often that connection is selected over four rounds.

| Round | Static | Rolling, paper | Rolling, official |
| --- | --- | --- | --- |
| 0 | 0, 1 | 0, 1 | 0, 1 |
| 1 | 0, 1 | 1, 2 | 3, 0 |
| 2 | 0, 1 | 2, 3 | 2, 3 |
| 3 | 0, 1 | 3, 0 | 1, 2 |

| Output channel | Static counts across inputs 0–3 | Rolling counts across inputs 0–3 |
| --- | --- | --- |
| 0 | 4 · 4 · 0 · 0 | 2 · 1 · **0** · 1 |
| 1 | 4 · 4 · 0 · 0 | 1 · 2 · 1 · **0** |
| 2 | 0 · 0 · 0 · 0 | **0** · 1 · 2 · 1 |
| 3 | 0 · 0 · 0 · 0 | 1 · **0** · 1 · 2 |

Static coverage is 4/16. Rolling coverage is 12/16. Each rolling channel appears twice, yet four input–output pairs are never selected. Both rolling directions gave these counts.

## Server algorithm

U denotes participating uploads. Wᵢ is client i’s trained state, nᵢ its sample count and q a scalar coordinate. Each round uses a validated client assignment and a versioned source.

```text
For round j, layer width K, relative rate r and step s
    Paper mode selects floor(Kr) channels starting at (j × s) mod K.
    Official mode selects ceil(Kr) starting at (−j × s) mod K.
Wrap indices modulo K and propagate them through layers and shortcuts.
Keep the assigned maps for extraction and reconstruction.
For each covered coordinate, average eligible client values.
    In official mode, for vectors and head fields in submission order
        Weight each eligible value by its current counter, initially 1.
        Increment its counter and divide the weighted sum by total weight.
Retain uncovered values. Return model and any updated counter history.
```

## Order effect verified

With current counters initially 1, the official classifier path gives later submissions higher weights. Uploads 2 then 10 yield (2 + 2 × 10) / 3 = 7.33. Reversing them gives 4.67. Paper mode gives 6 in both orders.

## Scope

The default is official mode. Carry its counter state into the next round. The tested path uses unit step and no overlap shuffle. Equal channel exposure alone does not establish equal connection exposure.

## Evaluation guidance

For a controlled static-versus-rolling comparison, use paper mode, unit step and widths for which Kr is integral. Report the reference-code setting separately and record the exact client order.

## Implementation and sources

- [Server code](https://github.com/AimDj16/FedAggHub/blob/bd74d93ebc5a87cc50b96611139145f3aff421bb/src/fedagghub/fedrolex.py) · [API and configuration](https://github.com/AimDj16/FedAggHub/blob/bd74d93ebc5a87cc50b96611139145f3aff421bb/docs/fedrolex.md)
- [Alam et al. (2022) · FedRolex, Equation 4](https://proceedings.neurips.cc/paper_files/paper/2022/file/bf5311df07f3efce97471921e6d2f159-Paper-Conference.pdf)
- [ResnetServerRoll · 8135109](https://github.com/AIoT-MLSys-Lab/FedRolex/blob/813510997e1802eb756d53baa4229c90ce5ac008/resnet_server.py) · [Comparison harness](https://github.com/AimDj16/FedAggHub/blob/bd74d93ebc5a87cc50b96611139145f3aff421bb/validation/compare_fedrolex.py)

[Next: NeFL and NeFedAvg](nefl.md)
