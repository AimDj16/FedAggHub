[All methods](README.md) · [Validation](validation.md)

# HeteroFL

A narrow client receives the first channels of a shared parent. Larger clients contain the same prefix and can also train outer coordinates. Eligible clients contribute equally.

## Worked example

Each column denotes one channel of a four-channel parent.

| State | Channel 0 | Channel 1 | Channel 2 | Channel 3 |
| --- | ---: | ---: | ---: | ---: |
| A, half width | 2 | 2 | absent | absent |
| B, full width | 10 | 10 | 10 | 10 |
| Contributors | 2 | 2 | 1 | 1 |
| **Reconstructed** | **6** | **6** | **10** | **10** |

The sample counts are 1 and 3. Shared coordinates receive (2 + 10) / 2 = 6. Only B trained the outer two coordinates. Generic FA-03 weighting would give 8 on the shared prefix.

## Server algorithm

U denotes participating uploads. Wᵢ is client i’s trained state, nᵢ its sample count and q a scalar coordinate. Each round uses a validated client assignment and a versioned source.

```text
For each client i and hidden layer of width K
    m ← ceil(K × local_rate[i] / global_rate)
    Select channels 0 to m−1 and propagate indices to the next input.
Keep all raw input features, kernel positions and output classes.
Extract the submodel and receive its trained state.
For each parent coordinate q, collect uploads covering q.
    For classifier rows, exclude clients without that label if declared.
    Average eligible values uniformly, or keep W[q] if none qualify.
Return the parent, contributor counts and sample totals.
```

## Scope

The sequential adapter covers dense and convolutional layers, affine vectors and a linear classifier. It assumes a compatible common parent. The caller implements activation scaling, static batch normalisation and local loss masking.

## Exposure

With repeated half-width clients the first two channels are repeatedly selected. The remaining channels require a larger participant. A static map does not imply that every coordinate receives equal training.

## Evaluation guidance

Use HeteroFL.aggregate for uniform reconstruction. Record any server knowledge of client labels. For the comparison with FedRolex, fix the parent, widths, eligible labels and client schedule.

## Implementation and sources

- [Server code](https://github.com/AimDj16/FedAggHub/blob/bd74d93ebc5a87cc50b96611139145f3aff421bb/src/fedagghub/heterofl.py) · [API and configuration](https://github.com/AimDj16/FedAggHub/blob/bd74d93ebc5a87cc50b96611139145f3aff421bb/docs/heterofl.md)
- [Diao et al. (2021) · HeteroFL, Section 3.1](https://openreview.net/pdf?id=TNkPBBYFkXg)
- [Authors’ convolutional path · cc40f3e](https://github.com/diaoenmao/HeteroFL-Computation-and-Communication-Efficient-Federated-Learning-for-Heterogeneous-Clients/blob/cc40f3e46b0fab5364d62a1bb623d3764daf179d/src/fed.py) · [Comparison harness](https://github.com/AimDj16/FedAggHub/blob/bd74d93ebc5a87cc50b96611139145f3aff421bb/validation/compare_heterofl.py)

[Next: FedRolex](fedrolex.md)
