[All methods](README.md) · [Validation and replay](validation.md) · [Executable checks](../../validation/check_paper_equations.py)

# Which published aggregation rules does FedAggHub implement?

The evidence concerns server-side operations on synthetic uploads at
[commit e585c7a](https://github.com/AimDj16/FedAggHub/tree/e585c7a6ff74eb3a631886f6340b2b7a11e98718).
The equation checks below calculate expected values separately from the
implementation. Comparisons against authors’ software answer a different
question, since software can deviate from the equations.

With both optional backends installed, run from the repository root.

```sh
python -I validation/check_paper_equations.py
python -I -m unittest discover -s tests -v
```

## FedAvg

[McMahan et al., Algorithm 1](https://proceedings.mlr.press/v54/mcmahan17a/mcmahan17a.pdf#page=5)
uses sample proportions for the server update. For participating clients S,
FedAggHub computes the following for each trainable coordinate.

$$w' = \frac{\sum_{i\in S} n_i w_i}{\sum_{i\in S} n_i}$$

[Strategy](../../src/fedagghub/averaging.py#L30) · [Arithmetic](../../src/fedagghub/backends/numpy.py#L27) · [Check](../../validation/check_paper_equations.py#L35)

The 32 four-client fixtures passed against independently summed weighted
numerators divided by total counts. With values 2 and 10 and counts 1 and 3,
the mean is 8. The printed algorithm sums over K clients while describing
sampling. Our denominator uses received contributions. This is explicit for
partial participation. Local SGD and selection remain the caller’s responsibility.

## Cluster-wise FedAvg

[Grouping](../../src/fedagghub/averaging.py#L21) · [Check](../../validation/check_paper_equations.py#L35) · [Isolation tests](../../tests/test_averaging.py#L53)

Apply the preceding formula separately for each source ID by restricting S
to that source. Both output means matched in 32 fixtures with two clients
per source. The isolation test also checks that an unrepresented group
retains its state. This is a FedAggHub baseline with caller-supplied groups.
It does not reproduce a clustering algorithm or learn cluster assignments.

## HeteroFL

[Diao et al., Section 3.1, equations 1–3](https://openreview.net/pdf?id=TNkPBBYFkXg#page=3)
partition nested prefixes. For coordinate q, let C(q) contain the participating
clients whose submodels include that coordinate. On covered coordinates,

$$w'_q = \frac{1}{|C(q)|}\sum_{i\in C(q)}w_{i,q}.$$

[Extraction](../../src/fedagghub/heterofl.py#L43) · [Reconstruction](../../src/fedagghub/backends/numpy.py#L67) · [Check](../../validation/check_paper_equations.py#L54)

All 20 fixtures passed. Widths 2, 3 and 4 were drawn from a width-four parent.
The largest client alternated between present and absent. Each test checked
the extracted interior matrix and its reconstructed coordinates. A second
[unequal-count test](../../tests/test_heterofl.py#L38) distinguishes uniform
averaging from sample weighting. This covers static prefixes and aggregate
arithmetic. Local scaling, static BN and masked training are external.

## FedRolex

[Alam et al., equation 4 and selective averaging](https://proceedings.neurips.cc/paper_files/paper/2022/file/bf5311df07f3efce97471921e6d2f159-Paper-Conference.pdf#page=5)
select consecutive wrapped indices from round j in a layer of width K.

$$I_j = \{(j+a)\bmod K : 0\leq a < \lfloor rK\rfloor\}$$

[Window implementation](../../src/fedagghub/fedrolex.py#L50) · [Check](../../validation/check_paper_equations.py#L54) · [Order test](../../tests/test_fedrolex.py#L82)

Use **convention="paper", step=1**. All 20 width-five fixtures passed for
extraction and the uniform mean over contributing clients. At round 1 and
rate 0.5 the paper selects [1, 2]. The default official path selects [4, 0, 1]
and can weight classifier and vector entries by order. Its 120 reference
rounds validate that code path separately. Report the convention used.

## NeFL and NeFedAvg

[Kang et al., Algorithm 2](https://arxiv.org/pdf/2308.07761#page=6)
uses a client mean for each eligible shared coordinate and a within-type
mean for inconsistent floating parameters.

[Type and block rules](../../src/fedagghub/nefl.py#L124) · [Numerical backend](../../src/fedagghub/backends/numpy.py#L121) · [Check](../../validation/check_paper_equations.py#L90)

Following the paper’s block membership example, types 1, 3 and 5
supply two, three and two uploads to the block. Two more clients belong to
types 2 and 4 and do not own this block. The shared inner mean is
(1 + 2 + 4 + 5 + 6 + 8 + 9) / 7 = 5. The outermost mean is (8 + 9) / 2 = 8.5.
All 25 coordinates and five type-specific step means matched.
[BN and uncovered-state tests](../../tests/test_nefl.py#L65) cover additional policies.

Use the default preservation policy for untrained coordinates unless
replaying the pinned source. With official_zeroing=True the reference harness
passed 36 cases. In 12 of those constructed cases, preservation gave a different
result. Batch counters are accumulated separately. This does not test
learning the residual steps.

## FedDF

[Lin et al., Appendix B, Algorithm 3, lines 11–14](https://proceedings.neurips.cc/paper/2020/file/18df51b97ccd68128e994804f3eccc87-Supplemental.pdf#page=15)
initialises each student by sample counts within its prototype, then distils
all uploaded teachers. At temperature one the target is

$$p = \operatorname{softmax}\left(\frac{1}{|S|}\sum_{i\in S} z_i\right).$$

[Grouping](../../src/fedagghub/feddf.py#L66) · [Initialisation and KL update](../../src/fedagghub/backends/torch.py#L40) · [Check](../../validation/check_paper_equations.py#L119)

Use **initialisation="paper"** (default). Three teachers emit (0,0), (4,0)
and (−2,0) on zero inputs. The first two share a prototype with sample counts
1 and 3. The first student starts at (3,0) and the second at (−2,0).
The target is approximately (0.660756, 0.339244). Both student outputs after
five steps matched an independent scalar calculation using the forward KL
gradient, Adam moments and cosine schedule to absolute and relative tolerance
1e-12. This fixture isolates bias updates. The separate 30 reference cases
use uniform initialisation, which starts the first student at (2,0).

## Claim boundary

These tests support agreement on the stated server rules and fixtures.
They do not establish universal equivalence, reproduce full training protocols
or validate the papers’ reported accuracy. See [reference results](validation.md)
for tolerances, configuration differences and the additional controls needed
before comparing learning performance.
