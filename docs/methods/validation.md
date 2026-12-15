[All methods](README.md) · [Project home](../../README.md)

# Validation and replay

## Reproduce the examples

The numerical snapshot uses [FA-07, commit bd74d93](https://github.com/AimDj16/FedAggHub/tree/bd74d93ebc5a87cc50b96611139145f3aff421bb). At the 15 December 2026 audit, the default checkout was FA-00 (64fc639). The stacked pull requests had merged into their parent development branches. Confirm the installed version before interpreting results.

Run these commands from a clone containing this guide, in a fresh Python 3.12 virtual environment. The separate worktree keeps your current checkout intact. Choose an unused directory for it.

```sh
git fetch origin development/fa-07-feddf
git worktree add --detach ../FedAggHub-FA07 bd74d93ebc5a87cc50b96611139145f3aff421bb
python -m pip install "../FedAggHub-FA07[numpy,torch]"
python -I -c "import fedagghub; print(fedagghub.__version__)"
python -I -m unittest discover -s ../FedAggHub-FA07/tests -v
python -I validation/check_method_examples.py
```

Expect version `0.1.0.dev7`. The [example checks](../../validation/check_method_examples.py) use synthetic data, run on CPU and need no external dataset. Leave assertions enabled. The unit suite skips optional backends when unavailable.

## Evidence at the pinned revision

The installed wheel passed 64 tests with Python 3.12.16, NumPy 2.3.5 and PyTorch 2.15.0+cpu. The following comparisons used separate harnesses. Each linked method page provides a reference revision and replay instructions.

| Method | Scope | Observed result |
| --- | --- | --- |
| [FedAvg and grouped](fedavg.md) | Four unit tests including hand calculations | Passed. No separate external runner. |
| [HeteroFL](heterofl.md) | 24 convolutional fixtures | Exact extraction. Maximum absolute error 1.19 × 10⁻⁷. |
| [FedRolex](fedrolex.md) | Six sequences of 20 rounds | Exact indices and counters. Maximum reconstruction error 0 in official mode. |
| [NeFL](nefl.md) | 36 synthetic fixtures | Maximum absolute error 2.38 × 10⁻⁷ in reference mode. Default preservation differed in 12 designed cases. |
| [FedDF](feddf.md) | 30 cases using selected original routines | Maximum absolute error 0 for initial weights, mean logits and final student parameters in official mode. |

These results test server arithmetic. They do not establish learning utility, convergence, resource efficiency or robustness.

## Before comparing methods

| Risk | Check |
| --- | --- |
| Release mismatch | Compare the integrated tree with the pinned source. Rebuild a clean wheel and rerun the unit suite and reference comparisons. |
| Different backends | Use identical starting tensors. Time conversion, copying, aggregation and local training separately. |
| Checkpoint mismatch | Restore model versions, client order, maps, FedRolex history and NeFL type-specific state. Compare the next round with uninterrupted execution. |
| Normalisation | Specify who owns buffers and whether statistics are retained, transferred or recalibrated. Include a matched control without BN. |
| Incomplete coverage | Report contributor counts, uncovered fraction and cumulative connection coverage by layer. |
| Floating-point cancellation | Fix the reduction order and compare against a high-precision sum. The extreme cancellation probe is a stress case. |
| Variant ambiguity | Save weighting, rounding, label eligibility, uncovered-coordinate policy and all distillation settings with every run. |

## Proposed experimental controls

**Independent architectures.** Compare ClusterFedAvg and FedDF on the same uploads with matched initial weighting. Measure each prototype immediately before and after distillation. Keep reference examples separate from development and test examples.

**Shared parent.** Compare HeteroFL and FedRolex at fixed depth and integral widths. For NeFL, compare width-only with combined width and depth scaling. Changing the model family changes the baseline.

Start with one deterministic benign round. Save the dataset manifest, split, seeds, model definitions, data order, participation and optimisation budget. Report per-type accuracy, macro-F1, class recall, worst-group performance, bytes transferred, peak memory and server time. Show paired seed differences and preserve failed runs. State explicitly how pooled results are weighted.
