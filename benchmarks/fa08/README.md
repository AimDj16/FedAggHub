# FA-08A · CIFAR-10 integration pilot

All six aggregators completed ten benign rounds for each of three seeds using
FedAggHub 0.1.0.dev7 at e585c7a6ff74eb3a631886f6340b2b7a11e98718.
The pilot checks that real local training, aggregation and evaluation work
together. Paper reproduction and a comparative benchmark remain open.

## Replay

Use the [CIFAR-10 binary archive](https://www.cs.toronto.edu/~kriz/cifar.html)
and verify the publisher's checksum for a full download. From the repository root
in an activated environment with Python 3.12, run

```bash
python -m pip install numpy==2.3.5 torch==2.15.0 .
python -I benchmarks/fa08/pilot.py /path/to/cifar-10-binary.tar.gz > replay.csv
diff -u benchmarks/fa08/results.csv replay.csv
```

The recorded runs used Linux, Python 3.12.16, NumPy 2.3.5 and PyTorch
2.15.0+cpu, one thread. Two runs produced byte-identical CSV output
(SHA-256 2304bd73233155de18df8b36d372a065d7fee93044af41a55b7701bc1cec8221).
Other platforms may differ numerically. Both downloads were partial streams
from the official binary archive. Only the first 1,000 records of
data_batch_1.bin were read. The script checks their decoded SHA-256 and
rejects duplicate images. The full archive checksum remains unverified.
The official test set was untouched.

## Protocol

Each seed (42, 137, 211) controls initialisation and a common permutation
of the 1,000 records. Six clients receive 100 records each, 200 are reserved
for FedDF without labels and 200 are held out for development. The partitions
are disjoint within each seed. All seeds reuse the same pool.
Images are scaled to [-1, 1] and average pooled to 8 × 8 RGB. All clients
participate for one local epoch per round with fixed batch order, SGD at
0.1, batches of 25 and cross-entropy loss.

The parent is a 192 → 32 → 10 MLP with ReLU. FedAvg uses full width.
For the other methods the first three clients use 16 units and the last
three use 32. HeteroFL uses fixed prefixes and FedRolex uses paper mode.
Ten rounds cover only part of the 32-position rotation. NeFL adds a residual
block with a trainable step to the large model. ClusterFedAvg and FedDF
start from identical small and large prototypes. FedDF uses paper
initialisation and four server batches of 50 per round at temperature 1
with cosine scheduling and initial learning rate 0.001.

## Development results

Means across seeds at round 10. The [per-round CSV](results.csv) includes
initialisation at round 0. Macro-F1 averages ten classes with zero for
undefined class scores.

| Method | Evaluated model | Accuracy | Macro-F1 |
| --- | --- | ---: | ---: |
| FedAvg | Parent | 23.17% | 0.1792 |
| ClusterFedAvg | Small | 19.00% | 0.1132 |
| ClusterFedAvg | Large | 21.17% | 0.1540 |
| HeteroFL | Parent | 23.50% | 0.1756 |
| FedRolex | Parent | 22.50% | 0.1636 |
| NeFL | Parent with residual block | 21.83% | 0.1696 |
| FedDF | Small | 20.83% | 0.1434 |
| FedDF | Large | 20.17% | 0.1495 |

All eight outputs improved on their mean initial macro-F1. The small sample,
different capacities, evaluation targets and FedDF reference access preclude
a performance ranking. For the workstation study, freeze the architecture
and data budgets, include complete rolling cycles, report both deployed
widths where applicable and reserve the test set until selection is complete.

## FA-08B · IoT intrusion detection

Prior work already includes model-heterogeneous baselines in IoT IDS.

| Method | Evidence from the targeted search |
| --- | --- |
| FedAvg | [IoT evaluation](https://doi.org/10.1007/s43926-025-00169-7) includes N-BaIoT and PEIoT-DS. |
| HeteroFL and FedRolex | [EDAF, Table III](https://www.researchgate.net/publication/408228628_EDAF_An_Enhanced_Dual-Alignment_Framework_for_Robust_Federated_Learning_in_Heterogeneous_IoT_Environments) reports both on IoT-23. [AGAT-FL](https://doi.org/10.7717/peerj-cs.3281) also evaluates HeteroFL on N-BaIoT and CIC-ToN-IoT. Keep CIC-ToN-IoT distinct from ToN-IoT. |
| ClusterFedAvg | An exact match requires fixed architecture groups and within-group sample weighting. Generic clustering alone is insufficient evidence. |
| NeFL and FedDF | No directly verified IoT IDS result for these specific implementations in this limited search. This leaves prior use unresolved. |

A narrower question is whether architecture-aware normalisation reduces
benign-client rejection across model sizes while preserving detection of
poisoned updates under matched client partitions. Measure rejection by
architecture, detection recall, macro-F1 and server runtime against
per-group detection and unfiltered aggregation.

Before running IDS-IoT-2024 and ToN-IoT on PC01 or PC02, verify each
DataHub manifest, checksum, label order and feature schema. Confirm that
duplicate groups do not cross client, server reference, development and
test boundaries. Fit preprocessing on training data only. Freeze client
assignments, class distributions, reference data access and seeds across
methods. Run benign controls first. No IDS data or results are included here.
