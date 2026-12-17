# FA-09A and FA-09B | DC-FL S4 without a master model

This adaptive-only variant implements the [MHFL-Security AG6 decision](https://github.com/AimDj16/MHFL-Security/blob/054e63f0490881796c74dc1180bf872d25247b81/docs/methodology/AG6-S4.md). The historical [S4 schedule](https://github.com/AimDj16/EAD-DC-FL/blob/3056a37b71f5535a79ca0dcf1ae13bbdacb373a3/scripts/run_kd_schedule_control.py#L593-L674) also supported a supervised warm-start. Here rounds start at 1 and only current source aggregates can teach. No master weights, master constructor, warm-start, detector or external defence are used.

## FA-09A | API and decisions

Install with `python -m pip install ".[numpy,torch]"`. The core policy depends only on Python and FedAggHub. TorchS4 requires both extras for the tensor operations and NumPy PCG64 shuffling. The caller supplies trusted modules with matching semantics, verified sample counts and an explicit source order. Use the following with existing RoundPlan, ModelState mapping and Contribution objects.

```python
from fedagghub.dcfl import Metric, S4, verify_report
from fedagghub.backends.dcfl_torch import TorchS4

order = ("small", "medium", "deep")  # source IDs in frozen rank order
classes = {key: tuple(class_names) for key in order}
backend = TorchS4(kd_inputs, validation_inputs, validation_labels, device="cpu")
uploads = tuple(contributions)
for metric in (Metric.ACCURACY, Metric.MACRO_F1):
    method = S4(backend, order=order, class_orders=classes, seed=42, metric=metric)
    result, report = method.run(plan, models, uploads)
    totals = {k: sum(u.sample_count for u in uploads
                     if u.assignment.source.model_id == k) for k in order}
    verify_report(report, order=order, samples=totals, metric=metric)
    print(report.metric, report.teacher, [(r.source, r.action) for r in report.decisions])
```

This example compares a single round on identical inputs. For a longitudinal comparison start from the same initial states and advance each arm independently. Carry result.models forward by source ID and use their new versions in the next plan. Rebuild local contributions from that arm's delivered models. Use S4.run to return the core result and report together. It calls core.run_round and clears pending evidence on failure. Use one strategy instance per concurrent call.

- Provide disjoint, preprocessed FP32 KD and validation feature tensors [N, ...] in canonical order, and int64 validation class indices [N]. Only input features enter KD. Population identity, source permissions, the 90/5/5 split, consistent class semantics and independent evaluation remain the caller's responsibility. No development or test data are required.
- ClusterFedAvg groups by source ID, even for identical architectures. The Torch backend sorts uploads by client ID, accumulates parameters in float64 with sample weights and casts to FP32. Inactive groups retain their previous model and version. One active group needs no KD. The core rejects an entirely empty round.
- Evaluate the eligible aggregates in inference mode. Choose the highest exact score with ties resolved by the first declared source. Freeze that teacher and skip self-distillation. Each other active group starts from an independent copy of its own current aggregate.
- Accuracy (default) is total correct divided by validation size. The supplementary macro-F1 uses the unweighted mean of 2TP/(true support + predicted support) across the full declared class order. A zero denominator contributes zero. Pool confusion counts across all batches before scoring. Both use exact rational comparisons, including ties. No class is silently dropped.
- Use the same metric for candidate acceptance as for teacher selection. Equality accepts. A lower score restores the current pre-KD aggregate, including persistent buffers. The comparison measures the combined change in both decisions. It does not isolate either mechanism or implement the label-free AG6-V0 control.
- For example, with eight class-0 and two class-1 observations, predicting only class 0 scores 80% accuracy and 44.44% macro-F1. A model with confusion rows [5,3] and [0,2] scores 70% and 67.03% respectively. The preferred teacher changes.
- Three full epochs per student, batches of 256 including the tail, T = 3, mean T² KL(teacher || student), fresh Keras-style Adam with learning rate 0.001, betas 0.9 and 0.999, epsilon 1e-7 on the uncorrected root second moment. No clipping or scheduler. Shuffling uses PCG64(seed + 1000 × round + zero-based source rank). Torch training seeds use the same integer with caller RNG restoration. Use deterministic backend settings separately for hardware replay.
- The default rejects buffers. Explicit buffers="source" keeps persistent source buffers during aggregation, allows student updates during KD and restores them on rejection. Nonpersistent buffers are unsupported. This option does not establish the CNN normalisation policy for a study. Use trusted FP32 classifiers without hidden mutable state. Supply raw logits and disable autocast.
- Store dataclasses.asdict(report) with the caller's split hashes, configuration, per-client roster and sample counts, checkpoint, device and server timing. Report fields include confusion matrices, teacher ties, candidate and delivered state digests, actions, seeds, steps, order digests and epoch losses. Hashes cover state_dict tensor bytes, names, dtypes and shapes on the executing platform. verify_report checks internal decisions against declared order and counts. It cannot authenticate the upstream observations or prove reported predictions without replay.

## FA-09B | Qualification

From a checkout installed with both extras run

```sh
python -I -m unittest discover -s tests -p test_dcfl.py -v
python -I -m unittest discover -s tests -v
python -I validation/check_method_examples.py
```

The CUDA smoke test runs automatically with an available CUDA device. The tests exercise metric disagreement, acceptance equality, restoration, tie order, inactive sources, invalid records, input protection, teacher immutability, rollback after a late failure, mixed widths, sample weighting, replay, round-boundary restoration and a NumPy numerical oracle.

The optional reference comparison executes a trusted [historical helper](https://github.com/AimDj16/EAD-DC-FL/blob/3056a37b71f5535a79ca0dcf1ae13bbdacb373a3/src/ead_dc_fl/models_and_kd.py). Use a separate CPU environment with TensorFlow and the installed wheel. TensorFlow is not a package requirement.

```sh
python -I validation/check_dcfl_parity.py ../EAD-DC-FL/src/ead_dc_fl/models_and_kd.py
```

Predefined absolute tolerances are 1e-6 for logits, 2e-6 for loss, gradients and the first Adam step, and 1e-5 for epoch losses and final parameters. Relative tolerance is zero. In a Python 3.12 CPU run with Torch 2.11.0, TensorFlow 2.20.0 and Keras 3.16.0, 259 synthetic observations gave six updates. Maximum absolute differences were 4.77e-7 for logits, zero for initial loss, 4.47e-8 for the kernel gradient, 1.49e-8 for the first kernel update and 5.96e-8 for final weights. This qualifies one linear fixture. CUDA, dataset-level behaviour, CNN buffer decisions and full training trajectories require separate qualification.
