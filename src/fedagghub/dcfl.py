"""Master-free adaptive DC-FL. Only the backend needs tensor dependencies."""
from dataclasses import dataclass
from enum import StrEnum
from fractions import Fraction

from .averaging import ClusterFedAvg
from .core import run_round


class Metric(StrEnum):
    ACCURACY = "accuracy"
    MACRO_F1 = "macro_f1"


def score(matrix, metric=Metric.ACCURACY):
    """Exact score from a true-row, predicted-column confusion matrix."""
    metric = Metric(metric)
    n = len(matrix)
    if n < 2 or any(len(row) != n or any(type(x) is not int or x < 0 for x in row)
                    for row in matrix):
        raise ValueError("expected square nonnegative integer counts")
    totals = tuple(map(sum, matrix))
    if not sum(totals):
        raise ValueError("empty validation")
    if metric == Metric.ACCURACY:
        return Fraction(sum(row[i] for i, row in enumerate(matrix)), sum(totals))
    return sum(Fraction(2 * row[i], totals[i] + sum(col) or 1)
               for i, (row, col) in enumerate(zip(matrix, zip(*matrix)))) / n


@dataclass(frozen=True)
class Decision:
    source: str
    samples: int
    before: tuple
    candidate: tuple
    action: str
    pre_hash: str
    candidate_hash: str
    delivered_hash: str
    seed: int | None
    steps: int
    loss: tuple
    order_hash: str


@dataclass(frozen=True)
class Report:
    plan_id: str
    round_id: int
    metric: str
    seed: int
    classes: tuple
    kd_size: int
    teacher: str
    ties: tuple
    decisions: tuple[Decision, ...]


def verify_report(report, *, order, samples, metric=Metric.ACCURACY):
    """Recompute policy decisions against externally supplied ranks and counts."""
    from math import isfinite

    rows = report.decisions
    if (tuple(r.source for r in rows) != tuple(order) or len(set(order)) != len(rows)
            or set(order) != set(samples) or report.metric != Metric(metric).value
            or report.round_id < 1 or report.kd_size < 1):
        raise ValueError("incorrect round metadata")
    active = [r for r in rows if r.samples]
    if not active:
        raise ValueError("no eligible source")
    support = tuple(map(sum, active[0].before))
    if len(support) != len(report.classes):
        raise ValueError("class count mismatch")
    values = {r.source: score(r.before, metric) for r in active}
    best = max(values.values())
    ties = tuple(k for k, v in values.items() if v == best)
    if report.ties != ties or report.teacher != ties[0]:
        raise ValueError("wrong teacher or tie set")
    for rank, r in enumerate(rows):
        if type(r.samples) is not int or r.samples < 0 or r.samples != samples[r.source]:
            raise ValueError("incorrect sample count")
        if (tuple(map(sum, r.before)) != (support if r.samples else ())):
            raise ValueError("inconsistent validation support")
        action = "teacher" if r.samples else "inactive"
        if r.samples and r.source != report.teacher:
            if (tuple(map(sum, r.candidate)) != support or not r.candidate_hash
                    or r.seed != report.seed + 1000 * report.round_id + rank
                    or r.steps != 3 * ((report.kd_size + 255) // 256)
                    or len(r.loss) != 3 or not all(map(isfinite, r.loss)) or not r.order_hash):
                raise ValueError("invalid KD evidence")
            action = "accept" if score(r.candidate, metric) >= values[r.source] else "restore"
        elif (r.candidate or r.candidate_hash or r.steps or r.loss or r.order_hash
              or r.seed is not None):
            raise ValueError("unexpected distillation")
        expected = r.candidate_hash if action == "accept" else r.pre_hash
        if not expected or r.action != action or r.delivered_hash != expected:
            raise ValueError("incorrect committed decision")


class S4:
    """Construct per round. Use run() to obtain a validated result and report."""
    def __init__(self, backend, *, order, class_orders, seed, metric=Metric.ACCURACY):
        if (not isinstance(order, (list, tuple)) or not order or len(set(order)) != len(order)
                or set(order) != set(class_orders) or type(seed) is not int or seed < 0):
            raise ValueError("provide explicit ordered sources, class orders and seed")
        for names in class_orders.values():
            if (not isinstance(names, (list, tuple)) or len(names) < 2
                    or any(not isinstance(x, str) or not x.strip() for x in names)
                    or len(set(names)) != len(names)):
                raise ValueError("invalid class order")
        if len({tuple(c) for c in class_orders.values()}) != 1:
            raise ValueError("incompatible class orders")
        self.classes = tuple(class_orders[order[0]])
        self.order = tuple(order)
        self.backend = backend
        self.seed = seed
        self.metric = Metric(metric)
        self.report = None

    def run(self, plan, models, contributions):
        self.report = None
        try:
            result = run_round(plan, models, contributions, backend=self.backend, strategy=self)
        except Exception:
            self.report = None
            raise
        return result, self.report

    def aggregate(self, plan, models, contributions):
        self.report = None
        if plan.round_id < 1 or set(models) != set(self.order):
            raise ValueError("expected a positive round and exactly the declared sources")
        backend = self.backend
        samples = dict.fromkeys(self.order, 0)
        for c in contributions:
            samples[c.assignment.source.model_id] += c.sample_count
        uploads = sorted(contributions, key=lambda c: c.assignment.client_id)
        pre = ClusterFedAvg(backend).aggregate(plan, models, uploads)
        classes = len(self.classes)
        before = {k: backend.confusion(pre[k], classes) for k in self.order if samples[k]}
        scores = {k: score(v, self.metric) for k, v in before.items()}
        best = max(scores.values())
        ties = tuple(k for k, v in scores.items() if v == best)
        teacher = ties[0]
        hashes = {k: backend.digest(v) for k, v in pre.items()}
        frozen = backend.clone(pre[teacher])
        outputs = dict(pre)
        rows = []
        for j, k in enumerate(self.order):
            candidate, candidate_hash, trace = (), "", (None, 0, (), "")
            action = "teacher" if samples[k] else "inactive"
            if samples[k] and k != teacher:
                seed = self.seed + 1000 * plan.round_id + j
                model = backend.clone(pre[k])
                trace = backend.train_candidate(model, frozen, classes, seed)
                if backend.digest(frozen) != hashes[teacher]:
                    raise RuntimeError("teacher changed")
                candidate = backend.confusion(model, classes)
                candidate_hash = backend.digest(model)
                if score(candidate, self.metric) >= scores[k]:
                    outputs[k], action = model, "accept"
                else:
                    action = "restore"
            rows.append(Decision(k, samples[k], before.get(k, ()), candidate, action,
                                 hashes[k], candidate_hash, backend.digest(outputs[k]), *trace))
        report = Report(plan.plan_id, plan.round_id, self.metric.value, self.seed,
                        self.classes, backend.kd_size, teacher, ties, tuple(rows))
        verify_report(report, order=self.order, samples=samples, metric=self.metric)
        self.report = report
        return outputs
