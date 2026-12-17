"""FA-09A policy and FA-09B round qualification on synthetic data."""
from dataclasses import replace
from fractions import Fraction
import unittest

from fedagghub.dcfl import Metric, S4, score, verify_report
from fedagghub.core import (ArchitectureRelation, Assignment, Contribution, ModelSpec,
                            ModelState, RoundPlan)
try:
    import torch
    import numpy as np
    from torch import nn
    from fedagghub.backends.dcfl_torch import TorchS4, kd_loss, adam_step
except ModuleNotFoundError as exc:
    if exc.name not in ("numpy", "torch"):
        raise
    torch = None


class Metrics(unittest.TestCase):
    def test_choice(self):
        majority = ((8, 0), (2, 0))
        balanced = ((5, 3), (0, 2))
        self.assertEqual(score(majority), Fraction(4, 5))
        self.assertEqual(score(majority, "macro_f1"), Fraction(4, 9))
        self.assertGreater(score(majority), score(balanced))
        self.assertLess(score(majority, Metric.MACRO_F1), score(balanced, "macro_f1"))

    def test_absent_and_invalid(self):
        self.assertEqual(score(((1, 0), (0, 0)), "macro_f1"), Fraction(1, 2))
        for matrix in [(), ((0, 0), (0, 0)), ((1, 0), (-1, 2)), ((1,), (2,)),
                       ((1, 0), (0, float("nan")))]:
            with self.assertRaises(ValueError):
                score(matrix)
        with self.assertRaises(ValueError):
            score(((1, 0), (1, 2)), "micro")

    def test_configuration(self):
        for orders in [{"a": "ab"}, {"a": ["a","b"], "b": ["b","a"]}]:
            with self.assertRaises(ValueError):
                S4(None, order=list(orders), class_orders=orders, seed=0)


@unittest.skipIf(torch is None, "install numpy and torch")
class Rounds(unittest.TestCase):
    order = ("A", "B", "C")

    def setUp(self):
        self.x = torch.eye(10)
        self.y = torch.tensor([0]*8 + [1]*2)
        self.backend = TorchS4(self.x.repeat(26, 1), self.x, self.y)
        self.orders = dict.fromkeys(self.order, ("zero", "one"))

    def model(self, name):
        m = nn.Linear(10, 2, bias=False)
        with torch.no_grad():
            m.weight.zero_()
            m.weight[0].fill_(1.)
            if name == "B":
                m.weight[1, 5:] = 2.
            if name == "C":
                m.weight[1].fill_(2.)
        return m

    def inputs(self, factory=None):
        models, roster, uploads = {}, [], []
        for i, k in enumerate(self.order):
            model = (factory or self.model)(k)
            spec = ModelSpec(k, "shared" if not factory else k, 0, self.backend.describe(model))
            models[k] = ModelState(spec, self.backend.clone(model))
            for j in range(2):
                a = Assignment(k+str(j), spec)
                roster.append(a)
                uploads.append(Contribution("p", 1, a, 1+2*j, self.backend.clone(model)))
        plan = RoundPlan("p", 1, ArchitectureRelation.ARBITRARY, roster)
        return plan, models, uploads

    def strategy(self, metric="accuracy"):
        return S4(self.backend, order=self.order, class_orders=self.orders, seed=42, metric=metric)

    def test_real_kd_both_metrics_and_replay(self):
        plan, models, uploads = self.inputs()
        before = [self.backend.digest(u.state) for u in uploads]
        for metric, winner in [("accuracy", "A"), ("macro_f1", "B")]:
            method = self.strategy(metric)
            state = torch.get_rng_state()
            result, report = method.run(plan, models, uploads)
            self.assertTrue(torch.equal(state, torch.get_rng_state()))
            self.assertEqual(report.teacher, winner)
            self.assertEqual(report, method.run(plan, models, uploads[::-1])[1])
            for d, model in zip(report.decisions, result.models):
                self.assertEqual(d.steps, 0 if d.source == winner else 6)
                self.assertEqual(self.backend.digest(model.state), d.delivered_hash)
                if d.source == winner:
                    self.assertEqual(d.action, "teacher")
        self.assertEqual(before, [self.backend.digest(u.state) for u in uploads])

    def test_metric_changes_gate(self):
        plan, models, uploads = self.inputs()
        for u in uploads[:2]:
            with torch.no_grad():
                u.state.weight[1, 8:] = 2.
        def candidate(student, teacher, classes, seed):
            student.load_state_dict(self.model("A").state_dict())
            return seed, 6, (0.,)*3, "fixture"
        self.backend.train_candidate = candidate
        for metric, action in [("accuracy", "accept"), ("macro_f1", "restore")]:
            _, report = self.strategy(metric).run(plan, models, uploads)
            self.assertEqual(report.teacher, "A")
            self.assertEqual(report.decisions[1].action, action)

    def test_restore_aggregate_not_previous_and_equality(self):
        plan, models, uploads = self.inputs()
        models["B"].state.load_state_dict(self.model("C").state_dict())
        def candidate(student, teacher, classes, seed):
            student.load_state_dict(self.model("C").state_dict())
            return seed, 6, (0.,)*3, "fixture"
        self.backend.train_candidate = candidate
        for metric in Metric:
            # Force the same winner by giving A a perfect score.
            for u in uploads[:2]:
                with torch.no_grad():
                    u.state.weight[1, 8:] = 2.
            result, report = self.strategy(metric).run(plan, models, uploads)
            self.assertEqual([d.action for d in report.decisions], ["teacher","restore","accept"])
            self.assertTrue(torch.equal(result.models[1].state.weight, uploads[2].state.weight))

    def test_weighted_and_inactive(self):
        plan, models, uploads = self.inputs()
        with torch.no_grad():
            uploads[1].state.weight.fill_(5.)
        result, report = self.strategy().run(plan, models, uploads[:2])
        self.assertEqual(result.inactive_model_ids, ("B", "C"))
        self.assertEqual(result.models[0].state.weight[0,0].item(), 4.)
        self.assertEqual(report.decisions[1].action, "inactive")
        self.assertEqual(result.models[1].spec.version, 0)
        with self.assertRaises(ValueError):
            self.strategy().run(plan, models, [])

    def test_ties_and_verifier(self):
        plan, models, uploads = self.inputs()
        for u in uploads[2:4]:
            u.state.load_state_dict(self.model("A").state_dict())
        _, r = self.strategy().run(plan, models, uploads)
        self.assertEqual(r.ties, ("A","B"))
        a,b,c = r.decisions
        for invalid in [replace(r, teacher=k) for k in ("B","C","master",None)] + [
                replace(r, decisions=(a,b,replace(c, delivered_hash="bad"))),
                replace(r, decisions=(a,b,replace(c, candidate=((-1,9),(0,2))))),
                replace(r, decisions=(replace(a, samples=0),b,c))]:
            with self.assertRaises(ValueError):
                verify_report(invalid, order=self.order, samples=dict.fromkeys(self.order,4))

    def test_atomic_failure(self):
        for tamper in [False, True]:
            args = self.inputs()
            plan, models, uploads = args
            before = [self.backend.digest(m.state) for m in models.values()]
            def broken(student, teacher, classes, seed):
                if tamper:
                    with torch.no_grad():
                        teacher.weight.zero_()
                elif seed == 1044:
                    raise RuntimeError("late failure")
                return seed, 6, (0.,)*3, "fixture"
            self.backend.train_candidate = broken
            method = self.strategy()
            with self.assertRaises(RuntimeError):
                method.run(*args)
            self.assertIsNone(method.report)
            self.assertEqual(before, [self.backend.digest(m.state) for m in models.values()])

    def test_data_validation(self):
        for x in [self.x[:0], self.x * float("nan"), self.x.double()]:
            with self.assertRaises(ValueError):
                TorchS4(x, self.x, self.y)
        self.backend.labels[0] = 2
        with self.assertRaises(ValueError):
            self.strategy().run(*self.inputs())

    def test_mixed_widths(self):
        args = self.inputs(lambda k: nn.Sequential(nn.Linear(10, ord(k)-60),
                                                  nn.ReLU(), nn.Linear(ord(k)-60, 2)))
        self.assertEqual(len(self.strategy().run(*args)[0].models), 3)

    def test_buffer_policy(self):
        net = nn.Sequential(nn.BatchNorm1d(10), nn.Linear(10, 2))
        with self.assertRaises(ValueError):
            self.backend.describe(net)
        backend = TorchS4(self.x, self.x, self.y, buffers="source")
        upload = backend.clone(net)
        upload[0].num_batches_tracked.fill_(7)
        self.assertEqual(backend.weighted_mean(net, [(upload, 1)])[0].num_batches_tracked.item(), 0)

    def test_checkpoint_resume(self):
        import io
        for metric in Metric:
            plan, models, uploads = self.inputs()
            first, _ = self.strategy(metric).run(plan, models, uploads)
            buf = io.BytesIO()
            torch.save([m.state.state_dict() for m in first.models], buf)
            buf.seek(0)
            saved = torch.load(buf, weights_only=True)
            def next_round(states):
                roster, batch, sources = [], [], {}
                for entry, state in zip(first.models, states):
                    k = entry.spec.model_id
                    module = self.model(k)
                    module.load_state_dict(state)
                    sources[k] = ModelState(entry.spec, module)
                    roster.append(Assignment(k, entry.spec))
                    batch.append(Contribution("q", 2, roster[-1], 1, module))
                plan2 = RoundPlan("q", 2, plan.relation, roster)
                return self.strategy(metric).run(plan2, sources, batch)[1]
            self.assertEqual(next_round(saved), next_round([m.state.state_dict() for m in first.models]))

    def test_no_master_or_extra_spec(self):
        plan, models, uploads = self.inputs()
        method = S4(self.backend, order=("A","B"), class_orders={"A":self.orders["A"],
                    "B":self.orders["B"]}, seed=1)
        with self.assertRaises(ValueError):
            method.run(plan, models, uploads)

    def test_cuda_if_available(self):
        if not torch.cuda.is_available():
            self.skipTest("requires CUDA")
        self.backend = TorchS4(self.x, self.x, self.y, device="cuda")
        for metric, winner in [("accuracy","A"),("macro_f1","B")]:
            result, report = self.strategy(metric).run(*self.inputs())
            self.assertEqual(report.teacher, winner)
            self.assertTrue(all(m.state.weight.is_cuda for m in result.models))

    def test_numpy_oracle(self):
        t = torch.tensor([[2., -1.], [-1., 2.]])
        s = nn.Parameter(torch.tensor([[.2, .1], [.1, .7]]))
        def soft(x):
            y = np.exp(x.astype(np.float64)/3)
            return y / y.sum(1, keepdims=True)
        a,b = soft(t.numpy()), soft(s.detach().numpy())
        loss = kd_loss(t,s)
        self.assertAlmostEqual(loss.item(), 9*(a*np.log(a/b)).sum()/2, places=5)
        loss.backward()
        grad = 3*(b-a)/2
        np.testing.assert_allclose(s.grad.numpy(), grad, atol=2e-7)
        expected = s.detach().numpy() - .001 * grad / (abs(grad)+1e-7/np.sqrt(.001))
        adam_step([s], [(torch.zeros_like(s),torch.zeros_like(s))], 1)
        np.testing.assert_allclose(s.detach().numpy(), expected, atol=1e-7)


if __name__ == "__main__":
    unittest.main()
