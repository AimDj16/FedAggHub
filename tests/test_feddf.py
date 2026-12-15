import copy
from dataclasses import replace
import unittest

try:
    import torch
except ModuleNotFoundError:
    torch = None

from fedagghub.core import (
    ArchitectureRelation, Assignment, Contribution, ModelSpec, ModelState, RoundPlan, run_round,
)
from fedagghub.feddf import Distillation, FedDF


class ConfigurationTests(unittest.TestCase):
    def test_invalid_config(self):
        for setting in [{"temperature": 0}, {"temperature": float("inf")},
                        {"learning_rate": -1}, {"cosine": 1}, {"initialisation": "invalid"}]:
            with self.assertRaises(ValueError):
                Distillation(**setting)

    def test_class_alignment(self):
        for order in [("b", "a"), ("a", "a"), ("a",), "ab"]:
            with self.assertRaises(ValueError):
                FedDF(None, [1], class_orders={"x": ("a", "b"), "y": order})

    def test_empty_data(self):
        with self.assertRaises(ValueError):
            FedDF(None, [], class_orders={"x": ("a", "b")})


@unittest.skipIf(torch is None, "requires torch extra")
class FedDFTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        old = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.addClassCleanup(torch.set_num_threads, old)

    def setUp(self):
        from fedagghub.backends.torch import TorchBackend
        self.backend = TorchBackend()
        self.orders = {"a": ("yes", "no"), "b": ("yes", "no")}
        self.models = {}
        for key, model in [
            ("a", torch.nn.Linear(2, 2)),
            ("b", torch.nn.Sequential(torch.nn.Linear(2, 3), torch.nn.ReLU(),
                                      torch.nn.Linear(3, 2))),
        ]:
            spec = ModelSpec(key, key, 3, tuple(self.backend.describe(model)))
            self.models[key] = ModelState(spec, model)
        clients = tuple(Assignment(str(i), self.models[k].spec) for i, k in enumerate("aab"))
        self.plan = RoundPlan("p", 2, ArchitectureRelation.ARBITRARY, clients)
        self.uploads = []
        for a, n, value in zip(clients, (1, 3, 100), (0., 4., -1.)):
            module = copy.deepcopy(self.models[a.source.model_id].state)
            with torch.no_grad():
                for param in module.parameters():
                    param.zero_()
                (module if a.source.model_id == "a" else module[-1]).bias[0] = value
            self.uploads.append(Contribution("p", 2, a, n, module))
        self.x = torch.ones(4, 2)

    def execute(self, uploads=None, batches=None, **kw):
        strategy = FedDF(self.backend, [self.x] if batches is None else batches,
                         class_orders=self.orders, config=Distillation(**kw))
        return run_round(self.plan, self.models, self.uploads if uploads is None else uploads,
                         backend=self.backend, strategy=strategy)

    def test_initial_weighting(self):
        for mode, value in [("paper", 3.), ("official", 2.)]:
            module = self.backend.initialise(copy.deepcopy(self.models["a"].state),
                                             self.uploads[:2], Distillation(mode))
            self.assertEqual(module.bias.tolist(), [value, 0.])

    def test_logit_target_across_all_clients(self):
        target = self.backend.mean_logits([u.state for u in self.uploads], self.x, 2)
        torch.testing.assert_close(target, torch.tensor([[1., 0.]]).expand(4, 2))
        self.assertFalse(target.requires_grad)

    def test_cross_architecture_transfer(self):
        out = self.execute(batches=[self.x]*12, learning_rate=.02)
        target = torch.tensor([[1., 0.]]).softmax(1)
        for model, start in zip(out.models, (3., -1.)):
            scores = model.state(self.x)[:1]
            before = torch.tensor([[start, 0.]]).log_softmax(1)
            kl = torch.nn.functional.kl_div
            self.assertLess(kl(scores.log_softmax(1), target, reduction="batchmean").item(),
                            kl(before, target, reduction="batchmean").item())
            self.assertEqual(model.spec.version, 4)
            self.assertFalse(model.state.training)
            self.assertTrue(all(p.grad is None for p in model.state.parameters()))

    def test_inactive_model_and_isolation(self):
        original = copy.deepcopy(self.models)
        teachers = copy.deepcopy(self.uploads)
        out = self.execute(self.uploads[:2], cosine=False)
        self.assertEqual(out.inactive_model_ids, ("b",))
        self.assertEqual(out.models[1].spec.version, 3)
        torch.testing.assert_close(out.models[1].state.state_dict(), original["b"].state.state_dict())
        for k in self.models:
            torch.testing.assert_close(self.models[k].state.state_dict(), original[k].state.state_dict())
        for u, v in zip(self.uploads, teachers):
            torch.testing.assert_close(u.state.state_dict(), v.state.state_dict())
            self.assertTrue(u.state.training)
            self.assertTrue(all(p.requires_grad for p in u.state.parameters()))

    def test_wrong_class_count(self):
        self.orders = {k: ("a", "b", "c") for k in self.orders}
        with self.assertRaises(ValueError):
            self.execute()

    def test_invalid_batches(self):
        for x in [torch.empty(0, 2), self.x * float("nan"), (self.x, 1)]:
            with self.assertRaises(ValueError):
                self.execute(batches=[x])

    def test_nonfinite_upload(self):
        with torch.no_grad():
            self.uploads[0].state.bias.fill_(float("inf"))
        with self.assertRaises(ValueError):
            self.execute()

    def test_different_module_same_schema(self):
        self.uploads[-1].state[1] = torch.nn.Tanh()
        with self.assertRaises(ValueError):
            self.execute()

    def test_stale_round(self):
        with self.assertRaises(ValueError):
            self.execute([replace(self.uploads[0], round_id=1)])

    def test_batch_norm_buffers(self):
        source = torch.nn.Sequential(torch.nn.BatchNorm1d(2), torch.nn.Linear(2, 2))
        uploads = []
        for u, count in zip(self.uploads[:2], (2, 7)):
            module = copy.deepcopy(source)
            module[0].running_mean.fill_(count)
            module[0].num_batches_tracked.fill_(count)
            uploads.append(replace(u, state=module))
        student = self.backend.initialise(source, uploads, Distillation())
        self.assertEqual(student[0].num_batches_tracked.item(), 7)
        torch.testing.assert_close(student[0].running_mean, torch.full((2,), 7.))
