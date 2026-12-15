import unittest
from dataclasses import replace

try:
    import numpy as np
except ModuleNotFoundError:
    np = None

from fedagghub.core import (
    ArchitectureRelation, Assignment, Contribution, ModelSpec, ModelState, RoundPlan,
)
from fedagghub.nefl import NeFL, Shared, Submodel


@unittest.skipIf(np is None, "requires numpy extra")
class NestedTests(unittest.TestCase):
    def setUp(self):
        from fedagghub.backends.numpy import NumPyBackend
        self.counter = "bn.num_batches_tracked"
        self.backend = NumPyBackend(buffers={self.counter})
        self.layout = {"stem": Shared((0,)), "res": Shared((0, 1), "r"),
                       "head": Shared((1,)), "bias": Shared()}
        shapes = [(5, 2), (5, 5), (2, 5), (2,)]
        self.state = {k: np.full(s, -1., "f4") for k, s in zip(self.layout, shapes)}
        spec = ModelSpec("p", "net", 3, tuple(self.backend.describe(self.state)))
        self.parent = ModelState(spec, self.state)
        self.types = {"s": Submodel(.4, {"r"}), "m": Submodel(.5), "l": Submodel(1, {"r"})}
        self.local = {k: {"bn": np.ones(n, "f4"), "step": np.array([.5], "f4"),
                          self.counter: np.array(4, "i8")} for k, n in zip("sml", (2, 3, 5))}
        self.schemas = {k: tuple(self.backend.describe(v)) for k, v in self.local.items()}
        self.roles = dict(zip("abcd", "ssml"))
        clients = tuple(Assignment(k, spec) for k in self.roles)
        self.plan = RoundPlan("round", 1, ArchitectureRelation.STRUCTURALLY_RELATED, clients)
        self.server = self.make()
        self.batch = []
        for i, (a, value) in enumerate(zip(clients, (2, 4, 6, 12))):
            upload = self.server.extract(self.parent, self.local, a.client_id, backend=self.backend)
            for array in upload.values():
                array.fill(value)
            self.batch.append(Contribution("round", 1, a, 10**i, upload))

    def make(self, **kw):
        return NeFL(self.plan, self.layout, self.types, self.roles, self.schemas, **kw)

    def execute(self, batch, **kw):
        return self.make(**kw).aggregate(self.parent, self.local, batch, backend=self.backend)

    def test_width_depth_and_classifier(self):
        small, _, medium, full = [u.state for u in self.batch]
        self.assertEqual(small["res"].shape, (2, 2))
        self.assertNotIn("res", medium)
        self.assertEqual(medium["stem"].shape, (3, 2))
        self.assertEqual(medium["head"].shape, (2, 3))
        self.assertEqual(full["res"].shape, (5, 5))

    def test_coordinate_denominators(self):
        out = self.execute(self.batch)
        np.testing.assert_array_equal(out.parent.state["stem"][:, 0], [6, 6, 9, 12, 12])
        np.testing.assert_array_equal(out.parent.state["res"][0], [6, 6, 12, 12, 12])
        np.testing.assert_array_equal(out.contributor_counts["res"][0], [3, 3, 1, 1, 1])
        np.testing.assert_array_equal(out.parent.state["bias"], 6)
        self.assertEqual(out.total_samples, 1111)
        self.assertEqual(out.parent.spec.version, 4)

    def test_type_specific_state(self):
        out = self.execute(self.batch)
        self.assertEqual(out.group_counts, {"s": 2, "m": 1, "l": 1})
        for k, value in zip("sml", (3, 6, 12)):
            np.testing.assert_array_equal(out.specific[k]["step"], value)
            np.testing.assert_array_equal(out.specific[k]["bn"], value)
        self.assertEqual(out.specific["s"][self.counter].item(), 10)

    def test_missing_block_policy(self):
        only_medium = self.batch[2:3]
        safe = self.execute(only_medium)
        ref = self.execute(only_medium, official_zeroing=True)
        np.testing.assert_array_equal(safe.parent.state["res"], -1)
        np.testing.assert_array_equal(ref.parent.state["res"][:3, :3], 0)
        np.testing.assert_array_equal(ref.parent.state["res"][3:], -1)
        np.testing.assert_array_equal(ref.contributor_counts["res"], 0)
        np.testing.assert_array_equal(safe.specific["l"]["step"], .5)

    def test_partial_block_preserves_uncovered_region(self):
        out = self.execute(self.batch[:3])
        np.testing.assert_array_equal(out.parent.state["res"][0], [3, 3, -1, -1, -1])
        np.testing.assert_array_equal(out.parent.state["head"][0], [4, 4, 6, -1, -1])

    def test_isolation_and_order(self):
        left, right = self.execute(self.batch), self.execute(self.batch[::-1])
        for k in self.state:
            np.testing.assert_array_equal(left.parent.state[k], right.parent.state[k])
            np.testing.assert_array_equal(self.state[k], -1)
        left.specific["s"]["step"].fill(99)
        np.testing.assert_array_equal(self.local["s"]["step"], .5)
        np.testing.assert_array_equal(self.batch[0].state["step"], 2)

    def test_invalid_round(self):
        a, b, c, d = self.batch
        for items in [[], [a, a], [replace(c, state=d.state)], [replace(a, round_id=0)]]:
            with self.assertRaises(ValueError):
                self.execute(items)

    def test_invalid_layout(self):
        self.layout["head"] = Shared((2,))
        with self.assertRaises(ValueError):
            self.make()
        self.layout["head"] = Shared((1,))
        self.types["l"] = Submodel(.9, {"r"})
        with self.assertRaises(ValueError):
            self.make()

    def test_reject_invalid_counter(self):
        self.batch[0].state[self.counter].fill(-1)
        with self.assertRaises(ValueError):
            self.execute(self.batch)

    def test_submodel_validation(self):
        for value in (0, -1, True, float("nan"), 1.1):
            with self.assertRaises(ValueError):
                Submodel(value)
        with self.assertRaises(ValueError):
            Shared((0, 0))
