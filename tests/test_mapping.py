import unittest
from dataclasses import replace

try:
    import numpy as np
except ModuleNotFoundError:
    np = None

from fedagghub.core import (
    ArchitectureRelation, Assignment, Contribution, ModelSpec, ModelState, RoundPlan,
)
from fedagghub.mapping import ClientMap, FieldMap, MappedPlan, extract_submodel, run_mapped_round


@unittest.skipIf(np is None, "requires numpy extra")
class MappingTests(unittest.TestCase):
    def setUp(self):
        from fedagghub.backends.numpy import NumPyBackend
        self.backend = NumPyBackend(buffers={"step"})
        state = {"w": np.arange(9, dtype="f4").reshape(3, 3),
                 "step": np.array(4), "bias": np.array(3.)}
        spec = ModelSpec("parent", "net", 2, tuple(self.backend.describe(state)))
        self.parent = ModelState(spec, state)
        self.a, self.b = (Assignment(k, spec) for k in "ab")
        plan = RoundPlan("id", 8, ArchitectureRelation.STRUCTURALLY_RELATED,
                         (self.a, self.b))
        self.extra = (FieldMap("bias", ()), FieldMap("step", ()))
        self.ma = ClientMap("a", (FieldMap("w", ((2, 0), (1, 0))), *self.extra))
        self.mb = ClientMap("b", (FieldMap("w", ((0,), (1, 2))), *self.extra))
        self.plan = MappedPlan(plan, (self.ma, self.mb))
        self.u = Contribution("id", 8, self.a, 1, self.extract("a"))
        self.v = Contribution("id", 8, self.b, 3, self.extract("b"))

    def extract(self, key):
        return extract_submodel(self.plan, self.parent, key, backend=self.backend)

    def execute(self, *items):
        return run_mapped_round(self.plan, self.parent, items, backend=self.backend)

    def test_permuted_extraction_and_round_trip(self):
        np.testing.assert_array_equal(self.u.state["w"], [[7, 6], [1, 0]])
        for items in [(self.u,), (self.u, self.v)]:
            model = self.execute(*items).result.models[0]
            self.assertEqual(model.spec.version, 3)
            for name, original in self.parent.state.items():
                np.testing.assert_array_equal(model.state[name], original)
                self.assertFalse(np.shares_memory(model.state[name], original))

    def test_overlap_weighting_and_uncovered_coordinates(self):
        for item, value in [(self.u, 2), (self.v, 10)]:
            for array in item.state.values():
                array.fill(value)
        for items in [(self.u, self.v), (self.v, self.u)]:
            out = self.execute(*items)
            state = out.result.models[0].state
            np.testing.assert_array_equal(state["w"], [[2, 8, 10], [3, 4, 5], [2, 2, 8]])
            self.assertEqual(state["w"].dtype, np.float32)
            self.assertEqual(state["bias"].item(), 8)
            self.assertEqual(state["step"].item(), 4)
            self.assertNotIn("step", out.sample_totals)
            np.testing.assert_array_equal(out.contributor_counts["w"],
                                          [[1, 2, 1], [0, 0, 0], [1, 1, 0]])
            np.testing.assert_array_equal(out.sample_totals["w"],
                                          [[1, 4, 3], [0, 0, 0], [1, 1, 0]])
        np.testing.assert_array_equal(self.parent.state["w"], np.arange(9).reshape(3, 3))

    def test_bad_indices(self):
        for axis in [(1, 1), (), (-1,), (True,), (1.5,)]:
            with self.assertRaises(ValueError):
                FieldMap("w", (axis,))
        for axes in [((3,), (0,)), ((0,),)]:
            bad = ClientMap("a", (FieldMap("w", axes), *self.extra))
            with self.assertRaises(ValueError):
                replace(self.plan, clients=(bad, self.mb))

    def test_map_identity(self):
        for clients in [(self.ma,), (self.ma, self.ma),
                        (ClientMap("a", self.extra), self.mb)]:
            with self.assertRaises(ValueError):
                replace(self.plan, clients=clients)
        with self.assertRaises(ValueError):
            self.extract("absent")

    def test_round_validation(self):
        for items in [(), (self.u, self.u), (replace(self.u, plan_id="old"),),
                      (replace(self.u, round_id=7),), (replace(self.u, state=self.v.state),)]:
            with self.assertRaises(ValueError):
                self.execute(*items)
        with self.assertRaises(OverflowError):
            self.execute(replace(self.u, sample_count=2**63))

    def test_full_coverage_matches_fedavg(self):
        from fedagghub.averaging import FedAvg
        from fedagghub.core import run_round
        full = FieldMap("w", ((0, 1, 2), (0, 1, 2)))
        self.plan = replace(self.plan, clients=tuple(
            ClientMap(k, (full, *self.extra)) for k in "ab"))
        u = replace(self.u, state=self.extract("a"))
        v = replace(self.v, state=self.extract("b"))
        v.state["w"] += 20
        result = run_round(self.plan.plan, {"parent": self.parent}, [u, v],
                           backend=self.backend, strategy=FedAvg(self.backend))
        mapped = self.execute(u, v).result
        for key in self.parent.state:
            np.testing.assert_array_equal(result.models[0].state[key], mapped.models[0].state[key])

    def test_random_3d_maps_against_coordinate_loop(self):
        rng = np.random.default_rng(42)
        shape = (4, 3, 5)
        for trial in range(30):
            source = {"w": rng.normal(size=shape)}
            spec = ModelSpec("p", "net", trial, tuple(self.backend.describe(source)))
            assignments = tuple(Assignment(str(i), spec) for i in range(5))
            plan = RoundPlan(str(trial), trial, ArchitectureRelation.STRUCTURALLY_RELATED,
                             assignments)
            sums = np.zeros(shape)
            totals = np.zeros(shape, dtype=int)
            clients, updates = [], []
            for i, assignment in enumerate(assignments):
                axes = tuple(tuple(rng.permutation(d)[:rng.integers(1, d + 1)].tolist())
                             for d in shape)
                clients.append(ClientMap(str(i), (FieldMap("w", axes),)))
                local = rng.normal(size=tuple(map(len, axes)))
                n = i + 1
                updates.append(Contribution(str(trial), trial, assignment, n, {"w": local}))
                for pos in np.ndindex(local.shape):
                    index = tuple(axis[j] for axis, j in zip(axes, pos))
                    sums[index] += local[pos] * n
                    totals[index] += n
            expected = np.divide(sums, totals, out=source["w"].copy(), where=totals > 0)
            out = run_mapped_round(MappedPlan(plan, tuple(clients)), ModelState(spec, source),
                                   updates, backend=self.backend)
            np.testing.assert_allclose(out.result.models[0].state["w"], expected, atol=1e-14)
            np.testing.assert_array_equal(out.sample_totals["w"], totals)
