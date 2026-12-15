"""Exercise the installed API with nested, mutable Python data."""

import unittest
from copy import deepcopy
from dataclasses import FrozenInstanceError, replace

from fedagghub.core import (
    ArchitectureRelation, Assignment, Contribution, FieldSpec, ModelSpec,
    ModelState, RoundPlan, run_round,
)


class ListBackend:
    def describe(self, state):
        return [FieldSpec(k, (len(v),), type(v[0]).__name__) for k, v in state.items()]

    def clone(self, state):
        return deepcopy(state)


class MutatingStrategy:
    calls = 0

    def aggregate(self, plan, models, contributions):
        self.calls += 1
        for state in models.values():
            state["w"][0] = -1.0
        for item in contributions:
            item.state["w"][0] += 1.0
            models[item.assignment.source.model_id] = item.state
        self.retained = models
        return models


class ContractTests(unittest.TestCase):
    def setUp(self):
        self.a = ModelSpec("s", "small", 4, (FieldSpec("w", (1,), "float"),))
        self.b = ModelSpec("d", "deep", 2, (FieldSpec("w", (2,), "float"),))
        self.x = Assignment("x", self.a)
        self.y = Assignment("y", self.b)
        self.plan = RoundPlan("p", 7, ArchitectureRelation.ARBITRARY, (self.x, self.y))
        self.models = {"s": ModelState(self.a, {"w": [0.0]}),
                       "d": ModelState(self.b, {"w": [1.0, 2.0]})}
        self.u = Contribution("p", 7, self.x, 10, {"w": [5.0]})
        self.v = Contribution("p", 7, self.y, 3, {"w": [2.0, 4.0]})
        self.strategy = MutatingStrategy()

    def execute(self, *items):
        return run_round(self.plan, self.models, iter(items),
                         backend=ListBackend(), strategy=self.strategy)

    def test_full_round_and_isolation(self):
        before = deepcopy((self.models, self.u, self.v))
        result = self.execute(self.u, self.v)
        self.assertEqual(result.contributor_ids, ("x", "y"))
        self.assertEqual(result.total_samples, 13)
        self.assertEqual((result.plan_id, result.round_id), ("p", 7))
        self.assertEqual([m.spec.version for m in result.models], [5, 3])
        self.strategy.retained["s"]["w"][0] = 99.0
        self.assertEqual(result.models[0].state["w"], [6.0])
        self.assertEqual(before, (self.models, self.u, self.v))

    def test_inactive_group_keeps_state_and_version(self):
        result = self.execute(self.u)
        self.assertEqual(result.inactive_model_ids, ("d",))
        self.assertEqual(result.models[1], self.models["d"])
        result.models[1].state["w"].clear()
        self.assertEqual(self.models["d"].state["w"], [1.0, 2.0])

    def test_invalid_batch_never_calls_strategy(self):
        for batch in [
            (), (self.u, self.u), (replace(self.u, plan_id="old"),),
            (replace(self.u, round_id=6),),
            (replace(self.u, assignment=Assignment("unknown", self.a)),),
            (replace(self.u, assignment=Assignment("x", self.b)),),
            (replace(self.u, assignment=Assignment("x", replace(self.a, version=3))),),
            (self.u, replace(self.v, state={"w": [2.0]})),
            (replace(self.u, state={"other": [1.0]}),),
            (replace(self.u, state={"w": [1]}),),
        ]:
            with self.subTest(batch=batch), self.assertRaises(ValueError):
                self.execute(*batch)
        self.assertEqual(self.strategy.calls, 0)

    def test_invalid_source(self):
        for source in [ModelState(replace(self.a, version=3), {"w": [0.0]}),
                       ModelState(self.a, {"w": [0]})]:
            self.models["s"] = source
            with self.assertRaises(ValueError):
                self.execute(self.u)
        del self.models["s"]
        with self.assertRaises(ValueError):
            self.execute(self.u)
        self.assertEqual(self.strategy.calls, 0)

    def test_invalid_outputs(self):
        for output in [{}, {"s": {"w": [1]}, "d": {"w": [1.0, 2.0]}}]:
            self.strategy.aggregate = lambda *args: output
            with self.assertRaises(ValueError):
                self.execute(self.u)

    def test_counts(self):
        for count in [0, -1, 1.5, True]:
            with self.assertRaises(ValueError):
                replace(self.u, sample_count=count)

    def test_invalid_plan(self):
        for assignments in [(), (self.x, self.x),
                            (self.x, Assignment("y", replace(self.a, version=8))),
                            (self.x, Assignment("y", replace(self.b, architecture_id="small")))]:
            with self.assertRaises(ValueError):
                replace(self.plan, assignments=assignments)
        with self.assertRaises(ValueError):
            replace(self.plan, relation=ArchitectureRelation.IDENTICAL)

    def test_immutable_canonical_metadata(self):
        fields = [FieldSpec("z", (), "int", "buffer"), FieldSpec("a", (3,), "float")]
        model = replace(self.a, fields=fields)
        fields.clear()
        self.assertEqual([f.name for f in model.fields], ["a", "z"])
        with self.assertRaises(FrozenInstanceError):
            model.version = 9
        for invalid in [(), self.a.fields * 2]:
            with self.assertRaises(ValueError):
                replace(model, fields=invalid)

    def test_identical_and_related_cohorts(self):
        for relation in (ArchitectureRelation.IDENTICAL, ArchitectureRelation.STRUCTURALLY_RELATED):
            self.plan = replace(self.plan, relation=relation,
                                assignments=(self.x, Assignment("y", self.a)))
            self.models = {"s": self.models["s"]}
            second = replace(self.u, assignment=self.plan.assignments[1])
            self.assertEqual(self.execute(self.u, second).total_samples, 20)
