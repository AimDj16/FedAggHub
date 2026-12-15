import json
import subprocess
import sys
import unittest
from importlib.metadata import version

import fedagghub as hub


class FoundationTests(unittest.TestCase):
    def test_version_matches_distribution(self):
        self.assertEqual(hub.__version__, version("fedagghub"))

    def test_cohort_values(self):
        expected = {"identical", "structurally_related", "arbitrary"}
        self.assertEqual({item.value for item in hub.ArchitectureRelation}, expected)

    def test_configuration_round_trip(self):
        for relation in hub.ArchitectureRelation:
            with self.subTest(relation=relation):
                value = json.loads(json.dumps(relation))
                self.assertIs(hub.ArchitectureRelation(value), relation)

    def test_unknown_relation_rejected(self):
        with self.assertRaises(ValueError):
            hub.ArchitectureRelation("unknown")

    def test_isolated_import(self):
        subprocess.run(
            [sys.executable, "-I", "-c",
             "import sys, fedagghub; "
             "assert not set(sys.modules).intersection("
             "{'torch', 'tensorflow', 'jax', 'numpy', 'keras'})"],
            check=True,
        )
