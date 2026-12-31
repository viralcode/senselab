"""Regression checks for packaging, dataset selection and isolated execution."""

import json
import sys
import tempfile
import unittest
from ctypes.util import find_library
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

import shared
import steps
import tasks


class ReleaseTests(unittest.TestCase):
    def test_training_split(self):
        records = json.loads((shared.R / "training.json").read_text())
        ids = [r["id"] for r in records]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertTrue(all(601 <= n <= 974 for n in ids))

    def test_writers_match_training_metadata(self):
        for name, source in (("tasks", tasks.pairs), ("steps", steps.pairs)):
            with self.subTest(writer=name):
                stats = json.loads((shared.R / f"{name}.json").read_text())["stats"]
                pairs = list(source())
                self.assertEqual(len(pairs), stats["pairs"])
                self.assertEqual(len({code for _, code in pairs}), stats["programs"])
                self.assertEqual(len({q for q, _ in pairs}), stats["unique_prompts"])

    @unittest.skipUnless(find_spec("torch"), "PyTorch required for training")
    def test_writer_output_directory(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(shared, "R", Path(tmp)):
            shared.fit(
                "probe",
                [("one", "print(1)"), ("two", "print(2)")],
                epochs=1,
                width=16,
                channels=16,
                embed=8,
                span=4,
                position=4,
                threads=1,
            )
            for suffix in ("json", "npz"):
                self.assertTrue((Path(tmp) / f"probe.{suffix}").is_file())

    @unittest.skipUnless(
        sys.platform.startswith("linux") and find_library("seccomp"),
        "Linux and libseccomp required for isolated checks",
    )
    def test_wrong_result_fails_even_with_optimized_python(self):
        from benchmark import execute, preload

        source = "def increment(value):\n    return value + 1"
        lib = preload()
        for expected, status in ((5, "pass"), (42, "assertion")):
            task = {
                "test_setup_code": "",
                "test_list": [f"assert solve(4) == {expected}"],
            }
            self.assertEqual(execute(lib, source, task), status)
