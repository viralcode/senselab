"""Exercise input boundaries, training separation and packaged results."""

import hashlib
import json
import unittest
from env27 import ROOT, V26
from language import Translator, clauses
from holdout import probes
from train27 import dataset
from benchmark26 import groups
from blind import cases


class TranslatorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = Translator()
        cls.labels, cls.training = dataset()

    def test_labels(self):
        self.assertEqual(len(self.labels), 66)
        self.assertEqual(len(self.training), 3278)
        self.assertEqual(set(self.labels), self.model.valid)
        for key in self.labels:
            self.assertEqual(self.model.translate(key)[0], key)

    def test_unfamiliar(self):
        original = {s for _, q, _, _ in probes() for s, v in clauses(q)}
        self.assertEqual(len(original), 48)
        self.assertFalse(original & self.training.keys())
        variants = {
            s for _, q, _, _ in dict(groups())["reworded"] for s, v in clauses(q)
        }
        self.assertEqual(len(variants - self.training.keys()), 4)
        final = {s for q, _ in cases() for s, v in clauses(q)}
        self.assertEqual((len(final), len(final & self.training.keys())), (40, 2))
        self.assertTrue(
            all(
                any(q not in self.training for q, _ in clauses(prompt))
                for prompt, _ in cases()
            )
        )

    def test_boundaries(self):
        for prompt in [
            "copy the numbers then do not sort ascending then return the list",
            "sort ascending",
            "first then then last",
            "copy the numbers then return the median",
            "keep 1 or 2 then return the list",
            "@1@ then return the list",
            "copy the numbers then sort randomly then return the list",
            "copy the numbers then keep values above and below 10 then return the list",
        ]:
            with self.assertRaises(ValueError, msg=prompt):
                self.model.parse(prompt)

    def test_literals(self):
        self.assertEqual(
            self.model.parse("Copy the numbers; keep numbers >=-137; sum the results.")[
                1
            ],
            ("keep numbers at least @1@", "-137"),
        )
        self.assertEqual(
            self.model.parse(
                "Trim each word and then keep words containing K then return the list"
            )[1],
            ("keep strings containing @1@", "K"),
        )

    def test_released_weights_and_reports(self):
        report = json.loads((ROOT / "results.json").read_text())
        for k, path in [
            ("language", ROOT / "encoder.json"),
            ("writer", V26 / "workflow.npz"),
        ]:
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), report[k])
        for key, expected in [
            ("new_english", 24),
            ("reworded", 24),
            ("original", 16),
            ("fresh", 128),
            ("independent", 24),
        ]:
            rows = report[key]["rows"]
            self.assertEqual(len(rows), expected)
            self.assertEqual(sum(x["status"] == "pass" for x in rows), expected)
            for row in rows:
                self.assertEqual(
                    [list(x) for x in self.model.parse(row["prompt"])],
                    row["instructions"],
                )


if __name__ == "__main__":
    unittest.main()
