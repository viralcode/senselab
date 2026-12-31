"""Reader invariants on invented documents. No pretrained weights needed."""

import unittest
import numpy as np
from answers import answer


class Reader:
    def encode(self, strings):
        # Keep all candidates tied to isolate the selection safeguards.
        return np.ones((len(strings), 1))

    def generate(self, *args, **kwargs):
        raise AssertionError("Comparisons must not return the first generated span")


class Coverage(unittest.TestCase):
    def setUp(self):
        self.rows = [["a"], ["b"], ["a"]]
        self.lines = [
            "Seek rest in the shade of the old tree Someone at the gate blew a trumpet",
            "There is rest at the end of our work",
            "Those who carry heavy loads should rest often",
        ]
        self.req = {
            "q": "Compare the two texts",
            "ids": [0, 1, 2],
            "terms": ["rest"],
            "compare": True,
            "works": ["a", "b"],
            "choices": [[[9, 16], [0, 9]], [[0, 9]], [[0, 8]]],
        }

    def run_case(self):
        return answer(Reader(), self.req, self.rows, self.lines)

    def test_topic_from_media_and_unrelated_quote(self):
        result = self.run_case()
        self.assertEqual(len(result["evidence"]), 2)
        for item in result["evidence"]:
            self.assertIn("rest", item["text"])
            self.assertIn(item["text"], self.lines[item["position"]])
            self.assertNotIn("trumpet", item["text"])

    def test_missing_evidence(self):
        self.req["choices"][1] = []
        self.assertEqual(self.run_case()["text"], "")

    def test_requested_source_absent(self):
        self.req["works"].append("c")
        self.assertEqual(self.run_case()["text"], "")

    def test_two_passages_from_same_source(self):
        self.rows[1] = ["a"]
        self.assertEqual(self.run_case()["text"], "")

    def test_mismatched_terms(self):
        self.req["terms"] = ["rest", "tree"]
        self.assertEqual(self.run_case()["text"], "")

    def test_refuse_cut_negation(self):
        self.lines[1] = "Never seek rest at the end of our work"
        self.req["choices"][1] = [[1, 9]]
        self.assertEqual(self.run_case()["text"], "")

    def test_bounds(self):
        self.req["choices"][1] = [[-1, 100]]
        self.assertEqual(self.run_case()["text"], "")


if __name__ == "__main__":
    unittest.main()
