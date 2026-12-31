"""Check the new corpora and all shipped tensors without requiring PyTorch."""

import json
import re
import struct
import unittest
from collections import Counter

import numpy as np

from bundle import pack
from corpus import ROOT, collections_pairs
from reviewer import examples
from skills import pairs


class ModelTests(unittest.TestCase):
    def test_training_metadata(self):
        for name, source in [
            ("reduce", collections_pairs),
            ("skills", pairs),
            ("review", lambda: ((q, c) for _, q, c in examples())),
        ]:
            with self.subTest(model=name):
                stats = json.loads((ROOT / f"{name}.json").read_text())["stats"]
                records = list(source())
                programs = {code for _, code in records}
                self.assertEqual(len(records), stats["pairs"])
                self.assertEqual(len(programs), stats["programs"])
                if "unique_prompts" in stats:
                    self.assertEqual(
                        len({q for q, _ in records}), stats["unique_prompts"]
                    )
                for code in programs:
                    # Loop training uses placeholders for numbers copied from the prompt.
                    code = re.sub(r"@N\d+@", "3", code)
                    compile(code, "training example", "exec")

    def test_browser_weights(self):
        blob = pack()
        offset = 4 + struct.unpack_from("<I", blob)[0]
        model = json.loads(blob[4:offset])
        weights = np.frombuffer(blob, dtype="<f4", offset=offset)
        self.assertTrue(np.isfinite(weights).all())
        cursor = 0
        for name, info in model.items():
            self.assertNotIn("epochs", info.get("stats", {}))
            start = cursor
            for index, *shape in info["ranges"].values():
                self.assertEqual(index, cursor)
                cursor += int(np.prod(shape))
            if "parameters" in info.get("stats", {}):
                self.assertEqual(cursor - start, info["stats"]["parameters"], name)
        self.assertEqual(cursor, len(weights))
        self.assertEqual(len(weights), 5979018)

    def test_benchmark_accounting(self):
        data = json.loads((ROOT / "benchmark.json").read_text())
        self.assertEqual({int(i) for i in data["by_task"]}, set(range(11, 511)))
        self.assertEqual(Counter(data["by_task"].values()), data["totals"])
        self.assertEqual(
            data["totals"]["pass"] - data["baseline"]["pass"],
            data["new_passes"] - data["lost_passes"],
        )


if __name__ == "__main__":
    unittest.main()
