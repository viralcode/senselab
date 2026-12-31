import unittest
import numpy as np
import torch
from sklearn.metrics import adjusted_rand_score
from benchmark import ari, episodes
from learner import cos, geometry, targets, fit, objective, partition


class LabTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(30)
        self.a = torch.randn(2, 12, 14)
        self.b = torch.randn(2, 12, 9)
        self.u, self.v, self.x = geometry(self.a, self.b)(self.a, self.b)
        self.p = targets(self.u, self.v)

    def test_ari(self):
        for i in range(60):
            rng = np.random.default_rng(i)
            a, b = rng.integers(0, 7, size=(2, 21))
            self.assertAlmostEqual(ari(a, b), adjusted_rand_score(a, b))

    def test_shuffling_support(self):
        idx = torch.randperm(12)
        a, b = self.a[:, idx], self.b[:, idx]
        u, v, x = geometry(a, b)(a, b)
        z = fit(self.x, self.p)
        z2 = fit(x, targets(u, v))
        torch.testing.assert_close(z[:, idx], z2, atol=2e-6, rtol=1e-5)
        for first, second in zip(cos(z, z), cos(z2, z2)):
            self.assertAlmostEqual(
                ari(partition(first.numpy())[idx.numpy()], partition(second.numpy())),
                1.0,
            )

    def test_no_cross_episode(self):
        z = fit(self.x, self.p)
        one = fit(self.x[:1], self.p[:1])
        torch.testing.assert_close(z[:1], one)
        self.assertFalse(torch.allclose(z, self.x))
        self.assertFalse(torch.allclose(z, fit(self.x, self.p, "stop")))

    def test_gradients(self):
        # Restrict loss to a single observation. Other rows can only receive incoming gradients.
        w = self.x.clone().requires_grad_()
        p = self.p.clone()
        p[:, 1:] = 0
        for cut in [True, False]:
            grad = torch.autograd.grad(objective(w, p, cut), w)[0]
            self.assertGreater(grad[:, 0].norm().item(), 0.0)
            self.assertEqual(grad[:, 1:].norm().item() > 0, not cut)

    def test_sampler(self):
        import re, json
        from benchmark import W

        phrases = [
            re.split(r"@first@|@second@", " ".join(s.lower().split()))[1].strip()
            for s in json.loads((W / "blind.json").read_text())
        ]
        n = 0
        for e in episodes(True):
            self.assertFalse(set(e["ids"]) & set(e["q"]))
            self.assertFalse(
                {phrases[i] for i in e["ids"]} & {phrases[i] for i in e["q"]}
            )
            n += 1
        self.assertEqual(n, 1800)


if __name__ == "__main__":
    unittest.main()
