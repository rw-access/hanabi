from collections import Counter
import importlib.util
import unittest


@unittest.skipUnless(importlib.util.find_spec("numpy"), "Requires NumPy")
class JointHandTests(unittest.TestCase):
    def test_exact_joints_recover_literal_marginals_and_label_weight(self):
        import numpy as np
        from hanabi.bots import choose
        from hanabi.game import Game
        from hanabi.joint_response import joint_distribution, _pool
        from hanabi.pragmatic_belief import encode

        g = Game(72)
        while not g.over:
            v = g.view(g.current)
            if g.turn in (0, 5, 13, 31) or v["final_turns"] is not None:
                _, prior = encode(v)
                p, z = joint_distribution(v, prior > 0)
                np.testing.assert_allclose(p, prior, rtol=2e-6)
                self.assertGreater(z, 0)
                copies = Counter(_pool(v))
                for card, expected in enumerate(p.sum(0)):
                    self.assertLessEqual(expected, copies[card] + 1e-8)
            g.apply(choose(v, "group"))

    def test_partition_gradient_matches_marginal(self):
        import numpy as np
        from hanabi.game import Game
        from hanabi.joint_response import joint_distribution
        from hanabi.pragmatic_belief import encode

        v = Game(13).view(0)
        _, p = encode(v)
        tilted = (p > 0) * np.exp(np.random.default_rng(55).uniform(-1, 1, size=p.shape))
        observed, z = joint_distribution(v, tilted)
        i, c = 1, int(np.argmax(p[1]))
        moved = tilted.copy()
        moved[i, c] *= np.exp(0.00001)
        _, znew = joint_distribution(v, moved)
        self.assertAlmostEqual((np.log(znew) - np.log(z)) / 0.00001, observed[i, c], places=5)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "Requires Torch")
    def test_training_partition_and_gradients_match_inference(self):
        import numpy as np
        import torch
        from hanabi.game import Game
        from hanabi.joint_response import joint_distribution, _pool, _torch_log_partition
        from hanabi.pragmatic_belief import encode

        view = Game(412).view(0)
        _, p = encode(view)
        logits = torch.randn(1, 5, 25, dtype=torch.float64, requires_grad=True)
        legal = torch.as_tensor((p > 0)[None])
        z = _torch_log_partition(logits, legal, torch.tensor([_pool(view)]), torch.tensor([5]))
        z.backward()
        marg, total = joint_distribution(view, np.exp(logits.detach().numpy()[0]) * (p > 0))
        self.assertAlmostEqual(z.item(), np.log(total), places=8)
        np.testing.assert_allclose(logits.grad.numpy()[0], marg, atol=1e-8)
