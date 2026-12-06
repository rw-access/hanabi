from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

try:
    import numpy as np
except ImportError:
    np = None

if np is not None:
    from hanabi.distill_ranker import DistilledPolicy
    from hanabi.distill_rl import _objective, _probability, train
    from hanabi.game import Game


@unittest.skipIf(np is None, "neural fine tuning needs optional NumPy")
class DistillRLTests(unittest.TestCase):
    def test_paired_return_and_kl_gradient_matches_finite_differences(self):
        legal = np.array([[True, True, True, False], [False, True, True, True]])
        slate = legal.copy()
        slate[0, 1] = False
        root = np.array([True, False])
        scores = np.array([[.1, -.1, .2, .3], [.3, .9, -.2, 2.]])
        prior = _probability(-scores, legal, 1.6)
        returns = np.array([[3., 0., -4., 0.], [0., 0., 0., 0.]])
        analytic = _objective(scores, legal, slate, returns, root, prior, 1.6, .8)

        def loss():
            p = _probability(scores, legal, 1.6)
            q = _probability(scores, slate, 1.6)
            gain = (q[root] * returns[root]).sum(axis=1).mean()
            cross_entropy = -(prior * np.log(np.maximum(p, 1e-50))).sum(axis=1).mean()
            return .8 * cross_entropy - gain

        for i in range(2):
            for j in range(4):
                original = scores[i, j]
                scores[i, j] = original + 1e-5
                plus = loss()
                scores[i, j] = original - 1e-5
                minus = loss()
                scores[i, j] = original
                self.assertAlmostEqual(analytic[i, j], (plus - minus) / 2e-5, places=7)
        np.testing.assert_array_equal(analytic[~legal], np.array([0., 0.]))

    def test_fixed_parent_and_closed_loop_action_accounting(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            parent = root / "parent.npz"
            DistilledPolicy(14).save(parent)
            report = train(parent, root / "rl", deals=2, seed=891, batch_deals=1,
                           roots_per_deal=1, alternatives=2, epochs=1, control_every=1)
            self.assertEqual(report["training_roots"], 2)
            self.assertEqual(report["alternative_rollouts"], 4)
            self.assertEqual(report["paired_control_deals"], 2)
            self.assertEqual(sum(report[k] for k in ("positive_rollouts", "tied_rollouts", "negative_rollouts")), 4)
            self.assertGreater(report["environment_actions"], report["alternative_rollouts"])
            self.assertTrue(np.isfinite(report["final_batch_metrics"]["entropy"]))
            model = DistilledPolicy.load(root / "rl/final.npz")
            view = Game(seed=83, empty_clues=True).view(0)
            self.assertIn(model.choose(view), view["legal"])
