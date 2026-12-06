from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

try:
    import numpy as np
except ImportError:
    np = None

if np is not None:
    from hanabi.apprentice import Apprentice, collect, greedy_action, train
    from hanabi.game import Game
    from hanabi.learner import Learner


@unittest.skipIf(np is None, "apprentice training requires optional NumPy")
class ApprenticeTests(unittest.TestCase):
    def test_recurrent_gradient_agrees_with_finite_differences(self):
        model = Apprentice(19)
        # Asymmetric trajectories exercise the padded seat's masked loss.
        episode, _, _, _ = collect(model, 13, 0, 5, 0)
        gradients, _ = model._gradients([episode])
        for parameter in ("input", "recurrent", "output", "hidden_bias", "output_bias"):
            weights = model.weights[parameter]
            index = np.unravel_index(np.abs(gradients[parameter]).argmax(), weights.shape)
            original = weights[index]
            eps = 1e-5
            weights[index] = original + eps
            model._gradients([episode])
            plus = model.batch_loss
            weights[index] = original - eps
            model._gradients([episode])
            minus = model.batch_loss
            weights[index] = original
            self.assertAlmostEqual(gradients[parameter][index], -(plus - minus) / (2 * eps), places=7)

    def test_relabel_student_and_load_standard_checkpoint(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            first = train(37, 1, root / "teacher", epochs=1)
            self.assertEqual(sum(first["teacher_actions"].values()), 37)
            self.assertEqual(first["student_turns"], 0)
            parent = root / "teacher/final.npz"
            second = train(13, 2, root / "student", initial=parent, student_fraction=1)
            self.assertEqual(second["student_turns"], 13)
            self.assertEqual(sum(second["teacher_actions"].values()), 13)
            self.assertEqual(second["parent_sha256"], first["checkpoint_sha256"]["final.npz"])
            model = Learner.load(root / "student/final.npz")
            view = Game(seed=25, empty_clues=True).view(0)
            move, state = greedy_action(model, view, model.initial_state())
            self.assertIn(move, view["legal"])
            self.assertTrue(np.isfinite(state).all())
