from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

try:
    import numpy as np
except ImportError:
    np = None

if np is not None:
    from hanabi.action_student import ActionStudent, action_features
    from hanabi.clue_ranker import DIM, FORMAT as RANKER_FORMAT
    from hanabi.distill_ranker import DistilledPolicy, features, train
    from hanabi.evaluate import write_report
    from hanabi.game import Game


@unittest.skipIf(np is None, "neural distillation requires optional NumPy")
class DistillationTests(unittest.TestCase):
    def test_anchor_initialization_and_inference_without_teacher(self):
        view = Game(seed=312, empty_clues=True).view(0)
        anchor = ActionStudent(19)
        model = DistilledPolicy(23, anchor)
        raw, legal = action_features(view)
        x, legal2 = features(view, anchor)
        np.testing.assert_array_equal(legal, legal2)
        np.testing.assert_allclose(model.scores(x), anchor.scores(raw), atol=1e-6)
        with TemporaryDirectory() as d:
            cp = Path(d) / "distill.npz"
            model.save(cp)
            restored = DistilledPolicy.load(cp)
            with patch("hanabi.distill_ranker.choose_group", side_effect=AssertionError), \
                 patch("hanabi.clue_ranker.ClueRanker.choose", side_effect=AssertionError):
                self.assertEqual(restored.choose(view), anchor.choose(view))
                self.assertIn(restored.choose(view), view["legal"])

    def test_disjoint_diagnostics_and_warm_start_on_student_rollins(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            ranker = root / "ranker.json"
            write_report({"format": RANKER_FORMAT, "weights": [0.] * DIM, "margin": .25}, ranker)
            cfg = dict(steps=19, seed=2, chunk=8, holdout=9, shard_size=8, epochs=1)
            first = train(ranker, output=root / "a", **cfg)
            self.assertEqual(first["final_holdout"]["actions"], 9)
            self.assertIsNone(first["final_holdout"]["agreement_when_teacher_changed_group"])
            second = train(ranker, output=root / "b", initial=root / "a/final.npz", student_fraction=1, **cfg)
            self.assertEqual(second["student_steps"], 19)
            self.assertEqual(second["parent_sha256"], first["checkpoint_sha256"]["final.npz"])
            self.assertEqual(second["training_disagreements"], 0)
