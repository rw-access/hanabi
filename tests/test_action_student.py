from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

try:
    import numpy as np
except ImportError:
    np = None

if np is not None:
    from hanabi.action_student import ActionStudent, COLUMNS, NumpyOptimizer, action_features, train
    from hanabi.game import Game
    from hanabi.group_policy import choose_group
    from hanabi.learner import action_id


@unittest.skipIf(np is None, "action student needs optional NumPy")
class ActionStudentTests(unittest.TestCase):
    def test_move_features_and_inference_do_not_call_teacher(self):
        game = Game(seed=319, empty_clues=True)
        # On a blank chalkboard the oldest card is chop, all five own cards are unpainted.
        view = game.view(0)
        rows, mask = action_features(view)
        legal = view["legal"]
        self.assertEqual(set(np.flatnonzero(mask)), {action_id(a) for a in legal})
        self.assertEqual(rows[:5, COLUMNS.index("chop")].tolist(), [1, 0, 0, 0, 0])
        self.assertEqual(rows[:5, COLUMNS.index("painted")].sum(), 0)
        with patch("hanabi.action_student.choose_group", side_effect=AssertionError):
            self.assertIn(ActionStudent(7).choose(view), legal)

    def test_scorer_learns_and_serializes_with_relabeling(self):
        game = Game(seed=13, empty_clues=True)
        student = ActionStudent(6)
        rows, masks, labels = [], [], []
        for _ in range(12):
            view = game.view(game.current)
            x, legal = action_features(view)
            teacher = choose_group(view)
            rows.append(x)
            masks.append(legal)
            labels.append(action_id(teacher))
            game.apply(teacher)
        x, legal, y = np.stack(rows), np.stack(masks), np.array(labels)
        opt = NumpyOptimizer(student, 0.005)

        def loss():
            scores = np.where(legal, student.scores(x), -np.inf)
            return (np.logaddexp.reduce(scores, axis=1) - scores[np.arange(len(y)), y]).mean()

        initial_loss = loss()
        for _ in range(50):
            opt.update(x, legal, y)
        self.assertLess(loss(), initial_loss / 2)
        with TemporaryDirectory() as d:
            path = Path(d) / "model.npz"
            student.save(path)
            np.testing.assert_array_equal(ActionStudent.load(path).scores(x), student.scores(x))
            report = train(25, 32, Path(d) / "run", initial=path, student_fraction=1, chunk=16)
            self.assertEqual((report["environment_steps"], report["student_turns"]), (25, 25))
            self.assertEqual(sum(report["teacher_actions"].values()), 25)
