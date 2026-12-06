from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from hanabi.clue_ranker import ClueRanker, DIM, FORMAT
from hanabi.evaluate import write_report
from hanabi.ranker_iteration import train


class RankerIterationTests(unittest.TestCase):
    def test_reproducible_positions_and_loadable_checkpoint(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            parent = root / "parent.json"
            write_report({"format": FORMAT, "weights": [0.0] * DIM, "margin": 0.1}, parent)
            serial = train(parent, 5, 41, workers=1, initial_margin=0.0)
            parallel = train(parent, 5, 41, workers=2, initial_margin=0.0)
            self.assertEqual(serial, parallel)
            self.assertEqual(serial["positions"], 5)
            self.assertGreaterEqual(serial["alternative_rollouts"], 5)
            self.assertGreater(serial["environment_actions"], serial["positions"])
            write_report(serial, root / "next.json")
            self.assertEqual(ClueRanker.load(root / "next.json").margin, 0.0)
