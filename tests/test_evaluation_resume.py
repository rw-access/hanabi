import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from hanabi.overnight_eval import _checkpoint_rows


class EvaluationRecoveryTests(unittest.TestCase):
    def test_restart_checks_completed_batches_and_separates_changed_inputs(self):
        with TemporaryDirectory() as directory:
            calls = []
            def run(indices):
                calls.append(indices.start)
                return [{"index": i} for i in indices]
            expected = _checkpoint_rows(directory, {"seed": 17}, 65, run)
            self.assertEqual(calls, [0, 32, 64])
            calls.clear()
            shard = next(Path(directory).glob("*/000032.json"))
            packet = json.loads(shard.read_text())
            packet["rows"][0]["index"] = 0
            shard.write_text(json.dumps(packet))
            recovered = _checkpoint_rows(directory, {"seed": 17}, 65, run)
            self.assertEqual(recovered, expected)
            self.assertEqual(calls, [32])
            calls.clear()
            _checkpoint_rows(directory, {"seed": 18}, 65, run)
            self.assertEqual(calls, [0, 32, 64])
