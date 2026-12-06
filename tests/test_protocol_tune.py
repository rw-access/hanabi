from copy import deepcopy
from unittest import TestCase, skipUnless
import importlib.util


@skipUnless(importlib.util.find_spec("numpy"), "NumPy required for parameter search")
class ProtocolTuningTests(TestCase):
    def test_zero_is_control_and_candidate_is_independent(self):
        from hanabi.protocol_tune import PARAMS, checkpoint
        from hanabi.protocol_value import DIM

        parent = {
            "code": {"hold": 1.0, "urgent": 0.75, "discard_bias": 0.35},
            "weights": [0.0] * DIM,
            "margin": 0.1,
            "save_override": {"margin": 0.2, "min_risk": 0.16},
            "retention": {"exponent": 1.0, "play_threshold": 0.7, "omission": {"exponent": 1.0}},
        }
        before = deepcopy(parent)
        self.assertEqual(checkpoint(parent, [0] * len(PARAMS)), parent)
        new = checkpoint(parent, [1] * len(PARAMS))
        self.assertNotEqual(new["weights"], parent["weights"])
        self.assertNotEqual(new["code"], parent["code"])
        self.assertEqual(parent, before)
