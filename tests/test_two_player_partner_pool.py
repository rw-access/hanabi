import importlib.util
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np


HAS_RUNTIME = all(importlib.util.find_spec(name) for name in ("jax", "flax", "jaxmarl", "optax"))
if HAS_RUNTIME:
    import jax.numpy as jnp
    from jaxmarl.environments.hanabi.hanabi import HanabiEnv

    scripts = Path(__file__).resolve().parents[1] / "scripts" / "accelerated_hanabi"
    with patch.object(sys, "path", [str(scripts), *sys.path]):
        from optimize import partner_turn
        from partner_styles import TRAINING_STYLES


@unittest.skipUnless(HAS_RUNTIME, "Requires the optional JaxMARL training runtime")
class TwoPlayerPartnerPoolTests(unittest.TestCase):
    def test_fixed_actor_uses_the_correct_seat_memory_and_legal_mask(self):
        class Predictor:
            def apply(self, variables, view, memory):
                params = variables["params"]
                scores = jnp.zeros((len(view), 20)).at[:, params["move"]].set(10)
                return memory + params["update"], scores, jnp.zeros(len(view))

        env = HanabiEnv(num_agents=2)
        view = jnp.zeros((3, env.obs_size))
        first_fixed = len(TRAINING_STYLES)
        styles = jnp.array([first_fixed, first_fixed + 1, -1])
        memory = jnp.arange(18, dtype=jnp.float32).reshape(3, 2, 3)
        seats = jnp.array([1, 0, 1])
        legal = jnp.array([(1 << 2) | (1 << 3), 1 << 3, 1 << 4])
        fixed = ({"move": 2, "update": 10}, {"move": 8, "update": 20})
        actions, updated, _ = partner_turn(env, Predictor(), view, styles, legal, memory, seats, fixed)

        np.testing.assert_array_equal(actions, [2, 3, 4])
        expected = np.array(memory)
        expected[0, 1] += 10
        expected[1, 0] += 20
        np.testing.assert_array_equal(updated, expected)

        anchored_actions, anchored, reference = partner_turn(
            env, Predictor(), view, styles, legal, memory, seats, fixed, anchor_index=first_fixed,
        )
        np.testing.assert_array_equal(anchored_actions, actions)
        expected[2, 1] += 10
        np.testing.assert_array_equal(anchored, expected)
        np.testing.assert_array_equal(reference.argmax(-1), [2, 2, 2])
