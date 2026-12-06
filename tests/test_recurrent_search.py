import importlib.util
import unittest


@unittest.skipUnless(importlib.util.find_spec("numpy"), "Requires NumPy")
class RecurrentSearchTests(unittest.TestCase):
    def actor(self):
        import numpy as np
        from hanabi.accelerated import AcceleratedPolicy

        rng = np.random.default_rng(81)
        weights = {}

        def dense(key, source, target):
            weights[key + "/kernel"] = rng.normal(0, 0.10, (source, target)).astype("f")
            weights[key + "/bias"] = rng.normal(0, 0.05, target).astype("f")

        for name, source, target in (
            ("Dense_0", 1033, 8),
            ("Dense_1", 16, 8),
            ("Dense_2", 8, 20),
            ("Dense_3", 34, 8),
            ("Dense_4", 8, 8),
            ("Dense_5", 8, 1),
        ):
            dense(name, source, target)
        for k in ("ir", "hr", "iz", "hz", "in", "hn"):
            dense("GRUCell_0/" + k, 8, 8)
        return AcceleratedPolicy(weights)

    def test_batch_prediction_matches_independent_memories(self):
        import numpy as np
        from hanabi.accelerated import observation
        from hanabi.game import Game
        from hanabi.recurrent_search import _batch_predict

        actor = self.actor()
        obs = np.stack([observation(Game(i).view(0)) for i in (323, 19, 4011)])
        states = np.random.default_rng(980).normal(size=(3, actor.width)).astype("f")
        a, b = _batch_predict(actor, obs, states)
        for i in range(3):
            logits, h = actor.predict(obs[i], states[i])
            np.testing.assert_allclose(a[i], logits, atol=2e-6)
            np.testing.assert_allclose(b[i], h, atol=2e-6)

    def test_public_reconstruction_matches_real_and_counterfactual_partner_views(self):
        import numpy as np
        from hanabi.accelerated import move_id, observation
        from hanabi.bots import choose
        from hanabi.game import Card, Game
        from hanabi.pragmatic_belief import encode
        from hanabi.response_clues import _joint_worlds
        from hanabi.recurrent_search import _history_template, reconstruct

        actor = self.actor()
        for empty in (False, True):
            game = Game(931, empty_clues=empty)
            states = [actor.initial_state(), actor.initial_state()]
            saved = [[], []]
            for turn in range(32):
                s = game.current
                v = game.view(s)
                if turn in (13, 30):
                    face = [Card(**c) for c in game.training_hand(s)] + list(game._deck)
                    template = _history_template(v, face)
                    self.assertEqual(len(template), len(saved[1 - s]))
                    for (obs, mask, _, move), (real, allow, taken) in zip(template, saved[1 - s]):
                        np.testing.assert_array_equal(obs, real)
                        np.testing.assert_array_equal(mask, allow)
                        self.assertEqual(move, taken)
                    _, p = encode(v)
                    worlds = [face, *_joint_worlds(v, p, p, 3)]
                    rec, w = reconstruct(v, worlds, actor, 1.1, 0.45)
                    np.testing.assert_allclose(rec[0], states[1 - s], atol=2e-6)
                    likelihoods = []
                    for idx, cards in enumerate(worlds):
                        h = actor.initial_state()
                        logp = 0
                        for obs, mask, indices, choice in _history_template(v, cards):
                            logits, h = actor.predict(obs, h)
                            if indices:
                                logits = np.where(mask, logits / 1.1, -np.inf)
                                prob = np.exp(logits - logits.max())
                                logp += np.log(0.97 * prob[choice] / prob.sum() + 0.03 / mask.sum())
                        np.testing.assert_allclose(rec[idx], h, atol=2e-6)
                        likelihoods.append(logp * 0.45)
                    ref = np.exp(likelihoods - np.max(likelihoods))
                    ref /= ref.sum()
                    np.testing.assert_allclose(w, ref, atol=2e-6)
                obs = observation(v)
                _, states[s] = actor.predict(obs, states[s])
                move = choose(v, policy="group")
                mask = np.zeros(20, dtype=bool)
                for m in v["legal"]:
                    mask[move_id(m)] = True
                saved[s].append((obs, mask, move_id(move)))
                game.apply(move)

    def test_transfer_preserves_outer_fit_and_records_the_replaced_actor(self):
        import hashlib
        import io
        import json
        import tempfile
        from pathlib import Path
        import numpy as np
        from hanabi.recurrent_search import FORMAT, rebase
        from hanabi.recurrent_saves import FORMAT as SAVE_FORMAT

        with tempfile.TemporaryDirectory() as folder:
            d = Path(folder)
            old = d / "old.npz"
            new = d / "new.npz"
            np.savez_compressed(old, **{"Dense_0/bias": np.ones(8)})
            np.savez_compressed(new, **{"Dense_0/bias": np.zeros(8)})
            old_sha = hashlib.sha256(old.read_bytes()).hexdigest()
            new_sha = hashlib.sha256(new.read_bytes()).hexdigest()
            cfg = json.dumps({"actor_sha256": old_sha})
            inner = d / "inner.npz"
            outer = d / "outer.npz"
            output = d / "transfer.npz"
            np.savez_compressed(
                inner, format=FORMAT, config=cfg, actor=np.frombuffer(old.read_bytes(), np.uint8)
            )
            np.savez_compressed(
                outer,
                format=SAVE_FORMAT,
                config=cfg,
                base=np.frombuffer(inner.read_bytes(), np.uint8),
                weights=np.arange(4),
            )
            rebase(outer, output, actor=new)
            with np.load(output, allow_pickle=False) as z:
                meta = json.loads(z["config"].item())
                self.assertEqual(meta["actor_sha256"], new_sha)
                self.assertEqual(meta["fit_actor_sha256"], old_sha)
                np.testing.assert_array_equal(z["weights"], np.arange(4))
                with np.load(io.BytesIO(z["base"].tobytes()), allow_pickle=False) as base:
                    self.assertEqual(base["actor"].tobytes(), new.read_bytes())
                    self.assertEqual(json.loads(base["config"].item())["fit_actor_sha256"], old_sha)
