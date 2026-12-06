from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

try:
    import numpy as np
except ImportError:
    np = None

if np is not None:
    from hanabi.bots import choose
    from hanabi.distill_ranker import DistilledPolicy
    from hanabi.game import Game
    from hanabi.learner import action_id
    from hanabi.literal_specialist import DIM
    from hanabi.team_distill import BASE, HIDDEN, ROUTE_WIDTH, TeamStudent, _route_view, base_features


@unittest.skipIf(np is None, "mixed student uses optional NumPy")
class TeamDistillTests(unittest.TestCase):
    def test_proposal_support_preserves_teacher_move_under_both_rules(self):
        for empty in (True, False):
            g = Game(51, empty_clues=empty)
            while not g.over:
                view = g.view(g.current)
                move = choose(view, "lantern")
                x, mask = base_features(view)
                self.assertEqual(x.shape, (20, len(BASE)))
                self.assertTrue(np.isfinite(x).all())
                self.assertTrue(mask[action_id(move)])
                self.assertFalse(set(np.flatnonzero(mask)) - {action_id(a) for a in view["legal"]})
                g.apply(move)

    def test_standalone_checkpoint_and_hidden_card_swap(self):
        game = Game(418, empty_clues=True)
        twin = deepcopy(game)
        original = twin._hands[0][0].card
        j = next(i for i, card in enumerate(twin._deck) if card != original)
        twin._hands[0][0].card, twin._deck[j] = twin._deck[j], original
        self.assertNotEqual(game.training_hand(0), twin.training_hand(0))
        np.testing.assert_array_equal(base_features(game.view(0))[0], base_features(twin.view(0))[0])
        with TemporaryDirectory() as d:
            root = Path(d)
            DistilledPolicy(4).save(root/"prior.npz")
            style = {"table": {}, "tempering": .6}
            w = {"linear":np.zeros(len(BASE)), "input":np.zeros((len(BASE), HIDDEN)),
                 "bias":np.zeros(HIDDEN), "output":np.zeros(HIDDEN), "gain":np.zeros(DIM)}
            student = TeamStudent((root/"prior.npz").read_bytes(), style, w, .15, .4)
            student.save(root/"model.npz")
            with patch("hanabi.team_distill.choose", side_effect=AssertionError), \
                 patch("hanabi.literal_specialist.LiteralSpecialist.choose", side_effect=AssertionError), \
                 patch.object(Game, "training_hand", side_effect=AssertionError):
                for threshold in (0, .9):
                    policy = TeamStudent.load(root/"model.npz", gate=threshold)
                    a = policy.choose(game.view(0))
                    self.assertIn(a, game.view(0)["legal"])
                    self.assertEqual(a, policy.choose(twin.view(0)))

    def test_outcome_router_uses_public_distinctions_and_last_fuse_safety(self):
        g = Game(14, empty_clues=True)
        g.lives = 1
        view = g.view(0)
        play = {"type": "play", "index": 0}
        clue = next(a for a in view["legal"] if a["type"] == "hint")
        z, safe = _route_view(view, play, clue, .3, False)
        self.assertEqual(len(z), ROUTE_WIDTH)
        self.assertTrue(np.isfinite(z).all())
        self.assertFalse(safe)
        _, safe = _route_view(view, play, clue, .3, True)
        self.assertTrue(safe)

    def test_nonlinear_routing_respects_margin_and_permission(self):
        from hanabi.team_distill import ROUTE_UNITS

        with TemporaryDirectory() as folder:
            path = Path(folder)
            DistilledPolicy(11).save(path / "prior.npz")
            weights = {"linear": np.zeros(len(BASE)), "input": np.zeros((len(BASE), HIDDEN)),
                       "bias": np.zeros(HIDDEN), "output": np.zeros(HIDDEN), "gain": np.zeros(DIM)}
            student = TeamStudent((path / "prior.npz").read_bytes(), {"table": {}, "tempering": .6},
                                  weights, .15, .4, routing=np.zeros(ROUTE_WIDTH), route_margin=.3)
            student.route_net = {"input": np.zeros((ROUTE_WIDTH, ROUTE_UNITS)), "bias": np.zeros(ROUTE_UNITS),
                                 "out": np.zeros(ROUTE_UNITS), "outbias": np.ones(1),
                                 "mean": np.zeros(ROUTE_WIDTH), "scale": np.ones(ROUTE_WIDTH)}
            student.save(path / "student.npz")
            restored = TeamStudent.load(path / "student.npz")
            view_features = np.zeros(ROUTE_WIDTH)
            self.assertTrue(restored.route_decision(view_features, True, False))
            self.assertFalse(restored.route_decision(view_features, False, False))
            restored.route_net["outbias"][:] = -.2
            self.assertTrue(restored.route_decision(view_features, True, True))
            restored.route_net["outbias"][:] = -.4
            self.assertFalse(restored.route_decision(view_features, True, True))

    def test_post_clue_play_uses_identical_features_for_hidden_hand_permutations(self):
        from hanabi.clue_ranker import DIM as ranker_dim, FORMAT as ranker_format
        from hanabi.partner_model import PartnerModel
        from hanabi.pragmatic_belief import PragmaticBelief
        from hanabi.team_distill import PLAY_FEATURES, _play_inputs

        belief = PragmaticBelief({"format": ranker_format, "weights": [0.] * ranker_dim, "margin": 0.})
        classifier = PartnerModel({}, .5, .7)
        for empty in (False, True):
            game = Game(418, empty_clues=empty)
            hint = next(a for a in game.view(0)["legal"] if a["type"] == "hint" and a["kind"] == "color"
                        and any(c["color"] == a["value"] for c in game.view(0)["partner"]))
            game.apply(hint)
            twin = deepcopy(game)
            # Preserve this clue's visible touch pattern while changing the acting player's identity.
            old = twin._hands[1][0].card
            j = next(i for i, c in enumerate(twin._deck) if c != old and c.color == old.color)
            twin._hands[1][0].card, twin._deck[j] = twin._deck[j], old
            self.assertNotEqual(game.training_hand(1), twin.training_hand(1))
            natural = {"type": "discard", "index": 0}
            with patch.object(Game, "training_hand", side_effect=AssertionError):
                ids, features = _play_inputs(game.view(1), natural, belief, classifier)
                other_ids, other_features = _play_inputs(twin.view(1), natural, belief, classifier)
            self.assertEqual(ids, other_ids)
            self.assertGreater(len(ids), 0)
            self.assertEqual(features.shape, (len(ids), len(PLAY_FEATURES)))
            np.testing.assert_array_equal(features, other_features)
            game.lives = 1
            self.assertEqual(_play_inputs(game.view(1), natural, belief, classifier), ([], None))

    def test_sharded_collection_resumes_after_interruption(self):
        from contextlib import redirect_stdout
        import io
        import json
        from hanabi.team_distill import route_collect_sharded

        with TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            root = Path(tmp)
            model, teacher, data = root / "student", root / "teacher", root / "data"
            model.write_bytes(b"student")
            teacher.write_bytes(b"teacher")
            seen = []
            def collect(job):
                index = job[3]
                seen.append(index)
                if seen == [0, 1, 2]:
                    raise RuntimeError("interrupt")
                row = (np.full(ROUTE_WIDTH, index), index)
                return [row], index + 3, 18, "self", False
            with patch("hanabi.team_distill._route_job", side_effect=collect):
                args = dict(deals=5, roots_per_deal=1, workers=1, shard_size=2)
                with self.assertRaisesRegex(RuntimeError, "interrupt"):
                    route_collect_sharded(model, teacher, 62, data, **args)
                self.assertTrue((data / "shards" / "00000000" / "collection.json").is_file())
                self.assertFalse((data / "collection.json").exists())
                route_collect_sharded(model, teacher, 62, data, **args)
                route_collect_sharded(model, teacher, 62, data, **args)
            self.assertEqual(seen, [0, 1, 2, 2, 3, 4])
            with np.load(data / "examples.npz", allow_pickle=False) as d:
                np.testing.assert_array_equal(d["deal"], np.arange(5))
            report = json.loads((data / "collection.json").read_text())
            self.assertEqual(report["simulator_transitions"], 25)
            self.assertEqual(len(report["shard_receipts_sha256"]), 3)
            with self.assertRaisesRegex(ValueError, "different training plan"):
                route_collect_sharded(model, teacher, 63, data, **args)
