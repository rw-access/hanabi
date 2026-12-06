import importlib.util
import unittest


@unittest.skipUnless(importlib.util.find_spec("numpy"), "Requires NumPy")
class RecurrentSaveTests(unittest.TestCase):
    def test_two_turn_probe_matches_actual_public_replies(self):
        import numpy as np
        from hanabi.bots import choose
        from hanabi.game import Card, Game
        from hanabi.recurrent_saves import _probe, STATS
        from hanabi.response_saves import _ceilings
        from unittest.mock import patch

        game = Game(31419)
        for _ in range(22):
            game.apply(choose(game.view(game.current), policy="group"))
        view = game.view(game.current)
        cards = [Card(**c) for c in game.training_hand(game.current)] + list(game._deck)
        moves = view["legal"][:3]

        def critic(actor, obs, state, value=False):
            logits = np.broadcast_to(np.arange(20, dtype=np.float32), (len(state), 20))
            if value:
                return logits, state, np.ones(len(state)) * 7.25
            return logits, state

        with patch("hanabi.recurrent_saves._batch_predict", critic):
            stats = _probe(view, moves, [cards], np.ones(1), None, np.zeros(3), np.zeros((1, 3)))
        from hanabi.endgame import _world
        from hanabi.accelerated import move_id

        for m, ps in zip(moves, stats):
            g = _world(view, cards)
            cap = sum(_ceilings(view)[1].values())
            g.apply(m)
            one = g.view(g.current)
            mid = sum(_ceilings(one)[1].values())
            reply = max(one["legal"], key=move_id)
            g.apply(reply)
            two = g.view(g.current)
            self.assertEqual(ps[STATS.index("root_loss")], cap - mid)
            self.assertEqual(ps[STATS.index("partner_loss")], mid - sum(_ceilings(two)[1].values()))
            self.assertEqual(ps[STATS.index("score")], g.score - view["score"])
            self.assertEqual(ps[STATS.index("critic")], 7.25)
        self.assertEqual(view, game.view(game.current))

    def test_delayed_terminal_target_separates_early_damage_from_rest(self):
        from copy import deepcopy
        from hanabi.bots import choose
        from hanabi.game import Game
        from hanabi.recurrent_saves import _fork_labels
        from hanabi.response_saves import _ceilings

        class Policy:
            def step(self, view, state):
                before = sum(e["player"] == view["seat"] for e in view["history"])
                if before != state:
                    raise AssertionError("Crossed seat memories")
                return choose(view, policy="group"), state + 1

        actor = Policy()
        game = Game(2273)
        hidden = [0, 0]
        for _ in range(17):
            seat = game.current
            action, hidden[seat] = actor.step(game.view(seat), hidden[seat])
            game.apply(action)
        seat = game.current
        move, hidden[seat] = actor.step(game.view(seat), hidden[seat])
        root = deepcopy(game)
        score, cap, length = _fork_labels(root, move, hidden, actor, horizon=6)
        game.apply(move)
        expected = None
        while not game.over:
            s = game.current
            action, hidden[s] = actor.step(game.view(s), hidden[s])
            game.apply(action)
            if game.turn == root.turn + 6:
                expected = sum(_ceilings(game.view(game.current))[1].values())
        self.assertEqual((score, cap, length), (game.score, expected, game.turn - root.turn))
