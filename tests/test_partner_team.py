import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from hanabi.clue_ranker import ClueRanker, DIM, FORMAT as RANKER_FORMAT
from hanabi.game import Game
from hanabi.partner_model import PartnerModel, train as train_classifier
from hanabi.partner_team import (
    PartnerTeam, Settings, _calibration_deal, _clue_slots, _deck, _estimate,
    _observations, _odds_table, _settings, train,
)
from hanabi.bots import choose


class PartnerTeamTests(unittest.TestCase):
    def test_clue_likelihood_calibration_never_labels_certain_slots(self):
        view = {"seat": 0, "history": [{"type": "hint", "player": 1, "kind": "rank", "matched": [1]}]}
        slots = _clue_slots(view, [0, .34, 1])
        self.assertEqual(len(slots), 1)
        i, p, keys = slots[0]
        self.assertEqual((i, p), (1, .34))
        table = _odds_table({keys[0]: (30, 23, 10.2), keys[1]: (5, 4, 1.7)})
        self.assertGreater(_estimate(table, p, keys), p)
        self.assertEqual(_estimate({}, p, keys), p)
        view["history"][-1]["player"] = 0
        self.assertFalse(_clue_slots(view, [0, .34, 1]))

    def test_convention_only_move_requires_style_evidence_and_spare_fuses(self):
        conventional = {"type": "play", "index": 0}
        literal = {"type": "discard", "index": 1}
        state = (conventional, literal, literal, .3, True, .1, 0, None, None)
        settings = Settings(.1, .75, 1.0, False)
        view = {"lives": 3}
        self.assertEqual(PartnerTeam.decide(view, state, settings), literal)
        confident = (*state[:3], .99, *state[4:])
        self.assertEqual(PartnerTeam.decide(view, confident, settings), conventional)
        self.assertEqual(PartnerTeam.decide({"lives": 2}, confident, settings), literal)

    def test_split_domains_and_private_label_reproducibility(self):
        self.assertEqual(_observations((78, 5)), _observations((78, 5)))
        seeds = [_deck(78, stage, 5)[0] for stage in (
            "clue-labels", "controller-selection", "controller-confirmation")]
        self.assertEqual(len(set(seeds)), 3)
        self.assertTrue(all(s >= 1 << 63 for s in seeds))

    def test_matched_shared_prefix_matches_independent_game(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            rank = root / "rank"
            cls = root / "cls"
            rank.write_text(json.dumps({"format": RANKER_FORMAT, "weights": [0] * DIM, "margin": 0}))
            cls.write_text(json.dumps(train_classifier(2, 905)))
            fitted = train(rank, cls, 1, 1, 840, workers=2)
            self.assertEqual(fitted["calibration_games"], 48)
            out = root / "model"
            out.write_text(json.dumps(fitted))
            model = PartnerTeam.load(out)
            view = Game(991, empty_clues=True).view(0)
            self.assertIn(model.choose(view), view["legal"])
            data = _calibration_deal(0, seed=89, stage="check", prototype=model, settings=[model.settings])
            expected = []
            deck = _deck(89, "check", 0)[0]
            for partner in ("group", "lantern"):
                score = 0
                for seat in (0, 1):
                    game = Game(deck, empty_clues=True)
                    while not game.over:
                        view = game.view(game.current)
                        game.apply(model.choose(view) if game.current == seat else choose(view, partner))
                    score += game.score
                expected.append(score)
            self.assertEqual(expected, data[0][0])


if __name__ == "__main__":
    unittest.main()
