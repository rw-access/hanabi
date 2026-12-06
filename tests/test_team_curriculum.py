from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

try:
    import numpy as np
except ImportError:
    np = None

if np is not None:
    from hanabi.distill_ranker import DistilledPolicy
    from hanabi.game import Game
    from hanabi.literal_specialist import DIM
    from hanabi.team_curriculum import COLUMNS, WIDTH, CurriculumPolicy, _eligible, alternatives
    from hanabi.team_distill import BASE, HIDDEN, TeamStudent


@unittest.skipIf(np is None, "curriculum uses optional NumPy")
class CurriculumTests(unittest.TestCase):
    def test_alternatives_only_use_the_acting_seats_visible_cards(self):
        parent = SimpleNamespace(w={"gain":np.zeros(DIM)})
        for empty in (False, True):
            game = Game(541, empty_clues=empty)
            for _ in range(3):
                view = game.view(game.current)
                game.apply(next(a for a in view["legal"] if a["type"]=="hint" and a["kind"]=="rank"))
            seat = game.current
            view = game.view(seat)
            natural = {"type":"discard","index":0}
            twin = deepcopy(game)
            for slot in twin._hands[seat]:
                matching = [i for i,c in enumerate(twin._deck) if c != slot.card and
                            c.color in slot.knowledge()["colors"] and c.rank in slot.knowledge()["ranks"]]
                if matching:
                    j = matching[0]
                    slot.card, twin._deck[j] = twin._deck[j], slot.card
                    break
            self.assertNotEqual(game.training_hand(seat),twin.training_hand(seat))
            with patch.object(Game,"training_hand",side_effect=AssertionError):
                a,x = alternatives(view,natural,parent,.15)
                b,y = alternatives(twin.view(seat),natural,parent,.15)
            self.assertEqual(a,b)
            self.assertTrue(a)
            self.assertTrue(all(move in view["legal"] and move != natural for move in a))
            self.assertEqual(x.shape,(len(a),len(COLUMNS)))
            self.assertTrue(np.isfinite(x).all())
            np.testing.assert_array_equal(x,y)
            self.assertFalse(_eligible(view,{"type":"play","index":0},.1))
            self.assertFalse(_eligible(view,natural,.9))
            game.lives = 1
            a,x = alternatives(game.view(seat),natural,parent,.15)
            for i,move in enumerate(a):
                if move["type"]=="play":
                    # The natural action is a discard. Its play-safety feature is zero.
                    self.assertEqual(x[i,COLUMNS.index("difference_play-literal-safe")],1)

    def test_checkpoint_embeds_parent_and_requires_positive_scales(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp)
            DistilledPolicy(17).save(p/"base.npz")
            w = {"gain":np.zeros(DIM),"input":np.zeros((len(BASE),HIDDEN)),"bias":np.zeros(HIDDEN),
                 "linear":np.zeros(len(BASE)),"output":np.zeros(HIDDEN)}
            router = TeamStudent((p/"base.npz").read_bytes(),{"table":{},"tempering":.5},w,.15,.4)
            router.save(p/"router.npz")
            n = len(COLUMNS)
            weights = {"mean":np.zeros(n),"scale":np.ones(n),"linear":np.zeros(n),"intercept":np.zeros(1),
                       "input":np.zeros((n,WIDTH)),"bias":np.zeros(WIDTH),"out":np.zeros(WIDTH)}
            policy = CurriculumPolicy((p/"router.npz").read_bytes(),weights,.9)
            policy.save(p/"mixed.npz")
            restored = CurriculumPolicy.load(p/"mixed.npz")
            from hanabi.team_curriculum import _curriculum
            self.assertEqual(_curriculum(p/"mixed.npz", .2).margin, .2)
            self.assertEqual(_curriculum(p/"mixed.npz").margin, .9)
            g = Game(23)
            self.assertEqual(restored.choose(g.view(0)),router.choose(g.view(0)))
            weights["scale"][0] = 0
            policy.save(p/"bad.npz")
            with self.assertRaisesRegex(ValueError,"Invalid mixed curriculum"):
                CurriculumPolicy.load(p/"bad.npz")

    def test_curriculum_resume_keeps_difficulty_and_deal_groups(self):
        from contextlib import redirect_stdout
        import io
        import json
        from hanabi.team_curriculum import collect

        with TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            path = Path(tmp)
            parent = path/"parent"
            parent.write_bytes(b"parent-id")
            calls = []
            def job(task):
                i = task[2]
                calls.append(i)
                if calls == [0,1,2]:
                    raise RuntimeError("interrupt")
                return [(np.full(len(COLUMNS), i, dtype="f"), 1, 0)], 5, "lantern", i%2==0, False, 1
            with patch("hanabi.team_curriculum._job",side_effect=job):
                options = dict(deals=5,trials=1,workers=1,shard_size=2)
                with self.assertRaisesRegex(RuntimeError,"interrupt"):
                    collect(parent,path/"data",92,**options)
                collect(parent,path/"data",92,**options)
                collect(parent,path/"data",92,**options)
            self.assertEqual(calls,[0,1,2,2,3,4])
            with np.load(path/"data"/"examples.npz",allow_pickle=False) as d:
                np.testing.assert_array_equal(d["root"],np.arange(5)*5)
                np.testing.assert_array_equal(d["hard"],[True,False,True,False,True])
            report = json.loads((path/"data"/"collection.json").read_text())
            self.assertEqual(report["difficult_deals"]["lantern"],3)
            self.assertEqual(report["labels"],5)
            self.assertEqual(report["simulator_transitions"],25)
