import json
import unittest
from unittest.mock import patch

from hanabi.game import Game
from hanabi.rooms import Room, RoomError


HOST = "fixture-host-token"
GUEST = "fixture-guest-token"
STRANGER = "fixture-unseated-token"
CODE = "ABCD2345"


class RoomTests(unittest.TestCase):
    def create(self, mode="online"):
        with patch("hanabi.rooms.Game", return_value=Game(31, empty_clues=True)):
            return Room.create(CODE, mode, HOST)

    def rejected(self, status, operation, *args):
        with self.assertRaises(RoomError) as caught:
            operation(*args)
        self.assertEqual(caught.exception.status, status)

    def test_join_reconnect_and_full(self):
        room = self.create()
        waiting = {"code": CODE, "mode": "online", "status": "waiting", "seat": 0, "game": None}
        self.assertEqual(room.join(HOST), waiting)
        before = room.dump()
        self.rejected(403, room.view, GUEST)
        self.rejected(403, room.join, "")
        self.rejected(409, room.act, HOST, "old-deal", 0, {})
        self.assertEqual(room.dump(), before)
        guest = room.join(GUEST)
        self.assertEqual((guest["seat"], guest["status"], guest["game"]["legal"]), (1, "playing", []))
        self.assertEqual(room.join(GUEST), guest)
        self.rejected(409, room.join, STRANGER)
        self.rejected(403, room.view, STRANGER)
        self.assertEqual(room.join(HOST), room.view(HOST))
        self.assertIn("beliefs", room.view(HOST)["game"])
        self.assertTrue(room.view(HOST)["game"]["empty_clues"])

    def test_wire_views_hide_private_fields_and_unknown_identity_for_each_seat(self):
        room = self.create()
        room.join(GUEST)
        saved = room.dump()
        for token in (HOST, GUEST):
            self.assertNotIn(token, json.dumps(saved))
        for seat, token in enumerate((HOST, GUEST)):
            view = room.view(token)
            wire = json.dumps(view)
            for private in ("draw_order", "actions", "seed", "own_card_targets", *saved["seats"]):
                self.assertNotIn(private, wire)
            swapped = room.dump()
            deck = swapped["draw_order"]
            index = next(i for i in range(10, len(deck)) if deck[i] != deck[seat])
            deck[index], deck[seat] = deck[seat], deck[index]
            alternate = Room.restore(swapped)
            self.assertEqual(alternate.view(token), view)
            other = (GUEST, HOST)[seat]
            self.assertNotEqual(alternate.view(other)["game"]["partner"], room.view(other)["game"]["partner"])

    def test_replay_uses_the_callers_historical_view_and_only_reveals_after_end(self):
        room = self.create()
        room.join(GUEST)
        people = (HOST, GUEST)
        initial = [room.view(token)["game"] for token in people]
        deal = initial[0]["id"]
        first = f"id={deal}&turn=0&reveal=0"
        reveal = f"id={deal}&turn=0&reveal=1"
        self.rejected(403, room.replay, STRANGER, first)
        self.rejected(409, room.replay, HOST, reveal)
        self.rejected(409, room.replay, HOST, "id=old-deal&turn=0&reveal=0")
        self.rejected(409, room.replay, HOST, f"id={deal}&turn=1&reveal=0")
        self.rejected(400, room.replay, HOST, f"{first}&reveal=1")
        self.rejected(400, room.replay, HOST, f"id={deal}&turn=-1&reveal=0")
        self.rejected(400, room.replay, HOST, f"id={deal}&turn=0&reveal=2")

        room.act(HOST, deal, 0, {"type": "hint", "kind": "rank", "value": 2})
        at_one = [room.view(token)["game"] for token in people]
        room.act(GUEST, deal, 1, {"type": "discard", "index": 0})
        stored = room.dump()
        room = Room.restore(stored)
        for seat, token in enumerate(people):
            self.assertEqual(room.replay(token, first), {"game": {**initial[seat], "legal": []}})
            self.assertEqual(room.replay(token, f"id={deal}&turn=1&reveal=0"),
                             {"game": {**at_one[seat], "legal": []}})
        self.assertEqual(room.dump(), stored)

        current = room.view(HOST)["game"]
        while not current["over"]:
            room.act(people[current["current"]], deal, current["turn"], {"type": "play", "index": 0})
            current = room.view(HOST)["game"]
        finished = room.dump()
        for seat, token in enumerate(people):
            expected = [{key: card[key] for key in ("color", "rank")}
                        for card in initial[1 - seat]["partner"]]
            plain = room.replay(token, first)["game"]
            self.assertEqual(room.replay(token, reveal), {"game": {**plain, "revealed_hand": expected}})
        self.assertEqual(room.dump(), finished)

    def test_post_game_review_contains_only_the_callers_pre_move_views(self):
        room = self.create()
        room.join(GUEST)
        people = (HOST, GUEST)
        current = room.view(HOST)["game"]
        deal = current["id"]
        query = f"id={deal}"
        self.rejected(403, room.review, STRANGER, query)
        self.rejected(409, room.review, HOST, query)
        self.rejected(409, room.review, HOST, "id=old-deal")
        self.rejected(400, room.review, HOST, f"{query}&seat=1")
        self.rejected(400, room.review, HOST, f"{query}&id=other")

        expected = ([], [])
        while not current["over"]:
            self.assertLess(current["turn"], 150)
            seat = current["current"]
            before = room.view(people[seat])["game"]
            expected[seat].append({key: value for key, value in before.items()
                                   if key not in ("id", "recording", "history")})
            move = next(action for action in before["legal"]
                        if action["type"] == ("hint" if not before["turn"] else "play"))
            current = room.act(people[seat], deal, before["turn"], move)["game"]

        final = room.dump()
        restored = Room.restore(final)
        for seat, token in enumerate(people):
            self.assertEqual(restored.review(token, query),
                             {"game": {"seat": seat, "history": current["history"],
                                       "observations": expected[seat]}})
        self.assertEqual(restored.dump(), final)

    def test_moves_validate_before_mutation_and_stale_retry_applies_only_once(self):
        room = self.create()
        room.join(GUEST)
        initial = room.view(HOST)["game"]
        move = {"type": "hint", "kind": "rank", "value": 3}
        deal_id = initial["id"]
        for status, args in (
            (403, (STRANGER, deal_id, 0, move)),
            (409, (GUEST, deal_id, 0, move)),
            (409, (HOST, "another-deal", 0, move)),
            (400, (HOST, deal_id, False, move)),
            (422, (HOST, deal_id, 0, {"type": "play", "index": True})),
        ):
            self.rejected(status, room.act, *args)
            self.assertEqual(room.view(HOST)["game"], initial)
        accepted = room.act(HOST, deal_id, 0, move)["game"]
        self.assertEqual((accepted["turn"], accepted["current"], accepted["legal"]), (1, 1, []))
        self.rejected(409, room.act, HOST, deal_id, 0, move)
        self.assertEqual(room.view(HOST)["game"], accepted)
        self.assertEqual(room.view(GUEST)["game"]["history"], accepted["history"])

    def test_persist_and_restore_both_seats_through_end_of_game(self):
        room = self.create()
        room.join(GUEST)
        while not room.view(HOST)["game"]["over"]:
            current = room.view(HOST)["game"]
            token = (HOST, GUEST)[current["current"]]
            room.act(token, current["id"], current["turn"], {"type": "play", "index": 0})
            restored = Room.restore(json.loads(json.dumps(room.dump())))
            for player in (HOST, GUEST):
                self.assertEqual(restored.view(player), room.view(player))
            room = restored
        final = room.view(HOST)
        self.assertEqual(final["status"], "finished")
        self.rejected(409, room.act, HOST, final["game"]["id"], final["game"]["turn"], {})

    def test_solo_adaptive_reply_is_part_of_same_position_and_survives_restore(self):
        room = self.create("solo")
        first = room.view(HOST)["game"]
        self.rejected(409, room.join, GUEST)
        move = {"type": "hint", "kind": "rank", "value": 2}
        result = room.act(HOST, first["id"], 0, move)
        self.assertEqual((result["game"]["turn"], result["game"]["current"]), (2, 0))
        self.assertEqual([entry["player"] for entry in result["game"]["history"]], [0, 1])
        with patch("hanabi.rooms.choose", side_effect=AssertionError("Restore must use the saved reply")):
            self.assertEqual(Room.restore(room.dump()).view(HOST), result)

    def test_hosted_policy_failure_leaves_the_same_turn_available(self):
        room = Room.create(CODE, "solo", HOST, "competitive")
        start = room.view(HOST)["game"]
        action = {"type": "hint", "kind": "rank", "value": 2}
        with patch("hanabi.hosted_partner.choose_hosted", side_effect=RuntimeError("model unavailable")):
            with self.assertRaises(RuntimeError):
                room.act(HOST, start["id"], 0, action)
        self.assertEqual(room.view(HOST)["game"], start)
        self.assertEqual(room.dump()["actions"], [])

        def reply(view, style):
            self.assertEqual(style, "competitive")
            self.assertEqual((view["seat"], view["current"]), (1, 1))
            self.assertNotIn("draw_order", view)
            self.assertTrue(all(set(slot) == {"colors", "ranks"} for slot in view["hand"]))
            return view["legal"][0]

        with patch("hanabi.hosted_partner.choose_hosted", side_effect=reply):
            result = room.act(HOST, start["id"], 0, action)
        self.assertEqual(result["game"]["turn"], 2)
        self.assertEqual(result, Room.restore(room.dump()).view(HOST))

    def test_hosted_recurrent_memory_is_private_and_can_be_rebuilt_after_a_release(self):
        room = Room.create(CODE, "solo", HOST, "casual", recurrent=True)
        start = room.view(HOST)["game"]
        action = {"type": "hint", "kind": "rank", "value": 2}
        steps = []

        def reply(view, style, carry):
            self.assertEqual(style, "casual")
            self.assertEqual((view["seat"], view["current"]), (1, 1))
            self.assertNotIn("draw_order", view)
            self.assertTrue(all(set(slot) == {"colors", "ranks"} for slot in view["hand"]))
            steps.append((view["turn"], carry))
            return action, [*(carry or []), view["turn"]]

        with (patch("hanabi.hosted_partner.recurrent_revision", return_value="original"),
              patch("hanabi.hosted_partner.choose_recurrent", side_effect=reply)):
            first = room.act(HOST, start["id"], 0, action)
            resumed = Room.restore(json.loads(json.dumps(room.dump())))
            second = resumed.act(HOST, start["id"], 2, action)
        self.assertEqual(steps, [(1, None), (3, [1])])
        self.assertEqual(first["game"]["turn"], 2)
        self.assertEqual(second["game"]["turn"], 4)
        self.assertNotIn("partner_state", second)
        self.assertNotIn("partner_state", second["game"])
        self.assertEqual(resumed.dump()["partner_state"], {"revision": "original", "turn": 4, "carry": [1, 3]})

        steps.clear()
        with (patch("hanabi.hosted_partner.recurrent_revision", return_value="updated"),
              patch("hanabi.hosted_partner.choose_recurrent", side_effect=reply)):
            resumed.act(HOST, start["id"], 4, action)
        self.assertEqual(steps, [(1, None), (3, [1]), (5, [1, 3])])
        self.assertEqual(resumed.dump()["partner_state"], {"revision": "updated", "turn": 6, "carry": [1, 3, 5]})

        saved = resumed.dump()
        saved["partner_state"] = {"revision": "updated", "turn": 4, "carry": [1, 3]}
        restored = Room.restore(saved)
        steps.clear()
        with (patch("hanabi.hosted_partner.recurrent_revision", return_value="updated"),
              patch("hanabi.hosted_partner.choose_recurrent", side_effect=reply)):
            restored.act(HOST, start["id"], 6, action)
        self.assertEqual(steps, [(1, None), (3, [1]), (5, [1, 3]), (7, [1, 3, 5])])
