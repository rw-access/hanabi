"""Durable two-seat tables. Only authenticated views cross the HTTP boundary."""
from __future__ import annotations

from copy import deepcopy
from hashlib import sha256
import re
import secrets
from urllib.parse import parse_qs

from .bots import choose
from .game import Game, IllegalMove


class RoomError(ValueError):
    def __init__(self, status, message):
        super().__init__(message)
        self.status = status


def _token_hash(token):
    if not isinstance(token, str) or not 16 <= len(token) <= 256 or not token.isascii():
        raise RoomError(403, "A valid seat credential is required.")
    return sha256(token.encode("ascii")).hexdigest()


def replay_frame(current, draw_order, actions, seat, deal_id, query):
    """Rebuild one read-only frame from the current deal's private record."""
    try:
        if len(query) > 512:
            raise ValueError
        params = parse_qs(query, strict_parsing=True, max_num_fields=3, keep_blank_values=True)
        if set(params) != {"id", "turn", "reveal"}:
            raise ValueError
        requested_id, = params["id"]
        turn, = params["turn"]
        reveal, = params["reveal"]
        if not (re.fullmatch(r"[A-Za-z0-9_-]{1,128}", requested_id)
                and re.fullmatch(r"0|[1-9][0-9]{0,4}", turn) and reveal in ("0", "1")):
            raise ValueError
    except ValueError:
        raise RoomError(400, "Invalid replay request.") from None
    turn = int(turn)
    if requested_id != deal_id or turn > current.turn:
        raise RoomError(409, "This replay position is no longer available.")
    if reveal == "1" and not current.over:
        raise RoomError(409, "You can reveal your cards after the deal ends.")

    game = Game.from_draw_order(draw_order, empty_clues=current.empty_clues)
    for action in actions[:turn]:
        game.apply(action)
    frame = dict(game.view(seat), id=deal_id, legal=[], recording=False)
    if reveal == "1":
        frame["revealed_hand"] = game.training_hand(seat)
    return frame


def review_game(current, draw_order, actions, seat, deal_id, query):
    """Return pre-move observations for the authenticated seat's played turns."""
    try:
        if len(query) > 512:
            raise ValueError
        params = parse_qs(query, strict_parsing=True, max_num_fields=1, keep_blank_values=True)
        if set(params) != {"id"}:
            raise ValueError
        requested_id, = params["id"]
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", requested_id):
            raise ValueError
    except ValueError:
        raise RoomError(400, "Invalid review request.") from None
    if requested_id != deal_id:
        raise RoomError(409, "This deal is no longer available.")
    if not current.over:
        raise RoomError(409, "You can review your moves after the deal ends.")

    game = Game.from_draw_order(draw_order, empty_clues=current.empty_clues)
    observations = []
    for action in actions:
        if game.current == seat:
            view = game.view(seat)
            del view["history"]
            observations.append(view)
        game.apply(action)
    return {"seat": seat, "history": current.view(seat)["history"], "observations": observations}


class Room:
    """A private record and its reconstituted game, owned by one room transaction."""

    def __init__(self, record, game):
        self._record = record
        self._game = game

    @classmethod
    def create(cls, code, mode, token, style=None, *, recurrent=False):
        if mode not in ("solo", "online"):
            raise RoomError(400, "Unknown table mode.")
        digest = _token_hash(token)
        game = Game(empty_clues=True)
        record = {
            "format": 1,
            "code": code,
            "mode": mode,
            "deal_id": secrets.token_urlsafe(12),
            "seats": [digest, None],
            "draw_order": game.initial_draw_order(),
            "actions": [],
        }
        if style is not None:
            if mode != "solo" or style not in ("casual", "competitive"):
                raise RoomError(400, "Choose a solo play style.")
            record["play_style"] = style
            if recurrent:
                record["recurrent_partner"] = True
        return cls(record, game)

    @classmethod
    def restore(cls, record):
        if record.get("format") != 1:
            raise ValueError("Unsupported stored room version")
        record = deepcopy(record)
        game = Game.from_draw_order(record["draw_order"], empty_clues=True)
        for action in record["actions"]:
            game.apply(action)
        return cls(record, game)

    def dump(self):
        """Return private versioned storage data, including both seats' hidden cards."""
        return deepcopy(self._record)

    def _seat(self, digest):
        for seat, stored in enumerate(self._record["seats"]):
            if stored is not None and secrets.compare_digest(stored, digest):
                return seat
        return None

    def _authenticated_seat(self, token):
        seat = self._seat(_token_hash(token))
        if seat is None:
            raise RoomError(403, "This credential has no seat at this table.")
        return seat

    @property
    def _waiting(self):
        return self._record["mode"] == "online" and self._record["seats"][1] is None

    @property
    def recurrent_partner(self):
        return self._record.get("recurrent_partner", False)

    def join(self, token):
        digest = _token_hash(token)
        seat = self._seat(digest)
        if seat is None:
            if not self._waiting:
                raise RoomError(409, "Both seats at this table are occupied.")
            seat = 1
            self._record["seats"][seat] = digest
        return self._public(seat)

    def _public(self, seat):
        game = None
        status = "waiting"
        if not self._waiting:
            status = "finished" if self._game.over else "playing"
            game = dict(self._game.view(seat), id=self._record["deal_id"], recording=False)
            if "play_style" in self._record:
                game["play_style"] = self._record["play_style"]
        return {"code": self._record["code"], "mode": self._record["mode"],
                "seat": seat, "status": status, "game": game}

    def view(self, token):
        return self._public(self._authenticated_seat(token))

    def replay(self, token, query):
        seat = self._authenticated_seat(token)
        if self._waiting:
            raise RoomError(409, "Waiting for your teammate to join.")
        frame = replay_frame(self._game, self._record["draw_order"], self._record["actions"],
                             seat, self._record["deal_id"], query)
        if "play_style" in self._record:
            frame["play_style"] = self._record["play_style"]
        return {"game": frame}

    def review(self, token, query):
        seat = self._authenticated_seat(token)
        game = review_game(self._game, self._record["draw_order"], self._record["actions"],
                           seat, self._record["deal_id"], query)
        return {"game": game}

    def _recurrent_reply(self, game, style):
        from .hosted_partner import choose_recurrent, recurrent_revision

        revision = recurrent_revision()
        saved = self._record.get("partner_state", {})
        carry = None
        if saved.get("revision") == revision and saved.get("turn") == self._game.turn:
            carry = saved.get("carry")
        if carry is None and self._record["actions"]:
            historical = Game.from_draw_order(self._record["draw_order"], empty_clues=game.empty_clues)
            for move in self._record["actions"]:
                if historical.current == 1:
                    _, carry = choose_recurrent(historical.view(1), style, carry)
                historical.apply(move)
        reply, carry = choose_recurrent(game.view(1), style, carry)
        return reply, {"revision": revision, "turn": game.turn + 1, "carry": carry}

    def act(self, token, deal_id, turn, action):
        seat = self._authenticated_seat(token)
        if not isinstance(deal_id, str) or type(turn) is not int:
            raise RoomError(400, "The deal ID and turn are required.")
        if self._waiting:
            raise RoomError(409, "Waiting for your teammate to join.")
        game = self._game
        if deal_id != self._record["deal_id"] or turn != game.turn:
            raise RoomError(409, "This position has changed. Refresh the table.")
        if game.over or seat != game.current:
            raise RoomError(409, "It is not your turn.")
        solo = self._record["mode"] == "solo"
        if solo:
            game = deepcopy(game)
        try:
            game.apply(action)
        except IllegalMove as error:
            raise RoomError(422, str(error)) from error
        actions = [dict(action)]
        partner_state = None
        if solo and not game.over:
            style = self._record.get("play_style")
            if style is None:
                reply = choose(game.view(1), "adaptive")
            elif self.recurrent_partner:
                reply, partner_state = self._recurrent_reply(game, style)
            else:
                from .hosted_partner import choose_hosted

                reply = choose_hosted(game.view(1), style)
            game.apply(reply)
            actions.append(reply)
        self._game = game
        self._record["actions"].extend(actions)
        if partner_state is not None:
            self._record["partner_state"] = partner_state
        return self._public(seat)
