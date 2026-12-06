"""Serve an in-memory human + bot table on loopback, optionally behind an HTTPS proxy."""
from __future__ import annotations

import argparse
import hashlib
from copy import deepcopy
import json
import re
import secrets
import sqlite3
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import partial
from http.cookies import CookieError, SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from .bots import choose
from .game import Game, IllegalMove
from .recordings import RecordingStore
from .rooms import RoomError, replay_frame, review_game

STATIC = Path(__file__).parent / "static"
ASSETS = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
    "/solo-worker.js": ("solo-worker.js", "text/javascript; charset=utf-8"),
    "/solo-policy.js": ("solo-policy.js", "text/javascript; charset=utf-8"),
    "/recurrent.weights": ("recurrent.weights", "application/octet-stream"),
    "/styles.css": ("styles.css", "text/css; charset=utf-8"),
    "/cards.css": ("cards.css", "text/css; charset=utf-8"),
    "/deck.webp": ("deck.webp", "image/webp"),
    "/icon.png": ("icon.png", "image/png"),
}
COOKIE = "hanabi_table"
TTL = 24 * 3600
TEAMMATES = {
    "lantern": ("Lantern", "Lantern reads each clue literally."),
    "adaptive": ("Adaptive", "Adaptive looks for a clue that proves you can play a card. It can also "
                 "protect a last useful copy on your oldest untouched card. A number clue touching "
                 "the oldest unclued card asks you to save it. Other clues point to the newest "
                 "matching card as a play. A card you can prove playable is safe either way. "
                 "An empty clue only rules out that value. "
                 "After either player misplays, Adaptive reads clues literally."),
}


@dataclass
class Session:
    game: Game
    deal_id: str
    touched: float
    recording: bool = False
    describe_slots: Callable[[dict], dict] | None = None
    draw_order: list[dict] | None = field(default=None, repr=False)
    actions: list[dict] = field(default_factory=list, init=False, repr=False)

    def public(self):
        view = dict(self.game.view(0), id=self.deal_id, recording=self.recording)
        if self.describe_slots is not None:
            view["slot_guide"] = self.describe_slots(view)
        return {"game": view}

    def replay(self, query):
        if self.draw_order is None:
            raise RoomError(409, "This replay position is no longer available.")
        frame = replay_frame(self.game, self.draw_order, self.actions, 0, self.deal_id, query)
        frame["recording"] = self.recording
        return {"game": frame}

    def review(self, query):
        if self.draw_order is None:
            raise RoomError(409, "This deal is no longer available.")
        return {"game": review_game(self.game, self.draw_order, self.actions, 0, self.deal_id, query)}


class LocalTable(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, port=8765, *, public_url=None, teammate="lantern", record_db=None, revision="local", model=None):
        if teammate not in TEAMMATES:
            raise ValueError("Unknown teammate")
        self.teammate = teammate
        self.teammate_display = TEAMMATES[teammate]
        self.choose_move = lambda view: choose(view, teammate)
        self.describe_slots = None
        if model is not None:
            from .overnight_eval import _load, parse_candidate
            kind, sep, path = model.partition("=")
            if not sep or kind not in (
                "ranker", "distill", "advantage", "team", "late", "action", "search", "discard",
                "endgame", "specialist", "specialist-mixed", "protocol", "protocolvalue", "belief", "curriculum",
            ):
                raise ValueError("Use a trained stateless model in the form KIND=CHECKPOINT")
            spec = parse_candidate(f"{kind}:player={path}")
            player = _load([spec])["player"][1]
            self.choose_move = player.choose
            digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()
            self.teammate = f"{kind}-{digest}"
            self.teammate_display = ("Trained partner", "This model learned in simulated two-player games. "
                                    "A rank clue touching your oldest untouched card can ask you to save it. "
                                    "Other clues can point to the newest matching card as a play.")
            if kind in ("specialist-mixed", "curriculum"):
                self.teammate_display = ("Trained partner", "This partner watches how you give and act on clues. "
                                         "It can use Group play and save signals or look for a clue that "
                                         "makes a playable card clear from its color and rank possibilities.")
            if kind in ("protocol", "protocolvalue"):
                from .slot_guide import slot_guide
                code = player.code if kind == "protocol" else player.base.code
                self.describe_slots = partial(slot_guide, code=code)
                rules = ("Each clue also names cards by their position, even when it matches none. "
                         "Preview a clue to see the instruction. Send a play signal only if the named "
                         "cards can play in order. Track those same cards as the hand shifts.")
                if code.discard_signal:
                    rules += " Some discards also signal a play. Select a card to preview its discard."
                self.teammate_display = ("Slot partner", rules)
        self.origin = None
        self.cookie_path = "/"
        self.cookie_name = COOKIE
        if public_url is not None:
            # Only canonical HTTPS URLs with a directory path are supported. These parts
            # also become the exact Host/Origin checks and the Set-Cookie path.
            if not re.fullmatch(r"https://[a-z0-9.-]+(?::[0-9]+)?/(?:[a-zA-Z0-9_-]+/)*", public_url):
                raise ValueError("Use a canonical HTTPS URL with a trailing slash for --public-url")
            public = urlsplit(public_url)
            if public.port in (0, 443):
                raise ValueError("Use a valid port or omit the default HTTPS port")
            self.origin = f"https://{public.netloc}"
            self.cookie_path = public.path
            self.cookie_name = f"__Secure-{COOKIE}"
        self.sessions: dict[str, Session] = {}
        self.lock = threading.Lock()
        self.recordings = RecordingStore(record_db, revision=revision) if record_db is not None else None
        super().__init__(("127.0.0.1", port), Handler)
        port = self.server_port
        self.trusted_hosts = ({public.netloc} if self.origin else
                              {f"localhost:{port}", f"127.0.0.1:{port}"})
        if not self.origin and port == 80:
            self.trusted_hosts.update(("localhost", "127.0.0.1"))

    def get_request(self):
        sock, addr = super().get_request()
        sock.settimeout(5)
        return sock, addr


class Handler(BaseHTTPRequestHandler):
    server_version = "Lantern/1"
    sys_version = ""

    def _send(self, content, status=200, mime="application/json; charset=utf-8", cookie=None):
        body = content if isinstance(content, bytes) else json.dumps(content, separators=(",", ":")).encode()
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Content-Security-Policy", "default-src 'self'; frame-ancestors 'none'; "
                         "base-uri 'none'; form-action 'none'; object-src 'none'")
        if cookie is not None:
            secure = "; Secure" if self.server.origin else ""
            self.send_header("Set-Cookie", f"{self.server.cookie_name}={cookie}; HttpOnly; SameSite=Strict; "
                             f"Path={self.server.cookie_path}; Max-Age={TTL}{secure}")
        self.end_headers()
        self.wfile.write(body)

    def _trusted(self, write=False):
        hosts = self.headers.get_all("Host", [])
        if len(hosts) != 1 or hosts[0] not in self.server.trusted_hosts:
            self._send({"error": "Use the table address printed at startup."}, 403)
            return False
        if write:
            expected = self.server.origin or f"http://{hosts[0]}"
            origins = self.headers.get_all("Origin", [] if self.server.origin else [expected])
            if origins != [expected] or "cross-site" in self.headers.get_all("Sec-Fetch-Site", []):
                self._send({"error": "This table accepts same-origin requests only."}, 403)
                return False
        return True

    def _key(self):
        jar = SimpleCookie()
        try:
            jar.load(self.headers.get("Cookie", ""))
        except CookieError:
            return ""
        key = self.server.cookie_name
        return jar[key].value if key in jar else ""

    def _session(self, now):
        sessions = self.server.sessions
        for stale in [k for k, s in sessions.items() if now - s.touched >= TTL]:
            del sessions[stale]
        session = sessions.get(self._key())
        if session is not None:
            session.touched = now
        return session

    def do_GET(self):
        if not self._trusted():
            return
        if self.path in ASSETS:
            name, mime = ASSETS[self.path]
            content = (STATIC / name).read_bytes()
            if self.path == "/":
                teammate, rules = self.server.teammate_display
                content = content.replace(b"{{teammate}}", teammate.encode()).replace(
                    b"{{teammate_rules}}", rules.encode()).replace(
                    b"{{recording_hidden}}", b"hidden" if self.server.recordings is None else b"")
            return self._send(content, mime=mime)
        if self.path == "/api/game":
            with self.server.lock:
                session = self._session(time.monotonic())
                result = session.public() if session else {"game": None}
            return self._send(result)
        path, _, query = self.path.partition("?")
        if path in ("/api/replay", "/api/review"):
            try:
                with self.server.lock:
                    session = self.server.sessions.get(self._key())
                    if session is None or time.monotonic() - session.touched >= TTL:
                        raise RoomError(403, "A valid table credential is required.")
                    result = session.replay(query) if path == "/api/replay" else session.review(query)
            except RoomError as exc:
                return self._send({"error": str(exc)}, exc.status)
            return self._send(result)
        self._send({"error": "Not found."}, 404)

    def do_POST(self):
        if not self._trusted(write=True):
            return
        if self.path not in ("/api/new", "/api/action"):
            return self._send({"error": "Not found."}, 404)
        if self.headers.get_content_type() != "application/json":
            return self._send({"error": "Send JSON."}, 415)
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 2048:
                return self._send({"error": "Invalid request size."}, 413)
            data = json.loads(self.rfile.read(size))
            if type(data) is not dict:
                raise ValueError
        except (ValueError, RecursionError):
            return self._send({"error": "Invalid JSON object."}, 400)

        try:
            with self.server.lock:
                now = time.monotonic()
                session = self._session(now)
                if self.path == "/api/new":
                    result, status, cookie = self._deal(data, session, now)
                else:
                    result, status = self._act(data, session)
                    cookie = None
        except (sqlite3.Error, OSError):
            return self._send({"error": "Replay storage is unavailable. Try again when storage is ready."}, 503)
        self._send(result, status, cookie=cookie)

    def _deal(self, data, previous, now):
        record = data.get("record", False)
        if set(data) - {"record"} or type(record) is not bool:
            return {"error": "Invalid new deal request."}, 400, None
        store = self.server.recordings
        if record and store is None:
            return {"error": "Replay storage is disabled on this table."}, 400, None
        if previous is None and len(self.server.sessions) >= 128:
            return {"error": "Too many active tables. Try again later."}, 503, None

        deal_id = secrets.token_urlsafe(12)
        replaced = previous.deal_id if previous and previous.recording else None
        if record:
            seed = secrets.token_hex(32)
            game = Game(seed=int(seed, 16), empty_clues=True)
            store.create(deal_id, seed, self.server.teammate, replaced_id=replaced, game=game)
        else:
            game = Game(empty_clues=True)
            if replaced is not None:
                store.mark_replaced(replaced)
        session = Session(game, deal_id, now, recording=record, describe_slots=self.server.describe_slots,
                          draw_order=game.initial_draw_order())
        cookie = secrets.token_urlsafe(32)
        if previous is not None:
            del self.server.sessions[self._key()]
        self.server.sessions[cookie] = session
        return session.public(), 200, cookie

    def _act(self, data, session):
        if session is None:
            return {"error": "No active deal. Start another game."}, 404
        if set(data) != {"action", "id", "turn"} or type(data["turn"]) is not int:
            return {"error": "Invalid move request."}, 400
        if data["id"] != session.deal_id or data["turn"] != session.game.turn or session.game.current != 0:
            return {"error": "This position has changed. Refresh the table."}, 409

        # A replay frame uses the same committed moves as the current position.
        game = deepcopy(session.game)
        try:
            game.apply(data["action"])
        except IllegalMove as error:
            return {"error": str(error)}, 422
        moves = [(0, data["action"])]
        if not game.over:
            bot_move = self.server.choose_move(game.view(1))
            game.apply(bot_move)
            moves.append((1, bot_move))
        if session.recording:
            self.server.recordings.append(session.deal_id, data["turn"], moves, game)
        session.game = game
        session.actions.extend(dict(action) for _, action in moves)
        return session.public(), 200

    # Local logs deliberately omit paths, cookies, and request bodies.
    def log_request(self, code="-", size="-"):
        pass


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--public-url", help="canonical HTTPS table URL when behind a prefix-stripping proxy")
    partner = p.add_mutually_exclusive_group()
    partner.add_argument("--teammate", choices=TEAMMATES, default="lantern")
    partner.add_argument("--model", help="play a frozen local model, e.g. protocol=code.json or protocolvalue=player.json")
    p.add_argument("--record-db", type=Path, help="private local replay database for browser-selected deals")
    p.add_argument("--revision", default="local", help="application revision to include in recorded deals")
    args = p.parse_args()
    if not 1 <= args.port <= 65535:
        p.error("Port must be between 1 and 65535")
    try:
        table = LocalTable(args.port, public_url=args.public_url, teammate=args.teammate,
                           record_db=args.record_db, revision=args.revision, model=args.model)
    except (ValueError, OSError, ImportError, argparse.ArgumentTypeError) as error:
        p.error(str(error))
    with table as server:
        url = args.public_url or f"http://127.0.0.1:{server.server_port}/"
        print(f"{server.teammate_display[0]} • Hanabi at {url} (Ctrl-C to stop)", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
