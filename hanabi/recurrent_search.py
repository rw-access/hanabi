"""Finite-deck lookahead with a reconstructed recurrent partner's observation history."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
import io
import hashlib
import json
from pathlib import Path

import numpy as np

from .accelerated import AcceleratedPolicy, COLORS, card_features, move_id, observation
from .arena import MAX_TURNS
from .endgame import _world, possible_hands
from .evaluate import deal_seeds, paired_lift, write_report
from .game import Card, Game
from .pragmatic_belief import CARDS, PragmaticBelief, encode
from .recurrent_belief import RecurrentBelief
from .response_clues import _hash, _joint_worlds
from .response_recurrent import _base_decision, _chop_risks
from .response_saves import _ceilings

FORMAT = "hanabi-recurrent-belief-search-v1"


def _batch_predict(actor, obs, previous, *, value=False):
    """Evaluate independent hidden states with the same public actor weights."""
    own, clues = card_features(obs)
    n = len(obs)
    own, clues = own.astype(np.float32), clues.astype(np.float32)
    x = np.maximum(
        actor.linear(np.concatenate([obs, own.reshape(n, -1), clues.reshape(n, -1)], axis=1), "Dense_0"), 0
    )

    def gate(name):
        z = actor.linear(x, "GRUCell_0/i" + name) + actor.linear(previous, "GRUCell_0/h" + name)
        return 1 / (1 + np.exp(-np.clip(z, -80, 80)))

    keep = gate("z")
    hidden = keep * previous + (1 - keep) * np.tanh(
        actor.linear(x, "GRUCell_0/in") + gate("r") * actor.linear(previous, "GRUCell_0/hn")
    )
    context = np.maximum(actor.linear(np.concatenate([x, hidden], axis=1), "Dense_1"), 0)
    rows = np.concatenate(
        [
            np.concatenate([own, own, clues], axis=1),
            np.broadcast_to(actor.move_types, (n, *actor.move_types.shape)),
        ],
        axis=-1,
    )
    per = np.maximum(actor.linear(rows, "Dense_3") + actor.linear(context, "Dense_4")[:, None, :], 0)
    logits = actor.linear(context, "Dense_2") + actor.linear(per, "Dense_5")[:, :, 0]
    if value:
        return logits, hidden, actor.linear(context, "Dense_6")[:, 0]
    return logits, hidden


def _action(event):
    keys = ("type", "kind", "value") if event["type"] == "hint" else ("type", "index")
    return {key: event[key] for key in keys}


def _tokens(view):
    """Give each physical draw a stable token, labelling only publicly revealed departures."""
    slots = [list(range(0, 10, 2)), list(range(1, 10, 2))]
    issued = 10
    revealed = {}
    partner_witness = []
    for e in view["history"]:
        seat = e["player"]
        if seat != view["seat"]:
            partner_witness.append(tuple(slots[1 - seat]))
        if e["type"] != "hint":
            token = slots[seat].pop(e["index"])
            revealed[token] = Card(**e["card"])
            if issued < 50:
                slots[seat].append(issued)
                issued += 1
    return slots, issued, revealed, partner_witness


def _history_template(view, cards):
    slots, issued, revealed, witness = _tokens(view)
    seat = view["seat"]
    own_tokens = slots[seat]
    assignments = dict(revealed)
    assignments.update(zip(own_tokens, cards))
    assignments.update((i, Card(c["color"], c["rank"])) for i, c in zip(slots[1 - seat], view["partner"]))
    assignments.update(zip(range(issued, 50), reversed(cards[len(own_tokens) :])))
    game = Game.from_draw_order(
        [assignments[i].visible() for i in range(50)], empty_clues=view.get("empty_clues", False)
    )
    unknown = {token: i for i, token in enumerate(own_tokens)}
    history = []
    for e in view["history"]:
        if game.current != seat:
            other = game.view(game.current)
            obs = observation(other)
            known_legal = np.zeros(20, dtype=bool)
            for m in other["legal"]:
                known_legal[move_id(m)] = True
            original = witness[len(history)]
            replace = [(k, unknown[t]) for k, t in enumerate(original) if t in unknown]
            history.append((obs, known_legal, tuple(replace), move_id(e)))
        game.apply(_action(e))
    return history


def reconstruct(view, worlds, actor, temperature, history_strength):
    """Recover each hypothetical partner memory plus the likelihood of its observed actions.

    Holding the public history fixed, a partner's observation changes solely in the visible
    faces of cards that still occupy the actor's hand. All earlier departures are public.
    The mask for hints to those faces is recomputed for every hypothetical hand.
    """
    history = _history_template(view, worlds[0])
    n = len(worlds)
    state = np.zeros((n, actor.width), np.float32)
    logp = np.zeros(n)
    faces = np.zeros((n, len(view["hand"]), 5, 5), np.float32)
    for w, cards in enumerate(worlds):
        for i, c in enumerate(cards[: len(view["hand"])]):
            faces[w, i, COLORS.index(c.color), c.rank - 1] = 1
    # Before any still-concealed own card was visible, all partner memories and
    # action likelihoods are equal. Run that shared prefix only once.
    prefix = next((i for i, row in enumerate(history) if row[2]), len(history))
    for obs, _, _, _ in history[:prefix]:
        _, state[0] = actor.predict(obs, state[0])
    state[:] = state[0]
    for obs, mask, substitute, choice in history[prefix:]:
        batch = np.repeat(obs[None], n, axis=0)
        hands = batch[:, :125].reshape(n, 5, 5, 5)
        legal = np.repeat(mask[None], n, axis=0)
        for slot, idx in substitute:
            hands[:, slot] = faces[:, idx]
        if obs[192] and not view.get("empty_clues"):
            legal[:, 10:15] = hands.sum(axis=(1, 3)) > 0
            legal[:, 15:20] = hands.sum(axis=(1, 2)) > 0
        logits, state = _batch_predict(actor, batch, state)
        if history_strength and substitute:
            logits = np.where(legal, logits / temperature, -np.inf)
            logits -= logits.max(axis=1, keepdims=True)
            p = np.exp(logits)
            # A robust observation model permits earlier deviations from the frozen actor.
            chance = 0.97 * p[:, choice] / p.sum(1) + 0.03 / legal.sum(1)
            logp += np.log(chance)
    logp *= history_strength
    w = np.exp(logp - logp.max())
    return state, w / w.sum()


def _options(view, ref, logits, encoded, q, n):
    legal = sorted(view["legal"], key=lambda m: (-logits[move_id(m)], move_id(m)))
    chosen = [ref]

    def add(m):
        if m is not None and m not in chosen:
            chosen.append(m)

    play = (q * encoded[:, :, 2]).sum(1)
    best_play = int(np.argmax(play))
    if play[best_play] >= (0.99 if view["lives"] == 1 else 0.40):
        add(dict(type="play", index=best_play))
    if ref["type"] == "discard":
        loss = (q * encoded[:, :, 4]).sum(1)
        dead = (q * encoded[:, :, 3]).sum(1)
        best = int(np.argmin(loss - 0.30 * dead))
        add(dict(type="discard", index=best))
    for k in ("hint", "play", "discard"):
        m = next((a for a in legal if a["type"] == k and a != ref), None)
        if m and (k != "play" or play[m["index"]] >= (0.98 if view["lives"] == 1 else 0.20)):
            add(m)
    for m in legal:
        if m["type"] != "play" or play[m["index"]] >= (0.98 if view["lives"] == 1 else 0.20):
            add(m)
    return chosen[:n]


def _continuations(view, worlds, moves, actor, own_state, partner_states):
    games = []
    states = []
    for j, draw in enumerate(worlds):
        for m in moves:
            g = _world(view, draw)
            h = [own_state, partner_states[j]] if view["seat"] == 0 else [partner_states[j], own_state]
            g.apply(m)
            games.append(g)
            states.append(h)
    steps = len(games)
    while True:
        active = [i for i, g in enumerate(games) if not g.over]
        if not active:
            break
        views = [games[i].view(games[i].current) for i in active]
        obs = np.stack([observation(v) for v in views])
        logits, next_hidden = _batch_predict(
            actor, obs, np.stack([states[i][games[i].current] for i in active])
        )
        for j, (i, v) in enumerate(zip(active, views)):
            g = games[i]
            if g.turn >= MAX_TURNS:
                raise RuntimeError("Lookahead exceeded turn bound")
            states[i][g.current] = next_hidden[j]
            action = max(sorted(v["legal"], key=move_id), key=lambda m: logits[j, move_id(m)])
            g.apply(action)
        steps += len(active)
    scores = np.asarray([g.score for g in games], dtype=np.float32).reshape(len(worlds), len(moves))
    return scores, steps


def _early_candidates(view, natural, logits, encoded, q, *, expanded=False):
    """Test actual risk to the first two unmarked partner cards and the actor's intended discard."""
    marked, risk, exposed = _chop_risks(view, observation(view))
    if expanded:
        exposed = [i for i, seen in enumerate(marked[: len(view["partner"])]) if not seen][:3]
    endangered = [view["partner"][i] for i in exposed if risk[i]]
    if natural["type"] == "hint":
        endangered = [c for c in endangered if c[natural["kind"]] != natural["value"]]
    loss = (q * encoded[:, :, 4]).sum(1)
    own = natural["type"] == "discard" and loss[natural["index"]] > 0.18
    if not endangered and not own:
        return []
    candidates = [natural]
    for m in sorted(view["legal"], key=lambda m: logits[move_id(m)], reverse=True):
        if m == natural:
            continue
        if m["type"] == "hint":
            if any(c[m["kind"]] == m["value"] for c in endangered) or (own and len(candidates) < 3):
                candidates.append(m)
        elif m["type"] == "discard" and own and loss[m["index"]] + 0.04 < loss[natural["index"]]:
            candidates.append(m)
        elif m["type"] == "play" and (q[m["index"]] * encoded[m["index"], :, 2]).sum() >= 0.995:
            candidates.append(m)
    return candidates if len(candidates) > 1 else []


def _prefix_risks(view, worlds, moves, actor, state, partner_states, horizon):
    """Roll out a cheap common prefix and measure actual irrecoverable height in each synthetic world."""
    games, memories = [], []
    ceiling = sum(_ceilings(view)[1].values())
    for i, draw in enumerate(worlds):
        for move in moves:
            g = _world(view, draw)
            g.apply(move)
            games.append(g)
            memories.append([state, partner_states[i]] if view["seat"] == 0 else [partner_states[i], state])
    steps = len(games)
    for _ in range(1, horizon):
        active = [i for i, g in enumerate(games) if not g.over]
        if not active:
            break
        views = [games[i].view(games[i].current) for i in active]
        before = np.stack([memories[i][games[i].current] for i in active])
        logits, hidden = _batch_predict(actor, np.stack([observation(v) for v in views]), before)
        for j, (i, v) in enumerate(zip(active, views)):
            game = games[i]
            memories[i][game.current] = hidden[j]
            move = max(sorted(v["legal"], key=move_id), key=lambda m: logits[j, move_id(m)])
            game.apply(move)
        steps += len(active)
    lost = [
        ceiling if g.end == "fuse" else ceiling - sum(_ceilings(g.view(g.current))[1].values()) for g in games
    ]
    return np.asarray(lost).reshape(len(worlds), len(moves)), steps


class RecurrentSearch:
    def __init__(self, actor, belief, cfg, posterior=None):
        self.posterior = posterior
        self.actor, self.belief, self.cfg = actor, belief, cfg
        self.cost = Counter()
        if not (
            0 < cfg["worlds"] <= 128
            and 1 <= cfg["actions"] <= 20
            and 0 <= cfg["remaining"] <= 40
            and cfg["temperature"] > 0
            and cfg["history_strength"] >= 0
            and cfg["proposal"] in ("literal", "belief", "recurrent")
            and (cfg["proposal"] != "recurrent" or posterior is not None)
            and cfg["margin"] >= 0
            and cfg["stderr"] >= 0
            and 2 <= cfg.get("early_depth", 2) <= 8
            and 0 <= cfg.get("cap_worlds", 0) <= 128
        ):
            raise ValueError("Invalid recurrent search configuration")

    @classmethod
    def load(cls, path, **overrides):
        with np.load(path, allow_pickle=False) as z:
            if z["format"].item() != FORMAT:
                raise ValueError("Wrong recurrent search format")
            with np.load(io.BytesIO(z["actor"].tobytes()), allow_pickle=False) as a:
                actor = AcceleratedPolicy(dict(a))
            belief = PragmaticBelief.load(io.BytesIO(z["prior"].tobytes()))
            cfg = json.loads(z["config"].item())
            cfg.update(overrides)
            posterior = (
                RecurrentBelief.load(io.BytesIO(z["posterior"].tobytes())) if "posterior" in z else None
            )
            return cls(actor, belief, cfg, posterior)

    def initial_state(self):
        return self.actor.initial_state()

    def step(self, view, previous):
        natural, state, _, logits = _base_decision(self.actor, view, previous)
        return self.search(view, natural, logits, state), state

    def search(self, view, natural, logits, state):
        cfg = self.cfg
        early = view["remaining"] > cfg["remaining"]
        if early and (
            view["remaining"] > cfg.get("protect_until", 0)
            or (natural["type"] != "discard" and view["clues"] == 0)
        ):
            return natural
        encoded, p = encode(view)
        q = self.belief.predict(encoded, p) if cfg["proposal"] != "literal" else p
        if cfg["proposal"] == "recurrent":
            q = self.posterior.predict(encoded, p, q, observation(view), state, logits)
        early_moves = (
            _early_candidates(view, natural, logits, encoded, q, expanded=cfg.get("expanded", False))
            if early
            else []
        )
        if early and not early_moves:
            return natural
        worlds = None
        exact = cfg.get("enumerate", 0)
        if exact and view["remaining"] <= 1:
            feasible = possible_hands(view)
            if len(feasible) <= exact:
                worlds = feasible
        if worlds is None:
            worlds = _joint_worlds(view, p, q, cfg["worlds"])
            physical = np.ones(len(worlds))
        else:
            indices = {card: i for i, card in enumerate(CARDS)}
            ratios = np.divide(q, p, out=np.ones_like(p, dtype=np.float64), where=p > 0)
            physical = np.asarray(
                [
                    np.prod([ratios[i, indices[c.color, c.rank]] for i, c in enumerate(world[: len(p)])])
                    for world in worlds
                ]
            )
        partner, w = reconstruct(view, worlds, self.actor, cfg["temperature"], cfg["history_strength"])
        w *= physical
        w /= w.sum()
        prefix_small = prefix_mean = prefix_se = None
        if early:
            horizon = cfg.get("early_depth", 2)
            self.cost.update(early_probes=1)
            risk, probe_cost = _prefix_risks(
                view, worlds, early_moves[:1], self.actor, state, partner, horizon
            )
            self.cost.update(simulated_actions=probe_cost)
            reference = float(w @ risk[:, 0])
            if reference < cfg.get("early_minimum", 0.20):
                return natural
            base_world_loss = risk[:, 0].copy()
            risk, probe_cost = _prefix_risks(
                view, worlds, early_moves[1:], self.actor, state, partner, horizon
            )
            self.cost.update(simulated_actions=probe_cost)
            expected = w @ risk
            best = [
                i
                for i in np.argsort(expected, kind="stable")
                if expected[i] + cfg.get("early_minimum", 0.20) <= reference
            ]
            if not best:
                return natural
            moves = [natural] + [early_moves[i + 1] for i in best[:2]]
            extra = cfg.get("cap_worlds", 0) - len(worlds)
            if extra > 0:
                # The sampler is prefix-stable. Estimate the early ceiling gain on a larger
                # sample; use full terminal returns only for the residual on the first worlds.
                all_draws = _joint_worlds(view, p, q, len(worlds) + extra)
                recovered, mix = reconstruct(
                    view, all_draws, self.actor, cfg["temperature"], cfg["history_strength"]
                )
                extra_loss, spent = _prefix_risks(
                    view,
                    all_draws[len(worlds) :],
                    moves,
                    self.actor,
                    state,
                    recovered[len(worlds) :],
                    horizon,
                )
                prefix_small = np.column_stack(
                    [np.zeros(len(worlds)), *(base_world_loss - risk[:, i] for i in best[:2])]
                )
                extra_gain = extra_loss[:, :1] - extra_loss
                both = np.vstack([prefix_small, extra_gain])
                prefix_mean = mix @ both
                prefix_se = np.sqrt((mix @ ((both - prefix_mean) ** 2)) * np.sum(mix * mix))
                self.cost.update(control_actions=spent, simulated_actions=spent)
            self.cost.update(early_searches=1)
        elif view["final_turns"] == 1 or (exact and view["final_turns"] == 2):
            moves = [natural, *[m for m in view["legal"] if m != natural]]
        else:
            moves = _options(view, natural, logits, encoded, q, cfg["actions"])
        if view["final_turns"] == 1:
            scores = np.full((len(worlds), len(moves)), view["score"], dtype=np.float32)
            for j, m in enumerate(moves):
                if m["type"] == "play":
                    for i, world in enumerate(worlds):
                        card = world[m["index"]]
                        if card.rank == view["fireworks"][card.color] + 1:
                            scores[i, j] += 1
                        elif view["lives"] == 1:
                            scores[i, j] = 0
            steps = len(worlds) * len(moves)
        else:
            scores, steps = _continuations(view, worlds, moves, self.actor, state, partner)
        delta = scores - scores[:, :1]
        if prefix_small is not None:
            delta = delta - prefix_small
        mean = w @ delta
        ess = 1 / np.sum(w**2)
        se = np.sqrt((w @ ((delta - mean) ** 2)) / max(1.0, ess - 1))
        if prefix_mean is not None:
            mean += prefix_mean
            se = np.sqrt(se**2 + prefix_se**2)
        se_multiplier = max(cfg["stderr"], 0.9) if early else cfg["stderr"]
        value = mean - se_multiplier * se
        selected = int(np.argmax(value))
        self.cost.update(roots=1, simulated_actions=steps, effective_worlds=float(ess))
        threshold = max(cfg["margin"], 0.20) if early else cfg["margin"]
        chosen = moves[selected] if value[selected] > threshold else natural
        if early and chosen != natural:
            self.cost.update(early_overrides=1)
        return chosen


def package(actor, prior, output, posterior=None, **cfg):
    extra = {}
    if posterior is not None:
        cfg["posterior_sha256"] = _hash(posterior)
        extra["posterior"] = np.frombuffer(Path(posterior).read_bytes(), np.uint8)
    cfg.update(actor_sha256=_hash(actor), prior_sha256=_hash(prior))
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as f:
        np.savez_compressed(
            f,
            format=FORMAT,
            config=json.dumps(cfg),
            actor=np.frombuffer(Path(actor).read_bytes(), np.uint8),
            prior=np.frombuffer(Path(prior).read_bytes(), np.uint8),
            **extra,
        )


_POLICIES = None


def load_policy(path):
    from .recurrent_saves import RecurrentSaves, FORMAT as SAVES_FORMAT
    from .recurrent_reply import FastProtection, POLICY as REPLY_FORMAT
    from .recurrent_light import LightProtection, FORMAT as LIGHT_FORMAT

    with np.load(path, allow_pickle=False) as z:
        kind = z["format"].item()
    return {
        FORMAT: RecurrentSearch,
        SAVES_FORMAT: RecurrentSaves,
        REPLY_FORMAT: FastProtection,
        LIGHT_FORMAT: LightProtection,
    }[kind].load(path)


def _init(paths):
    global _POLICIES
    _POLICIES = {name: load_policy(path) for name, path in paths.items()}


def rebase(source, output, actor=None, posterior=None):
    """Freeze a transfer with the original outcome weights and an explicit record of replaced inputs."""
    if actor is None and posterior is None:
        raise ValueError("Specify an actor or posterior to replace")
    new_actor = Path(actor).read_bytes() if actor else None
    new_prior = Path(posterior).read_bytes() if posterior else None

    def change(data):
        with np.load(io.BytesIO(data), allow_pickle=False) as z:
            arrays = dict(z)
        cfg = json.loads(arrays["config"].item())
        cfg["transfer_from_sha256"] = hashlib.sha256(data).hexdigest()
        cfg.setdefault("fit_actor_sha256", cfg["actor_sha256"])
        if arrays["format"].item() == FORMAT:
            if new_actor is not None:
                with np.load(io.BytesIO(new_actor), allow_pickle=False) as a:
                    updated = AcceleratedPolicy(dict(a))
                with np.load(io.BytesIO(arrays["actor"].tobytes()), allow_pickle=False) as a:
                    old = AcceleratedPolicy(dict(a))
                if updated.width != old.width:
                    raise ValueError("A transferred recurrent actor must retain its width")
                arrays["actor"] = np.frombuffer(new_actor, np.uint8)
                cfg["actor_sha256"] = hashlib.sha256(new_actor).hexdigest()
            if new_prior is not None:
                RecurrentBelief.load(io.BytesIO(new_prior))
                arrays["posterior"] = np.frombuffer(new_prior, np.uint8)
                cfg["posterior_sha256"] = hashlib.sha256(new_prior).hexdigest()
        else:
            if "base" not in arrays:
                raise ValueError("Unsupported recurrent search family")
            embedded, inner = change(arrays["base"].tobytes())
            arrays["base"] = np.frombuffer(embedded, np.uint8)
            cfg["base_sha256"] = hashlib.sha256(embedded).hexdigest()
            cfg["actor_sha256"] = inner["actor_sha256"]
        arrays["config"] = json.dumps(cfg)
        buffer = io.BytesIO()
        np.savez_compressed(buffer, **arrays)
        return buffer.getvalue(), cfg

    result, _ = change(Path(source).read_bytes())
    with Path(output).open("xb") as f:
        f.write(result)


def _eval(job):
    i, seed, trace = job
    deck, _ = deal_seeds("validation", seed, i)
    row = dict(index=i, deck=deck)
    actor = next(iter(_POLICIES.values())).actor
    for name, model in (("original", None), *_POLICIES.items()):
        g = Game(deck)
        states = [actor.initial_state(), actor.initial_state()]
        changed = Counter()
        tape = None
        if name == trace:
            draw = g.initial_draw_order()
            order = draw[:10:2] + draw[1:10:2] + draw[10:]
            tape = dict(
                deck=[(COLORS.index(c["color"]), c["rank"] - 1) for c in order], moves=[], masks=[], scores=[]
            )
        if model:
            model.cost.clear()
        while not g.over:
            s = g.current
            v = g.view(s)
            ref, states[s], _, logits = _base_decision(actor, v, states[s])
            out = model.search(v, ref, logits, states[s]) if model else ref
            if out != ref:
                changed[ref["type"] + "-to-" + out["type"]] += 1
            if tape is not None:
                tape["moves"].append(move_id(out))
                tape["masks"].append(sum(1 << move_id(a) for a in v["legal"]))
            g.apply(out)
            if tape is not None:
                tape["scores"].append(g.score)
        if tape is not None:
            row["_trace"] = tape
        row[name] = dict(
            score=g.score, end=g.end, changes=dict(changed), cost=dict(model.cost) if model else {}
        )
    return row


def compare(paths, output, seed, deals, workers, trace=None):
    if trace is not None and trace not in ("original", *paths):
        raise ValueError("Unknown trace policy")
    if len({_hash_model_actor(p) for p in paths.values()}) != 1:
        raise ValueError("Use candidates sharing a base actor")
    _init(paths)
    rows = []
    with (
        ProcessPoolExecutor(workers, initializer=_init, initargs=(paths,))
        if workers > 1
        else nullcontext() as pool
    ):
        for row in (pool.map if pool else map)(_eval, ((i, seed, trace) for i in range(deals))):
            rows.append(row)
            if len(rows) % 16 == 0:
                print("Validated deals", len(rows), flush=True)
    summary = {}
    for n in ("original", *paths):
        scores = [r[n]["score"] for r in rows]
        changes = Counter()
        cost = Counter()
        for r in rows:
            changes.update(r[n]["changes"])
            cost.update(r[n]["cost"])
        summary[n] = dict(
            score=float(np.mean(scores)),
            perfect=scores.count(25),
            fuse=sum(r[n]["end"] == "fuse" for r in rows),
            vs_original=paired_lift(
                [r[n]["score"] - r["original"]["score"] for r in rows], f"recurrent-search:{n}"
            ),
            changes=dict(changes),
            cost=dict(cost),
        )
    replay = None
    if trace:
        tapes = [r.pop("_trace") for r in rows]
        lengths = np.asarray([len(t["moves"]) for t in tapes], np.int32)
        shape = (len(rows), int(lengths.max()))
        moves = np.full(shape, 20, np.uint8)
        masks = np.zeros(shape, np.uint32)
        scores = np.zeros(shape, np.int8)
        for i, (t, n) in enumerate(zip(tapes, lengths)):
            moves[i, :n], masks[i, :n], scores[i, :n] = t["moves"], t["masks"], t["scores"]
        path = Path(output).with_suffix(".trace.npz")
        np.savez_compressed(
            path,
            decks=np.asarray([t["deck"] for t in tapes], np.int8),
            moves=moves,
            masks=masks,
            scores=scores,
            lengths=lengths,
        )
        replay = dict(policy=trace, sha256=_hash(path), moves=int(lengths.sum()))
    write_report(
        dict(
            replay=replay,
            source_sha256=_hash(__file__),
            models={n: _hash(p) for n, p in paths.items()},
            seed=seed,
            split="validation",
            strict_clues=True,
            deals=deals,
            summary=summary,
            rows=rows,
        ),
        output,
    )
    print(json.dumps(summary), flush=True)


def _hash_model_actor(path):
    with np.load(path, allow_pickle=False) as z:
        return json.loads(z["config"].item())["actor_sha256"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cmd = parser.add_subparsers(dest="cmd", required=True)
    xf = cmd.add_parser("transfer")
    xf.add_argument("--source", required=True)
    xf.add_argument("--output", required=True)
    xf.add_argument("--actor")
    xf.add_argument("--posterior")
    tr = cmd.add_parser("build")
    for name in ("actor", "prior"):
        tr.add_argument("--" + name, required=True)
    for name, val in (("worlds", 8), ("actions", 4), ("remaining", 4)):
        tr.add_argument("--" + name, type=int, default=val)
    for name, val in (("temperature", 1.25), ("history-strength", 0.35), ("margin", 0.12), ("stderr", 0.65)):
        tr.add_argument("--" + name, type=float, default=val)
    tr.add_argument("--proposal", choices=("belief", "literal", "recurrent"), default="literal")
    tr.add_argument("--posterior")
    tr.add_argument("--expanded", action="store_true")
    tr.add_argument("--early-depth", type=int, default=2)
    tr.add_argument("--cap-worlds", type=int, default=0)
    tr.add_argument(
        "--protect-until",
        type=int,
        default=0,
        help="Last-copy lookahead when this many or fewer cards remain",
    )
    tr.add_argument(
        "--early-minimum",
        type=float,
        default=0.20,
        help="Minimum expected irreversible loss avoided before full lookahead",
    )
    tr.add_argument(
        "--enumerate", type=int, default=0, help="Enumerate up to this many physical endgame orderings"
    )
    ev = cmd.add_parser("compare")
    ev.add_argument("--candidate", action="append", required=True)
    ev.add_argument("--trace")
    ev.add_argument("--seed", type=int, required=True)
    ev.add_argument("--deals", type=int, required=True)
    ev.add_argument("--workers", type=int, default=1)
    for p in (tr, ev):
        p.add_argument("--output", required=True)
    args = vars(parser.parse_args())
    command = args.pop("cmd")
    if command == "transfer":
        return rebase(**args)
    if command == "build":
        package(**args)
    else:
        compare(dict(c.split("=", 1) for c in args.pop("candidate")), **args)


if __name__ == "__main__":
    main()
