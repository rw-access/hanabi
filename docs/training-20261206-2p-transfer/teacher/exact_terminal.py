"""Test exact, self-consistent search on the final two turns of a two-player game."""

import argparse
from collections import Counter
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from time import monotonic

import numpy as np

from hanabi.accelerated import COLORS, move_id, observation
from hanabi.arena import MAX_TURNS
from hanabi.endgame import _world, possible_hands
from hanabi.evaluate import deal_seeds, paired_lift, write_report
from hanabi.game import Game
from hanabi.pragmatic_belief import CARDS, encode
from hanabi.recurrent_search import RecurrentSearch, _batch_predict, reconstruct
from hanabi.response_recurrent import _base_decision
from hanabi.response_saves import _ceilings


ROOT = Path(__file__).resolve().parents[3]
RELEASE = ROOT / "docs/training-20261205-evening/clues/prefix-search.npz"
CARD_IDS = {identity: i for i, identity in enumerate(CARDS)}


class ExactTerminal:
    """Replace only the deck-empty suffix of the released search policy."""

    def __init__(self, base):
        self.base = base
        self.actor = base.actor
        self.cost = Counter()

    def distribution(self, view, state, logits, hands):
        x, prior = encode(view)
        fallback = self.base.belief.predict(x, prior)
        posterior = self.base.posterior.predict(x, prior, fallback, observation(view), state, logits)
        ids = np.asarray([[CARD_IDS[c.color, c.rank] for c in hand] for hand in hands])
        slots = np.arange(len(view["hand"]))
        # Every legal complete ordering has equal literal multiplicity. Reweight
        # by the same slot likelihood factors used by the released sampler.
        log_factor = np.log(np.maximum(posterior[slots, ids], 1e-30)) - np.log(prior[slots, ids])
        log_weight = log_factor.sum(axis=1)
        mass = np.exp(log_weight - log_weight.max())
        return mass / mass.sum()

    def final(self, view, natural, logits, state):
        hands = possible_hands(view)
        board = view["fireworks"]
        can_play = np.asarray([[board[c.color] + 1 == c.rank for c in hand] for hand in hands])
        self.cost.update(final_queries=1, final_hand_worlds=len(hands))
        if can_play.any():
            if np.all(can_play == can_play[:1]):
                probability = can_play[0].astype(np.float64)
            else:
                probability = self.distribution(view, state, logits, hands) @ can_play
            gain = probability if view["lives"] > 1 else probability * (view["score"] + 1) - view["score"]
        else:
            gain = np.zeros(len(view["hand"])) if view["lives"] > 1 else np.full(len(view["hand"]), -view["score"])
        moves = [natural, *[m for m in sorted(view["legal"], key=move_id) if m != natural]]
        values = [gain[m["index"]] if m["type"] == "play" else 0 for m in moves]
        best = int(np.argmax(values))
        return moves[best] if values[best] - values[0] > self.base.cfg["margin"] else natural

    def penultimate(self, view, natural, logits, state):
        hands = possible_hands(view)
        remaining = view["fireworks"]
        if not (
            any(c["rank"] == remaining[c["color"]] + 1 for c in view["partner"])
            or any(any(c.rank == remaining[c.color] + 1 for c in hand) for hand in hands)
        ):
            # Only two moves remain and neither hand can advance the board.
            if natural["type"] != "play" or view["lives"] > 1:
                return natural
        weights = self.distribution(view, state, logits, hands)
        partner, _ = reconstruct(view, hands, self.actor, self.base.cfg["temperature"], 0)
        moves = [natural, *[m for m in sorted(view["legal"], key=move_id) if m != natural]]
        scores = np.empty((len(hands), len(moves)))
        continuations = []
        for i, hand in enumerate(hands):
            for j, move in enumerate(moves):
                game = _world(view, hand)
                game.apply(move)
                if game.over:
                    scores[i, j] = game.score
                else:
                    continuations.append((i, j, game))
        if continuations:
            views = [game.view(game.current) for _, _, game in continuations]
            obs = np.asarray([observation(visible) for visible in views])
            previous = np.asarray([partner[i] for i, _, _ in continuations])
            values, next_states = _batch_predict(self.actor, obs, previous)
            for (i, j, game), visible, values_at_view, next_state in zip(
                continuations, views, values, next_states,
            ):
                ref = max(sorted(visible["legal"], key=move_id), key=lambda m: values_at_view[move_id(m)])
                game.apply(self.final(visible, ref, values_at_view, next_state))
                scores[i, j] = game.score
        self.cost.update(penultimate_queries=1, simulated_actions=scores.size + len(continuations))
        expected = weights @ scores
        best = int(np.argmax(expected))
        return moves[best] if expected[best] - expected[0] > self.base.cfg["margin"] else natural

    def search(self, view, natural, logits, state):
        if view["final_turns"] == 2:
            return self.penultimate(view, natural, logits, state)
        return self.final(view, natural, logits, state)


def step(policy, actor, game, states, tape):
    if game.turn >= MAX_TURNS:
        raise RuntimeError("Game exceeded the turn bound")
    seat = game.current
    view = game.view(seat)
    natural, states[seat], _, logits = _base_decision(actor, view, states[seat])
    choice = policy.search(view, natural, logits, states[seat])
    tape["moves"].append(move_id(choice))
    tape["masks"].append(sum(1 << move_id(move) for move in view["legal"]))
    game.apply(choice)
    tape["scores"].append(game.score)


def result(game, tape, cost, seconds):
    view = game.view(game.current)
    ceiling = sum(_ceilings(view)[1].values())
    stack = sum(game.fireworks.values())
    return dict(
        score=game.score,
        end=game.end,
        blocked=25 - ceiling,
        reachable=ceiling - stack,
        fuse_loss=stack - game.score,
        moves=tape["moves"],
        masks=tape["masks"],
        scores=tape["scores"],
        cost=dict(cost),
        seconds=seconds,
    )


def play(base, challenger, deck):
    game = Game(deck, empty_clues=False)
    draw_order = game.initial_draw_order()
    seat_order = draw_order[:10:2] + draw_order[1:10:2] + draw_order[10:]
    states = [base.actor.initial_state(), base.actor.initial_state()]
    tape = {"moves": [], "masks": [], "scores": []}
    base.cost.clear()
    begin = monotonic()
    while not game.over and game.final_turns is None:
        step(base, base.actor, game, states, tape)
    prefix_seconds = monotonic() - begin
    prefix_cost = dict(base.cost)
    outputs = dict(deck=[(COLORS.index(card["color"]), card["rank"] - 1) for card in seat_order])
    for label, policy in (("released", base), ("exact_terminal", challenger)):
        branch = deepcopy(game)
        carry = states.copy()
        branch_tape = {key: value.copy() for key, value in tape.items()}
        policy.cost.clear()
        begin = monotonic()
        while not branch.over:
            step(policy, base.actor, branch, carry, branch_tape)
        outputs[label] = result(branch, branch_tape, policy.cost, monotonic() - begin)
    outputs.update(prefix_cost=prefix_cost, prefix_seconds=prefix_seconds, prefix_turns=game.turn)
    return outputs


def summarize(rows, label):
    games = [row[label] for row in rows]
    score = [g["score"] for g in games]
    cost = Counter()
    for g in games:
        cost.update(g["cost"])
    return dict(
        score=float(np.mean(score)), perfect=score.count(25), fuse_outs=sum(g["end"] == "fuse" for g in games),
        blocked=sum(g["blocked"] for g in games), reachable=sum(g["reachable"] for g in games),
        fuse_loss=sum(g["fuse_loss"] for g in games),
        p50_suffix_seconds=float(np.median([g["seconds"] for g in games])),
        p95_suffix_seconds=float(np.percentile([g["seconds"] for g in games], 95)),
        suffix_cost=dict(cost),
    )


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def archive_trace(rows, label, output):
    games = [row[label] for row in rows]
    shape = (len(games), max(len(g["moves"]) for g in games))
    moves = np.full(shape, 20, np.uint8)
    masks = np.zeros(shape, np.uint32)
    scores = np.zeros(shape, np.int8)
    lengths = np.asarray([len(g["moves"]) for g in games], dtype=np.int32)
    for i, (game, length) in enumerate(zip(games, lengths)):
        moves[i, :length] = game["moves"]
        masks[i, :length] = game["masks"]
        scores[i, :length] = game["scores"]
    with output.open("xb") as file:
        np.savez_compressed(
            file, decks=np.asarray([r["deck"] for r in rows], dtype=np.int8),
            moves=moves, masks=masks, scores=scores, lengths=lengths,
        )
    return {"sha256": fingerprint(output), "turns": int(lengths.sum())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--deals", required=True, type=int)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    args = parser.parse_args()
    if args.deals < 1:
        parser.error("Use at least one matched deal")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = args.output.with_suffix(".progress.jsonl")
    metadata = dict(
        split=args.split, seed=args.seed, deals=args.deals, rules="touch-required",
        source_sha256=fingerprint(Path(__file__)), release_sha256=fingerprint(RELEASE),
        release_bytes=RELEASE.stat().st_size, added_learned_weights=0,
    )
    rows = []
    if checkpoint.is_file():
        with checkpoint.open() as file:
            if json.loads(next(file)) != metadata:
                raise ValueError("The existing result has a different benchmark configuration")
            rows = [json.loads(line) for line in file]
    base = RecurrentSearch.load(RELEASE)
    challenger = ExactTerminal(base)
    with checkpoint.open("a", buffering=1) as file:
        if checkpoint.stat().st_size == 0:
            print(json.dumps(metadata), file=file)
        for index in range(len(rows), args.deals):
            deck, _ = deal_seeds(args.split, args.seed, index)
            row = play(base, challenger, deck)
            rows.append(row)
            print(json.dumps(row, separators=(",", ":")), file=file)
            if (index + 1) % 8 == 0 or index + 1 == args.deals:
                prefix = sum(r["released"]["score"] for r in rows)
                changed = sum(r["exact_terminal"]["score"] for r in rows)
                print(f"{index + 1} / {args.deals} deals. Scores {prefix / len(rows):.4f}, {changed / len(rows):.4f}",
                      flush=True)
    report = dict(metadata)
    report["policies"] = {label: summarize(rows, label) for label in ("released", "exact_terminal")}
    difference = [r["exact_terminal"]["score"] - r["released"]["score"] for r in rows]
    report["paired_lift"] = paired_lift(difference, f"terminal:{args.split}:{args.seed}")
    report["changed_games"] = sum(r["released"]["moves"] != r["exact_terminal"]["moves"] for r in rows)
    report["score_outcomes"] = dict(Counter(difference))
    report["p50_shared_prefix_seconds"] = float(np.median([r["prefix_seconds"] for r in rows]))
    report["tape"] = archive_trace(rows, "exact_terminal", args.output.with_suffix(".trace.npz"))
    write_report(report, args.output)
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
