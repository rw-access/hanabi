"""Evaluate the original HLE SimpleAgent and frozen local policies on shared external decks."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
from hanabi_learning_environment import pyhanabi, rl_env
from hanabi_learning_environment.agents import simple_agent

from hanabi.accelerated import AcceleratedPolicy
from hanabi.bots import choose
from hanabi.game import Game
from hanabi.team_curriculum import CurriculumPolicy

HLE_COMMIT = "54e79594f4b6fb40ebb3004289c6db0e34a8b5fb"
COLOR = {"R":"red", "Y":"yellow", "G":"green", "W":"white", "B":"blue"}
DOMAIN = "hanabi-independent-hle-simple-20261205-v1"
MODEL_ROOT = Path(__file__).resolve().parents[1]
MODELS = {"curriculum": MODEL_ROOT / "mixed/curriculum.npz",
          "recurrent": MODEL_ROOT / "models/recurrent.npz"}
NAMES = ("simple", "lantern", "curriculum", "recurrent")
TEAMS = [(name, name) for name in NAMES] + [
    pair for name in NAMES[1:] for pair in (("simple",name),(name,"simple"))]


def sha(data):
    return hashlib.sha256(data).hexdigest()


def check(condition, message):
    if not condition:
        raise ValueError(message)


def draw_chance(state):
    while not state.is_terminal() and state.cur_player() == pyhanabi.CHANCE_PLAYER_ID:
        state.deal_random_card()


def new_hle(seed):
    env = rl_env.HanabiEnv({"players":2, "colors":5, "ranks":5, "hand_size":5,
                            "observation_type":1, "random_start_player":"false", "seed":seed})
    env.state = env.game.new_initial_state()
    draw_chance(env.state)
    return env


def public_card(card):
    return {"color":COLOR[card["color"]], "rank":card["rank"]+1}


def draw_order(seed):
    # Harness-only deck recovery. Discarding draws every card without exhausting the fuses.
    # HLE initially deals each seat its full hand. Game.from_draw_order alternates initial seats.
    env = new_hle(seed)
    state = env.state
    hands = state.player_hands()
    deck = [public_card(card.to_dict()) for both in zip(*hands) for card in both]
    while state.deck_size():
        actor = state.cur_player()
        discard = state.information_tokens() < 8
        if discard:
            action = pyhanabi.HanabiMove.get_discard_move(0)
        else:
            rank = state.player_hands()[1-actor][0].rank()
            action = pyhanabi.HanabiMove.get_reveal_rank_move(1, rank)
        state.apply_move(action)
        draw_chance(state)
        if discard:
            deck.append(public_card(state.player_hands()[actor][-1].to_dict()))
    check(len(deck)==50, "Incomplete audit deck")
    return deck


def translate(move):
    kind = move["action_type"]
    if kind in ("PLAY","DISCARD"):
        return {"type":kind.lower(), "index":move["card_index"]}
    check(move["target_offset"]==1, "Invalid two-seat clue target")
    if kind=="REVEAL_COLOR":
        return {"type":"hint", "kind":"color", "value":COLOR[move["color"]]}
    check(kind=="REVEAL_RANK", "Unsupported action")
    return {"type":"hint", "kind":"rank", "value":move["rank"]+1}


def key(move):
    return tuple(sorted(move.items()))


@lru_cache(maxsize=1)
def policies():
    return {"simple":simple_agent.SimpleAgent({"information_tokens":8}),
            "curriculum":CurriculumPolicy.load(MODELS["curriculum"]),
            "recurrent":AcceleratedPolicy.load(MODELS["recurrent"])}


def play(seed, deck, team):
    env = new_hle(seed)
    native = Game.from_draw_order(deck)
    actors = policies()
    hidden = [actors["recurrent"].initial_state() for _ in range(2)]
    kinds = Counter()
    diagnostic = Counter()
    while not native.over:
        player = native.current
        state = env.state
        check(state.cur_player()==player, "Acting seats disagree")
        h = state.observation(player)
        obs = env._extract_dict_from_backend(player,h)
        v = native.view(player)
        check(obs["current_player_offset"]==0 and obs["num_players"]==2, "Invalid observing seat")
        check(all(c=={"color":None,"rank":-1} for c in obs["observed_hands"][0]), "Owner identity exposed")
        check([public_card(c) for c in obs["observed_hands"][1]] ==
              [{k:c[k] for k in ("color","rank")} for c in v["partner"]], "Different partner hands")
        check(v["lives"]==obs["life_tokens"] and v["clues"]==obs["information_tokens"] and
              v["remaining"]==obs["deck_size"], "Board counters differ")
        check(v["fireworks"]=={COLOR[k]:n for k,n in obs["fireworks"].items()}, "Stacks differ")
        check(v["discard"]==[public_card(c) for c in obs["discard_pile"]], "Discard piles differ")
        for hs, ns in zip(h.card_knowledge(),(v["hand"],[c["knowledge"] for c in v["partner"]])):
            check(len(hs)==len(ns), "Different hand lengths")
            for hk,nk in zip(hs,ns):
                check(set(nk["colors"])=={COLOR[c] for j,c in enumerate(pyhanabi.COLOR_CHAR) if hk.color_plausible(j)}
                      and set(nk["ranks"])=={j+1 for j in range(5) if hk.rank_plausible(j)}, "Clue knowledge differs")
        legal = {key(translate(m)):m for m in obs["legal_moves"]}
        check(set(legal)=={key(m) for m in v["legal"]}, "Legal actions differ")
        name = team[player]
        if name=="simple":
            move = translate(actors[name].act(obs))
        elif name=="recurrent":
            move,hidden[player] = actors[name].step(v,hidden[player])
        elif name=="curriculum":
            move = actors[name].choose(v)
        else:
            move = choose(v,"lantern")
        check(key(move) in legal, "Policy returned illegal move")
        before_lives = native.lives
        play_tags = []
        if name=="simple" and move["type"]=="play":
            idx = move["index"]
            marked = [i for i, card in enumerate(obs["card_knowledge"][0])
                      if card["rank"] is not None or card["color"] is not None]
            if marked:
                check(idx==marked[0], "SimpleAgent changed its marked-card rule")
                play_tags.append("marked")
                previous = v["history"][-1] if v["history"] else {}
                if idx in previous.get("matched", []):
                    play_tags.append("touched_by_last_clue")
                    if len(previous["matched"])>1:
                        play_tags.append("touched_by_multi_card_last_clue")
                else:
                    play_tags.append("marked_before_last_turn")
            else:
                check(idx==0 and obs["information_tokens"]==8, "SimpleAgent changed its fallback play")
                play_tags.append("unmarked_full_tokens")
        state.apply_move(env._build_move(legal[key(move)]))
        draw_chance(state)
        native.apply(move)
        kinds[move["type"]]+=1
        for tag in play_tags:
            diagnostic[tag+"_plays"] += 1
            if native.lives < before_lives:
                diagnostic[tag+"_misplays"] += 1
        if native.end=="fuse":
            diagnostic["third_misplay_by_"+name] += 1
        check(native.score==state.score() and native.over==state.is_terminal(), "Score or termination differs")
    return {"score":native.score, "end":native.end, "turns":native.turn, "actions":dict(kinds),
            "terminal_fireworks":sum(native.fireworks.values()), "diagnostics":dict(diagnostic)}


def one(index):
    seed = int.from_bytes(hashlib.sha256(f"{DOMAIN}/{index}".encode()).digest()[:4],"little") & 0x7fffffff
    deck = draw_order(seed)
    games = {"/".join(team):play(seed,deck,team) for team in TEAMS}
    return {"index":index,"hle_seed":seed,"deck_sha256":sha(json.dumps(deck,sort_keys=True).encode()),"games":games}


def summarize(rows, output):
    check(len({r["deck_sha256"] for r in rows})==len(rows), "Repeated physical deck")
    rng = np.random.default_rng(902117)
    resamples = rng.integers(0,len(rows),(4096,len(rows)))
    summaries = {}
    panels = {f"{n} self":[f"{n}/{n}"] for n in NAMES}
    panels.update({f"simple + {n}":[f"simple/{n}",f"{n}/simple"] for n in NAMES[1:]})
    panels_means = {}
    for label,orders in panels.items():
        sample = [[r["games"][s] for s in orders] for r in rows]
        values = np.mean([[g["score"] for g in group] for group in sample],axis=1)
        panels_means[label] = values
        games = [g for group in sample for g in group]
        diagnostic = Counter()
        for g in games:
            diagnostic.update(g["diagnostics"])
        summaries[label] = {"games":len(games), "diagnostics":dict(diagnostic),
                            "mean_terminal_fireworks":float(np.mean([g["terminal_fireworks"] for g in games])),"mean":float(values.mean()),
                            "ci95":np.quantile(values[resamples].mean(axis=1),[.025,.975]).tolist(),
                            "perfect":sum(g["score"]==25 for g in games),"fuse_out":sum(g["end"]=="fuse" for g in games),
                            "seat_means":{s:float(np.mean([r["games"][s]["score"] for r in rows])) for s in orders}}
    for n in NAMES[1:]:
        label = f"simple + {n}"
        diff = panels_means[label]-panels_means["simple self"]
        summaries[label]["paired_gain_over_simple_self"] = {
            "mean":float(diff.mean()),"ci95":np.quantile(diff[resamples].mean(axis=1),[.025,.975]).tolist()}
    payload = json.dumps(rows,separators=(",",":")).encode()
    (output/"games.json.gz").write_bytes(gzip.compress(payload,mtime=0))
    record = {"upstream_commit":HLE_COMMIT, "simple_agent_sha256":sha(Path(simple_agent.__file__).read_bytes()),
              "evaluation_source_sha256":sha(Path(__file__).read_bytes()),
              "model_sha256":{k:sha(p.read_bytes()) for k,p in MODELS.items()},
              "seed_domain":DOMAIN, "physical_deals":len(rows), "rules":"standard two-seat touch-required; zero on fuse-out",
              "games":len(rows)*len(TEAMS),"turns_checked":sum(g["turns"] for r in rows for g in r["games"].values()),
              "raw_games_sha256":sha(payload), "bootstrap":{"seed":902117, "whole_deal_resamples":4096},
              "panels":summaries}
    (output/"results.json").write_text(json.dumps(record,indent=2)+"\n")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--deals",type=int,default=256)
    parser.add_argument("--workers",type=int,default=3)
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    check(args.deals>0 and 1<=args.workers<=3,"Invalid budget")
    check(sha(Path(simple_agent.__file__).read_bytes())=="edf905b335d0346b9f478fa6d5e3e81e578c2dadaa2cf83fe809f848e31b6a35",
          "Unexpected upstream SimpleAgent source")
    args.output.mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(args.workers) as pool:
        rows = []
        for result in pool.map(one,range(args.deals)):
            rows.append(result)
            if len(rows)%32==0:
                print(f"Completed {len(rows)} deals",flush=True)
    summarize(rows,args.output)
