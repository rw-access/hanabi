"""Reproduce the recorded external self-play games with the upstream reset/step API."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from hanabi_learning_environment import pyhanabi, rl_env
from hanabi_learning_environment.agents.simple_agent import SimpleAgent


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(games, output):
    outcomes = json.loads(gzip.decompress(games.read_bytes()))
    first_multi_match_misplay = None
    turns = 0
    episode_returns, final_rewards, final_stacks = [], [], []
    for row in outcomes:
        env = rl_env.HanabiEnv({"players":2,"colors":5,"ranks":5,"hand_size":5,"observation_type":1,
                                "random_start_player":"false","seed":row["hle_seed"]})
        agents = [SimpleAgent({"information_tokens":8}) for _ in range(2)]
        observations = env.reset()
        finished = False
        count = 0
        episode_return = 0
        last_clue = None
        while not finished:
            actor = observations["current_player"]
            views = observations["player_observations"]
            if agents[1-actor].act(views[1-actor]) is not None:
                raise ValueError("Inactive seat attempted to act")
            move = agents[actor].act(views[actor])
            observing = views[actor]
            prior_lives = observing["life_tokens"]
            prior_score = env.state.score()
            observations, reward, finished, _ = env.step(move)
            if reward!=env.state.score()-prior_score:
                raise ValueError("Upstream step reward differs from change in official score")
            episode_return += reward
            if (last_clue and first_multi_match_misplay is None and move["action_type"]=="PLAY"
                    and move["card_index"] in last_clue["touched_slots"]
                    and env.state.life_tokens()<prior_lives):
                card = observations["player_observations"][actor]["discard_pile"][-1]
                first_multi_match_misplay = {
                    "deal_index":row["index"],"hint_turn_zero_based":count-1,"cluer":1-actor,
                    "color":last_clue["color"],"stack_before_play":observing["fireworks"][last_clue["color"]],
                    "touched_slots_zero_based":last_clue["touched_slots"],
                    "ranks_on_those_slots_one_based":last_clue["ranks"],
                    "played_slot_zero_based":move["card_index"],"played_rank_one_based":card["rank"]+1}
            last_clue = None
            if move["action_type"]=="REVEAL_COLOR":
                touched = [(i,c["rank"]+1) for i,c in enumerate(observing["observed_hands"][1])
                           if c["color"]==move["color"]]
                if len(touched)>1:
                    last_clue = {"color":move["color"],"touched_slots":[i for i,_ in touched],
                                 "ranks":[r for _,r in touched]}
            count += 1
        actual = row["games"]["simple/simple"]
        end = "fuse" if env.state.life_tokens()==0 else "perfect" if env.state.score()==25 else "deck"
        if (env.state.score(), end, count)!=(actual["score"],actual["end"],actual["turns"]):
            raise ValueError(f"Self-play mismatch on deal {row['index']}")
        fireworks = sum(env.state.fireworks())
        if episode_return!=actual["score"] or fireworks!=actual["terminal_fireworks"]:
            raise ValueError(f"Self-play reward or fireworks mismatch on deal {row['index']}")
        episode_returns.append(episode_return)
        final_rewards.append(reward)
        final_stacks.append(fireworks)
        turns += count
    package = Path(pyhanabi.__file__).parent
    files = ["pyhanabi.py","rl_env.py","agents/simple_agent.py","pyhanabi.cc"]
    files.extend(str(p.relative_to(package)) for p in sorted((package/"hanabi_lib").glob("*.cc")))
    record = {"original_api":"HanabiEnv.reset, SimpleAgent.act, HanabiEnv.step",
              "selfplay_games_verified":len(outcomes),"selfplay_turns_verified":turns,
              "checked":["official score","terminal fireworks","terminal reason","game length","inactive seat returns no action",
                         "reward equals per-step change in official score","sum of rewards equals terminal official score"],
              "first_selfplay_misplay_after_multi_card_clue":first_multi_match_misplay,
              "mean_selfplay_episode_return":float(np.mean(episode_returns)),
              "mean_selfplay_last_action_reward":float(np.mean(final_rewards)),
              "mean_selfplay_terminal_fireworks":float(np.mean(final_stacks)),
              "upstream_source_sha256":{n:sha(package/n) for n in files if (package/n).is_file()},
              "checker_sha256":sha(Path(__file__))}
    # Preserve the physical deal as the resampling unit across partners and seat orders.
    def mixed(name):
        return np.array([(r["games"][f"simple/{name}"]["score"] + r["games"][f"{name}/simple"]["score"])/2
                         for r in outcomes])
    rng = np.random.default_rng(902117)
    index = rng.integers(0,len(outcomes),(4096,len(outcomes)))
    record["paired_crossplay_differences"] = {}
    for a,b in (("curriculum","lantern"),("curriculum","recurrent"),("recurrent","lantern")):
        delta = mixed(a) - mixed(b)
        record["paired_crossplay_differences"][f"simple+{a} minus simple+{b}"] = {
            "mean":float(delta.mean()),
            "ci95":np.quantile(delta[index].mean(axis=1),[.025,.975]).tolist()}
    output.write_text(json.dumps(record,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("games",type=Path)
    p.add_argument("output",type=Path)
    args=p.parse_args()
    check(args.games,args.output)
