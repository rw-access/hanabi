"""Public observations and full action masks for three- and four-seat Hanabi."""

from hashlib import sha256
from random import Random
from typing import Callable

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np


class MultiplayerPolicy(nn.Module):
    width: int
    actions: int
    guide: Callable | None = None

    @nn.compact
    def __call__(self, obs, hidden):
        obs = obs.astype(jnp.float32)
        x = nn.relu(nn.Dense(self.width)(obs))
        hidden, _ = nn.GRUCell(self.width)(hidden, x)
        context = nn.relu(nn.Dense(self.width)(jnp.concatenate([x, hidden], axis=-1)))
        if self.guide is None:
            logits = nn.Dense(self.actions)(context)
        else:
            logits = nn.Dense(self.actions, kernel_init=nn.initializers.zeros_init())(context) + self.guide(obs)
        value = nn.Dense(1)(context).squeeze(-1)
        return hidden, logits, value


def acting_agent(state):
    seat = state.cur_player_idx.argmax(axis=-1)
    return state.seat_order[jnp.arange(len(seat)), seat]


def actor(env, rows, state):
    ordered = jnp.stack([rows[name] for name in env.agents], axis=1)
    indices = acting_agent(state)
    return ordered[jnp.arange(len(indices)), indices]


def legal_mask(env, state):
    """Keep every candidate action, including the high clue IDs in four-seat games."""
    legal = actor(env, jax.vmap(env.get_legal_moves)(state), state)
    return legal[:, :-1].astype(bool)


def masked_logits(logits, mask):
    return jnp.where(mask, logits, -1e9)


def actions(env, state, moves):
    agent = acting_agent(state)
    no_op = env.num_moves - 1
    return {name: jnp.where(agent == i, moves, no_op) for i, name in enumerate(env.agents)}


def advance(env, state, moves):
    return jax.vmap(env.step_env, in_axes=(None, 0, 0))(jax.random.PRNGKey(0), state, actions(env, state, moves))


COPIES = (3, 2, 2, 2, 1)
CARDS = [(color, rank) for color in range(5) for rank, copies in enumerate(COPIES) for _ in range(copies)]


def seeded_decks(players, deals, seed, split="validation"):
    """Generate complete unique-copy shuffles with hand-major initial dealing."""
    if players not in (3, 4) or deals < 1 or split not in ("train", "validation", "test"):
        raise ValueError("Choose three or four players, a positive deal count and a known split")
    decks = []
    for i in range(deals):
        material = f"hanabi-multiplayer-v1/{players}/{split}/{seed}/{i}".encode()
        rng = Random(int.from_bytes(sha256(material).digest(), "big"))
        cards = CARDS.copy()
        rng.shuffle(cards)
        decks.append(cards)
    return np.asarray(decks, dtype=np.int8)


def checked_decks(decks):
    array = np.asarray(decks)
    if array.ndim != 3 or array.shape[1:] != (50, 2) or not len(array):
        raise ValueError("Expected one or more complete (50, 2) decks")
    if not np.issubdtype(array.dtype, np.integer) or (array < 0).any() or (array > 4).any():
        raise ValueError("Each deck card must contain a zero-based color and rank")
    ids = array[:, :, 0].astype(int) * 5 + array[:, :, 1]
    expected = np.tile(COPIES, 5)
    if any(not np.array_equal(np.bincount(row, minlength=25), expected) for row in ids):
        raise ValueError("Wrong number of card copies in a physical deck")
    return array.astype(np.int8, copy=False)
