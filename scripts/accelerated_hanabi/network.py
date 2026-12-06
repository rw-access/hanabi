"""Decentralized recurrent action and value network for the 658-feature Hanabi observation."""
from pathlib import Path

import flax.linen as nn
from flax.traverse_util import flatten_dict, unflatten_dict
import jax
import jax.numpy as jnp
import numpy as np


from hanabi.accelerated import card_features


class Policy(nn.Module):
    width: int = 128

    @nn.compact
    def __call__(self, obs, hidden):
        obs = obs.astype(jnp.float32)
        own, clues = card_features(obs, jnp)
        x = jnp.concatenate([obs, own.reshape(len(obs), -1), clues.reshape(len(obs), -1)], axis=-1)
        x = nn.relu(nn.Dense(self.width)(x))
        hidden, _ = nn.GRUCell(self.width)(hidden, x)
        context = nn.relu(nn.Dense(self.width)(jnp.concatenate([x, hidden], axis=-1)))
        logits = nn.Dense(20)(context)
        action_features = jnp.concatenate([own, own, clues], axis=1)
        types = jnp.repeat(jnp.eye(4), 5, axis=0)
        slots = jnp.tile(jnp.eye(5), (4, 1))
        params = jnp.broadcast_to(jnp.concatenate([types, slots], -1), (len(obs), 20, 9))
        rows = jnp.concatenate([action_features, params], axis=-1)
        row = nn.Dense(48)(rows) + nn.Dense(48)(context)[:, None]
        logits += nn.Dense(1)(nn.relu(row)).squeeze(-1)
        value = nn.Dense(1)(context).squeeze(-1)
        return hidden, logits, value


def apply_actor(net, params, obs, hidden, seat):
    index = jnp.arange(len(obs))
    updated, logits, values = net.apply({"params": params}, obs, hidden[index, seat])
    return hidden.at[index, seat].set(updated), logits, values


def masked(logits, bits):
    legal = (bits[:, None] & (1 << jnp.arange(20))) != 0
    return jnp.where(legal, logits, -1.e9)


def save(path, params):
    path = Path(path)
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as output:
        np.savez_compressed(output, **{"/".join(k): np.asarray(v) for k, v in flatten_dict(params).items()})
    tmp.replace(path)


def load(path):
    with np.load(path, allow_pickle=False) as f:
        return unflatten_dict({tuple(k.split("/")): jnp.array(f[k]) for k in f.files})
