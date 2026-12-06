"""Shared move scoring and intervening public events for multiplayer Hanabi."""

import flax.linen as nn
import jax
import jax.numpy as jnp

if __package__:
    from . import multiplayer
else:
    import multiplayer


def history_size(env, enabled, include_own_event=False):
    return env.num_agents - 2 + int(include_own_event) if enabled else 0


def event_size(env, snapshots):
    return env.last_action_n_feats + ((env.hands_n_feats + env.board_n_feats) if snapshots else 0)


def empty_history(env, batch, enabled, include_own_event=False, event_snapshots=False):
    shape = (batch, env.num_agents, history_size(env, enabled, include_own_event), event_size(env, event_snapshots))
    return jnp.zeros(shape, dtype=jnp.bool_)


def view_with_history(env, observations, state, history):
    """Append older events in chronological order to the acting seat's own view."""
    view = multiplayer.actor(env, observations, state)
    if not history.shape[2]:
        return view, history
    seat = multiplayer.acting_agent(state)
    events = history[jnp.arange(len(view)), seat].reshape(len(view), -1)
    start = env.hands_n_feats + env.board_n_feats + env.discards_n_feats
    last = jnp.stack([observations[agent][:, start:start + env.last_action_n_feats] for agent in env.agents], axis=1)
    if history.shape[-1] > env.last_action_n_feats:
        board = env.hands_n_feats + env.board_n_feats
        snapshot = jnp.stack([observations[agent][:, :board] for agent in env.agents], axis=1)
        last = jnp.concatenate([last, snapshot], axis=-1)
    updated = jnp.concatenate([history[:, :, 1:], last[:, :, None].astype(bool)], axis=2)
    return jnp.concatenate([view, events], axis=-1), updated


def reset_history(history, done):
    return history & ~done[:, None, None, None]


class StructuredPolicy(nn.Module):
    env: object
    width: int = 128
    prior_scale: float = 0.
    fuse_guard: bool = True
    use_history: bool = True
    playability: bool = False
    include_own_event: bool = False
    play_threshold: float = 0.
    tempo_weights: tuple[float, ...] = ()
    event_snapshots: bool = False
    belief_bonus: float = 0.
    clue_guard: bool = False
    focus_weights: tuple[float, ...] = ()
    focus_rank_plays: int = 0

    @property
    def input_size(self):
        events = history_size(self.env, self.use_history, self.include_own_event)
        return self.env.obs_size + events * event_size(self.env, self.event_snapshots)

    def __call__(self, obs, hidden):
        hidden, logits, value, _ = self.predict(obs, hidden)
        return hidden, logits, value

    @nn.compact
    def predict(self, obs, hidden):
        from evaluate_multiplayer import heuristic_logits

        obs = obs.astype(jnp.float32)
        base = obs[:, :self.env.obs_size]
        prior, moves, play_odds = jax.vmap(
            lambda row: heuristic_logits(row, self.env, priority=True, features=True)
        )(base)
        if self.tempo_weights:
            from tempo_teacher import tempo_logits

            prior = jax.vmap(lambda row: tempo_logits(row, self.env, self.tempo_weights))(base)
        if self.focus_weights:
            from focus_teacher import focus_logits

            prior = jax.vmap(lambda row: focus_logits(
                row, self.env, self.focus_weights, rank_plays=self.focus_rank_plays,
            ))(obs)
        if self.event_snapshots:
            events = obs[:, self.env.obs_size:].reshape(len(obs), -1, event_size(self.env, True))
            encoded = nn.relu(nn.Dense(32, name="event_projection")(events))
            obs = jnp.concatenate([base, encoded.reshape(len(obs), -1)], axis=-1)
        x = nn.relu(nn.Dense(self.width)(obs))
        hidden, _ = nn.GRUCell(self.width)(hidden, x)
        context = nn.relu(nn.Dense(self.width)(jnp.concatenate([x, hidden], axis=-1)))
        hand = self.env.hand_size
        play_logits = jnp.zeros_like(play_odds)
        if self.playability:
            card_rows = moves[:, hand:2 * hand]
            card_context = nn.Dense(32, name="playability_context")(context)[:, None]
            card_features = nn.Dense(32, name="playability_card")(card_rows)
            play_logits = nn.Dense(1, name="playability")(nn.relu(card_features + card_context)).squeeze(-1)
            confidence = jax.lax.stop_gradient(jax.nn.sigmoid(play_logits))
            clue_rows = jnp.zeros_like(prior[:, 2 * hand:])
            confidence_rows = jnp.concatenate([confidence, confidence, clue_rows], axis=-1)
            moves = jnp.concatenate([moves, confidence_rows[..., None]], axis=-1)
        candidates = nn.Dense(48)(moves) + nn.Dense(48)(context)[:, None, :]
        init = nn.initializers.zeros_init() if self.prior_scale else nn.initializers.lecun_normal()
        residual = nn.Dense(1, kernel_init=init)(nn.relu(candidates)).squeeze(-1)
        logits = residual + self.prior_scale * prior
        if self.belief_bonus:
            # Keep the direct clue policy and use the learned head only to
            # propose an additional positively clued play with fuses to spare.
            pred = jax.nn.sigmoid(play_logits)
            end = self.env.hands_n_feats + self.env.board_n_feats
            fuses = base[:, end - self.env.max_life_tokens:end].sum(axis=-1)
            marked = moves[:, hand:2 * hand, 5] == 0
            proposed = marked & (play_odds > 0) & (play_odds < 1) & (pred >= self.play_threshold)
            proposed &= fuses[:, None] > 1
            play = prior[:, hand:2 * hand]
            boosted = jnp.maximum(play, self.belief_bonus + pred)
            logits = prior.at[:, hand:2 * hand].set(jnp.where(proposed, boosted, play))
        elif self.play_threshold:
            predicted = jax.lax.stop_gradient(jax.nn.sigmoid(play_logits))
            allowed = (play_odds == 1) | (predicted >= self.play_threshold)
            logits = logits.at[:, hand:2 * hand].add(jnp.where(allowed, 0., -1e9))
        if self.fuse_guard:
            end = self.env.hands_n_feats + self.env.board_n_feats
            last_fuse = base[:, end - self.env.max_life_tokens:end].sum(axis=-1) == 1
            penalty = jnp.where(last_fuse[:, None] & (play_odds < 1), -1e9, 0.)
            logits = logits.at[:, hand:2 * hand].add(penalty)
        if self.clue_guard:
            from clue_alignment import guard_clues

            logits = jax.vmap(lambda row, scores: guard_clues(row, self.env, scores))(base, logits)
        value = nn.Dense(1, name="value")(context).squeeze(-1)
        return hidden, logits, value, play_logits
