import gymnasium as gym
import numpy as np
import PyFlyt.gym_envs  # noqa: F401


class FlattenWaypointsWrapper(gym.ObservationWrapper):
    """Aplana observaciones Dict (attitude + target_deltas) a un vector Box fijo."""

    def __init__(self, env, max_targets=None):
        super().__init__(env)
        att_space = env.observation_space["attitude"]
        self.att_dim = int(np.prod(att_space.shape))

        if max_targets is not None:
            self.n_targets = max_targets
        else:
            self.n_targets = int(getattr(env.unwrapped, "num_targets", 4))

        total_dim = self.att_dim + 3 * self.n_targets
        self.observation_space = gym.spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(total_dim,),
            dtype=np.float32,
        )

    def observation(self, obs):
        att = np.asarray(obs["attitude"], dtype=np.float32).ravel()
        raw_deltas = list(obs["target_deltas"])
        padded_deltas = np.zeros((self.n_targets, 3), dtype=np.float32)

        for i, delta in enumerate(raw_deltas[: self.n_targets]):
            padded_deltas[i] = np.asarray(delta, dtype=np.float32).ravel()[:3]

        return np.concatenate([att, padded_deltas.ravel()]).astype(np.float32)


def make_env(env_id, render_mode=None, seed=None, max_targets=None, **kwargs):
    """Crea un entorno PyFlyt y aplana observaciones Dict si es necesario."""
    env = gym.make(env_id, render_mode=render_mode, **kwargs)
    if isinstance(env.observation_space, gym.spaces.Dict):
        env = FlattenWaypointsWrapper(env, max_targets=max_targets)

    if seed is not None:
        env.reset(seed=seed)
        env.action_space.seed(seed)

    return env