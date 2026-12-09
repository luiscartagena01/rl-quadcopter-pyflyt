import numpy as np
from tqdm import tqdm
from utils.helpers import SuppressOutput


class RandomAgent:
    """Agente base (baseline) que selecciona acciones aleatorias uniformes."""

    def __init__(self, environment, params=None):
        self.env = environment
        self.params = params or {}

    def act(self, obs):
        """Selecciona una acción aleatoria."""
        return self.env.action_space.sample()

    def test(self, total_episodes=10):
        """Evalúa el agente aleatorio durante N episodios y devuelve las recompensas."""
        results = []

        for _ in tqdm(range(total_episodes), desc="Random Agent Test", ncols=90):
            with SuppressOutput():
                obs, _ = self.env.reset()

            done = False
            episode_reward = 0.0

            while not done:
                action = self.act(obs)
                obs, reward, terminated, truncated, _ = self.env.step(action)
                episode_reward += reward
                done = terminated or truncated

            results.append(float(episode_reward))

        return results