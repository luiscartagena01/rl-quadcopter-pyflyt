import numpy as np
from agents.base_agent import BaseAgent
from utils.helpers import SuppressOutput


class RandomAgent(BaseAgent):
    """Agente base (baseline) que selecciona acciones aleatorias uniformes."""

    def __init__(self, environment, params=None):
        super().__init__(environment, params)

    def act(self, obs, deterministic=True):
        """Selecciona una acción aleatoria."""
        return self.env.action_space.sample()

    def test(self, total_episodes=10, show_progress=True):
        """Evalúa el agente aleatorio durante N episodios y devuelve las recompensas."""
        results = []
        for _ in range(total_episodes):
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

        if show_progress:
            print(
                f"\r[Random Eval] {total_episodes} episodios | "
                f"Media: {np.mean(results):.2f} ± {np.std(results):.2f}",
                flush=True,
            )
        return results