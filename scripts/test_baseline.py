import warnings
import gymnasium as gym
import PyFlyt.gym_envs  # Registra los entornos de PyFlyt en Gymnasium
from agents.random_agent import RandomAgent
from utils.helpers import SuppressOutput
from utils.logger import save_results

warnings.filterwarnings("ignore", category=UserWarning)


def main():
    params = {
        "env_id": "PyFlyt/QuadX-Hover-v4",
        "total_episodes": 20,
        "render_mode": None,
        "seed": 42,
    }

    env = gym.make(params["env_id"], render_mode=params["render_mode"])
    with SuppressOutput():
        env.reset(seed=params["seed"])

    agent = RandomAgent(env, params=params)
    rewards = agent.test(total_episodes=params["total_episodes"])

    with SuppressOutput():
        env.close()

    save_results(rewards, params, subfolder="baseline")


if __name__ == "__main__":
    main()