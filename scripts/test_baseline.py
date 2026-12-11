import warnings
from agents.random_agent import RandomAgent
from utils.env_factory import make_env
from utils.helpers import DEFAULT_SEED, SuppressOutput, set_seed
from utils.logger import save_results

warnings.filterwarnings("ignore", category=UserWarning)


def main():
    params = {
        "env_id": "PyFlyt/QuadX-Hover-v4",
        "total_episodes": 20,
        "render_mode": None,
        "seed": DEFAULT_SEED,
    }

    set_seed(params["seed"])
    with SuppressOutput():
        env = make_env(params["env_id"], render_mode=params["render_mode"], seed=params["seed"])

    agent = RandomAgent(env, params=params)
    rewards = agent.test(total_episodes=params["total_episodes"])

    with SuppressOutput():
        env.close()

    save_results(rewards, params, subfolder="baseline")


if __name__ == "__main__":
    main()