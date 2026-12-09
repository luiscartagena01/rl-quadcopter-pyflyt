import warnings
import gymnasium as gym
import PyFlyt.gym_envs
from agents.ppo_agent import PPOAgent
from utils.helpers import SuppressOutput
from utils.logger import save_results

warnings.filterwarnings("ignore", category=UserWarning)


def main():
    params = {
        "env_id": "PyFlyt/QuadX-Hover-v4",
        "algorithm": "PPO",
        "total_timesteps": 300_000,
        "lr": 3e-4,
        "gamma": 0.99,
        "gae_lambda": 0.95,
        "clip_eps": 0.2,
        "rollout_steps": 2048,
        "update_epochs": 10,
        "batch_size": 64,
        "hidden_dim": 128,
        "seed": 29526745,
    }

    env = gym.make(params["env_id"], render_mode=None)
    with SuppressOutput():
        env.reset(seed=params["seed"])

    agent = PPOAgent(env, params=params)
    train_rewards = agent.train(total_timesteps=params["total_timesteps"])
    agent.save_model("models/ppo_quadx.pt")

    eval_rewards = agent.test(total_episodes=20)

    with SuppressOutput():
        env.close()

    save_results(train_rewards, params, subfolder="ppo_train")
    save_results(eval_rewards, params, subfolder="ppo_eval")


if __name__ == "__main__":
    main()