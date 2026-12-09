import time
import warnings
import gymnasium as gym
import pybullet as p
import PyFlyt.gym_envs
from agents.ppo_agent import PPOAgent
from agents.random_agent import RandomAgent
from utils.helpers import SuppressOutput

warnings.filterwarnings("ignore", category=UserWarning)


def main():
    env_id = "PyFlyt/QuadX-Hover-v4"
    agent_type = "ppo"  # Cambia a "random" si quieres comparar con el baseline
    model_path = "models/ppo_quadx.pt"
    episodes = 3
    slow_motion = 1.0  # 1.0 = tiempo real (30 Hz), 2.0 = cámara lenta

    env = gym.make(env_id, render_mode="human")

    if agent_type == "ppo":
        agent = PPOAgent(env)
        agent.load_model(model_path)
    else:
        agent = RandomAgent(env)

    # Cámara inicial enfocada al punto de hover (0, 0, 1)
    cam_dist = 1.8
    cam_yaw = 45.0
    cam_pitch = -25.0
    cam_target = [0.0, 0.0, 1.0]

    for ep in range(1, episodes + 1):
        if ep > 1 and p.isConnected():
            cam_info = p.getDebugVisualizerCamera()
            cam_yaw = cam_info[8]
            cam_pitch = cam_info[9]
            cam_dist = cam_info[10]
            cam_target = cam_info[11]

        with SuppressOutput():
            obs, _ = env.reset(seed=100 + ep)

        if p.isConnected():
            p.resetDebugVisualizerCamera(
                cameraDistance=cam_dist,
                cameraYaw=cam_yaw,
                cameraPitch=cam_pitch,
                cameraTargetPosition=cam_target,
            )

        done = False
        total_reward = 0.0

        while not done:
            action = agent.act(obs)
            obs, reward, terminated, truncated, _ = env.step(action)
            total_reward += float(reward)
            done = terminated or truncated
            time.sleep((1 / 30) * slow_motion)

        print(f"[{agent_type.upper()}] Episodio {ep}/{episodes} | Recompensa: {total_reward:.2f}")

    with SuppressOutput():
        env.close()


if __name__ == "__main__":
    main()