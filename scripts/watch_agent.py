import time
import warnings
import gymnasium as gym
import pybullet as p
import PyFlyt.gym_envs
from agents.random_agent import RandomAgent
from utils.helpers import SuppressOutput

warnings.filterwarnings("ignore", category=UserWarning)


def main():
    env_id = "PyFlyt/QuadX-Hover-v4"
    episodes = 10

    # render_mode="human" abre la ventana 3D interactiva de PyBullet
    env = gym.make(env_id, render_mode="human")
    agent = RandomAgent(env)

    # Configuración inicial de cámara (cerca del dron y mirando al punto de hover)
    cam_dist = 1.8
    cam_yaw = 45.0
    cam_pitch = -25.0
    cam_target = [0.0, 0.0, 1.0]

    for ep in range(1, episodes + 1):
        # Si ya existe una sesión activa de PyBullet, guarda la posición actual de tu cámara
        if ep > 1 and p.isConnected():
            cam_info = p.getDebugVisualizerCamera()
            cam_yaw = cam_info[8]
            cam_pitch = cam_info[9]
            cam_dist = cam_info[10]
            cam_target = cam_info[11]

        with SuppressOutput():
            obs, _ = env.reset(seed=29526745 + ep)

        # Restaura el zoom y ángulo de cámara en el nuevo episodio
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
            total_reward += reward
            done = terminated or truncated
            time.sleep(1 / 30)  # Limita la velocidad a ~30 FPS

        print(f"Episodio {ep}/{episodes} finalizado | Recompensa: {total_reward:.2f}")

    with SuppressOutput():
        env.close()


if __name__ == "__main__":
    main()