import argparse
import time
import warnings
import pybullet as p
from agents.ppo_agent import PPOAgent
from agents.random_agent import RandomAgent
from agents.sac_agent import SACAgent
from utils.env_factory import make_env
from utils.helpers import DEFAULT_SEED, SuppressOutput, set_seed

warnings.filterwarnings("ignore", category=UserWarning)

DEFAULT_MODELS = {
    "ppo": "models/ppo_quadx.pt",
    "sac": "models/sac_quadx.pt",
}


def main():
    parser = argparse.ArgumentParser(description="Visualizar agente entrenado en PyFlyt.")
    parser.add_argument(
        "--agent",
        choices=["ppo", "sac", "random"],
        default="ppo",
        help="Tipo de agente a visualizar (por defecto: ppo).",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Ruta al checkpoint .pt (por defecto usa models/ppo_quadx.pt o models/sac_quadx.pt).",
    )
    parser.add_argument(
        "--env",
        default="PyFlyt/QuadX-Hover-v4",
        help="ID del entorno Gymnasium (por defecto: PyFlyt/QuadX-Hover-v4).",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=3,
        help="Número de episodios a reproducir (por defecto: 3).",
    )
    parser.add_argument(
        "--slow",
        type=float,
        default=1.0,
        help="Factor de cámara lenta: 1.0 = tiempo real (30 Hz), 2.0 = mitad de velocidad.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help="Semilla base para los episodios de prueba.",
    )
    args = parser.parse_args()

    set_seed(args.seed)
    env = make_env(args.env, render_mode="human")
    model_path = args.model or DEFAULT_MODELS.get(args.agent)

    if args.agent == "ppo":
        agent = PPOAgent(env)
        agent.load_model(model_path)
    elif args.agent == "sac":
        agent = SACAgent(env)
        agent.load_model(model_path)
    else:
        agent = RandomAgent(env)

    cam_dist = 1.8
    cam_yaw = 45.0
    cam_pitch = -25.0
    cam_target = [0.0, 0.0, 1.0]

    for ep in range(1, args.episodes + 1):
        if ep > 1 and p.isConnected():
            cam_info = p.getDebugVisualizerCamera()
            cam_yaw = cam_info[8]
            cam_pitch = cam_info[9]
            cam_dist = cam_info[10]
            cam_target = cam_info[11]

        with SuppressOutput():
            obs, _ = env.reset(seed=args.seed + ep)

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
            time.sleep((1 / 30) * args.slow)

        print(f"[{args.agent.upper()}] Episodio {ep}/{args.episodes} | Recompensa: {total_reward:.2f}")

    with SuppressOutput():
        env.close()


if __name__ == "__main__":
    main()