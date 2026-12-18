import argparse
import datetime
import os
import time
import warnings
import webbrowser
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pybullet as p
from agents.ppo_agent import PPOAgent
from agents.random_agent import RandomAgent
from agents.sac_agent import SACAgent
from utils.env_factory import make_env
from utils.helpers import DEFAULT_SEED, set_seed

warnings.filterwarnings("ignore", category=UserWarning)

DEFAULT_MODELS = {
    "ppo": "models/ppo_quadx.pt",
    "sac": "models/sac_quadx.pt",
}


def get_telemetry_state(env, obs, action):
    """Extrae posición, velocidad, actitud, objetivo activo y potencia de motores (%)."""
    unwrapped = env.unwrapped
    try:
        state = unwrapped.env.state(0)
        att_rad = np.asarray(state[1], dtype=np.float64)
        vel = np.asarray(state[2], dtype=np.float64)
        pos = np.asarray(state[3], dtype=np.float64)
    except Exception:
        att_rad = np.zeros(3, dtype=np.float64)
        vel = np.zeros(3, dtype=np.float64)
        pos = np.asarray(obs[9:12], dtype=np.float64)

    if hasattr(unwrapped, "waypoints") and len(getattr(unwrapped.waypoints, "targets", [])) > 0:
        target = np.asarray(unwrapped.waypoints.targets[0], dtype=np.float64)
    elif hasattr(unwrapped, "target"):
        target = np.asarray(unwrapped.target, dtype=np.float64)
    elif hasattr(unwrapped, "hover_target"):
        target = np.asarray(unwrapped.hover_target, dtype=np.float64)
    else:
        target = np.array([0.0, 0.0, 1.0], dtype=np.float64)

    motor_levels = np.clip((np.asarray(action, dtype=np.float64) + 1.0) * 0.5, 0.0, 1.0)
    return pos, vel, att_rad, target, motor_levels


def create_green_target_point(pos, radius=0.015):
    """Crea un punto verde semitransparente sin colisión en la coordenada objetivo."""
    if not p.isConnected():
        return -1
    vis_id = p.createVisualShape(
        shapeType=p.GEOM_SPHERE,
        radius=radius,
        rgbaColor=[0.12, 0.92, 0.35, 0.45],
    )
    return p.createMultiBody(
        baseMass=0.0,
        baseCollisionShapeIndex=-1,
        baseVisualShapeIndex=vis_id,
        basePosition=pos.tolist(),
    )


def save_flight_telemetry(history, agent_name, ep, env_id):
    """Genera una gráfica interactiva Plotly con motores, actitud y error de posición."""
    if not history["time"]:
        return None

    t = history["time"]
    motors = np.array(history["motors"]) * 100.0
    att_deg = np.degrees(np.array(history["att"]))

    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.07,
        subplot_titles=(
            "Aceleración / Empuje de Motores (%)",
            "Actitud del Cuadricóptero (grados)",
            "Distancia al Objetivo (cm) y Velocidad (m/s)",
        ),
    )

    motor_colors = ["#636EFA", "#EF553B", "#00CC96", "#AB63FA"]
    for i in range(4):
        fig.add_trace(
            go.Scatter(
                x=t,
                y=motors[:, i],
                mode="lines",
                name=f"Motor {i+1}",
                line=dict(color=motor_colors[i]),
            ),
            row=1,
            col=1,
        )

    for idx, (label, col) in enumerate(
        zip(["Roll", "Pitch", "Yaw"], ["#19D3F3", "#FFA15A", "#B6E880"])
    ):
        fig.add_trace(
            go.Scatter(x=t, y=att_deg[:, idx], mode="lines", name=label, line=dict(color=col)),
            row=2,
            col=1,
        )

    fig.add_trace(
        go.Scatter(
            x=t,
            y=history["dist_cm"],
            mode="lines",
            name="Dist. objetivo (cm)",
            line=dict(color="#EF553B"),
        ),
        row=3,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=t,
            y=history["speed"],
            mode="lines",
            name="Velocidad (m/s)",
            line=dict(color="#00CC96", dash="dot"),
        ),
        row=3,
        col=1,
    )

    fig.update_yaxes(title_text="%", range=[0, 105], row=1, col=1)
    fig.update_yaxes(title_text="Grados", row=2, col=1)
    fig.update_yaxes(title_text="cm / m·s⁻¹", row=3, col=1)
    fig.update_xaxes(title_text="Tiempo de vuelo (s)", row=3, col=1)

    fig.update_layout(
        title=f"Telemetría de Vuelo — {agent_name.upper()} | {env_id} (Episodio {ep})",
        template="plotly_white",
        height=760,
        hovermode="x unified",
    )

    out_dir = os.path.join("results", "telemetry")
    os.makedirs(out_dir, exist_ok=True)
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = os.path.join(out_dir, f"flight_{agent_name}_ep{ep}_{ts}.html")
    fig.write_html(out_path)
    return out_path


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
        help="Ruta al checkpoint .pt.",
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
        "--telemetry",
        action="store_true",
        help="Guarda y abre una gráfica Plotly con motores, actitud y error tras cada episodio.",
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

        obs, _ = env.reset(seed=args.seed + ep)

        if not p.isConnected():
            break

        p.resetDebugVisualizerCamera(
            cameraDistance=cam_dist,
            cameraYaw=cam_yaw,
            cameraPitch=cam_pitch,
            cameraTargetPosition=cam_target,
        )

        _, _, _, init_target, _ = get_telemetry_state(env, obs, np.zeros(4))
        target_point_id = create_green_target_point(init_target)

        done = False
        total_reward = 0.0
        step_idx = 0
        history = {"time": [], "motors": [], "att": [], "dist_cm": [], "speed": []}

        while not done:
            if not p.isConnected():
                break

            action = agent.act(obs, deterministic=True)
            obs, reward, terminated, truncated, _ = env.step(action)
            total_reward += float(reward)
            step_idx += 1
            done = terminated or truncated

            pos, vel, att_rad, target, motor_levels = get_telemetry_state(env, obs, action)

            if target_point_id >= 0 and p.isConnected():
                p.resetBasePositionAndOrientation(
                    target_point_id, target.tolist(), [0.0, 0.0, 0.0, 1.0]
                )

            if args.telemetry:
                history["time"].append(round(step_idx / 30.0, 3))
                history["motors"].append(motor_levels.tolist())
                history["att"].append(att_rad.tolist())
                history["dist_cm"].append(float(np.linalg.norm(target - pos) * 100.0))
                history["speed"].append(float(np.linalg.norm(vel)))

            time.sleep((1 / 30) * args.slow)

        print(f"[{args.agent.upper()}] Episodio {ep}/{args.episodes} | Recompensa: {total_reward:.2f}")

        if args.telemetry and history["time"]:
            html_path = save_flight_telemetry(history, args.agent, ep, args.env)
            if html_path:
                print(f"Telemetría guardada en: {html_path}")
                if ep == args.episodes:
                    webbrowser.open("file://" + os.path.abspath(html_path))

    try:
        env.close()
    except Exception:
        pass


if __name__ == "__main__":
    main()