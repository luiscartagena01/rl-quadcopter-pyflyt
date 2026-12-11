import argparse
import datetime
import json
import os
import warnings
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from agents.ppo_agent import PPOAgent
from agents.random_agent import RandomAgent
from agents.sac_agent import SACAgent
from utils.env_factory import make_env
from utils.helpers import DEFAULT_SEED, SuppressOutput, set_seed

warnings.filterwarnings("ignore", category=UserWarning)

TARGET_POS = np.array([0.0, 0.0, 1.0], dtype=np.float64)


def get_drone_position(env, obs):
    """Extrae la posición 3D [x, y, z] del cuadricóptero desde Aviary."""
    try:
        return np.asarray(env.unwrapped.env.state(0)[3], dtype=np.float64)
    except Exception:
        return np.asarray(obs[9:12], dtype=np.float64)


def evaluate_agent(name, agent, env_id, n_episodes, seed):
    set_seed(seed)
    with SuppressOutput():
        env = make_env(env_id, render_mode=None, seed=seed)

    ep_rewards = []
    ep_rmse_cm = []
    ep_smoothness = []
    ep_effort = []
    successes = 0

    for ep in range(n_episodes):
        with SuppressOutput():
            obs, _ = env.reset(seed=seed + ep)

        done = False
        total_rew = 0.0
        sq_errors = []
        action_deltas = []
        action_norms = []
        prev_action = None
        crashed = False

        while not done:
            action = agent.act(obs, deterministic=True)
            obs, reward, terminated, truncated, _ = env.step(action)
            total_rew += float(reward)

            pos = get_drone_position(env, obs)
            sq_errors.append(float(np.sum((pos - TARGET_POS) ** 2)))
            action_norms.append(float(np.linalg.norm(action)))

            if prev_action is not None:
                action_deltas.append(float(np.linalg.norm(action - prev_action)))
            prev_action = action.copy()

            if terminated:
                crashed = True
            done = terminated or truncated

        if not crashed:
            successes += 1

        ep_rewards.append(total_rew)
        ep_rmse_cm.append(float(np.sqrt(np.mean(sq_errors)) * 100.0))
        ep_smoothness.append(float(np.mean(action_deltas)) if action_deltas else 0.0)
        ep_effort.append(float(np.mean(action_norms)))

    with SuppressOutput():
        env.close()

    return {
        "agent": name,
        "episodes": n_episodes,
        "reward_mean": float(np.mean(ep_rewards)),
        "reward_std": float(np.std(ep_rewards)),
        "success_rate": float(100.0 * successes / n_episodes),
        "rmse_cm_mean": float(np.mean(ep_rmse_cm)),
        "rmse_cm_std": float(np.std(ep_rmse_cm)),
        "smoothness_mean": float(np.mean(ep_smoothness)),
        "smoothness_std": float(np.std(ep_smoothness)),
        "effort_mean": float(np.mean(ep_effort)),
    }


def save_benchmark_plot(metrics_list, out_html):
    agents = [m["agent"] for m in metrics_list]
    colors = ["#95A5A6", "#EF553B", "#00CC96"][: len(agents)]

    fig = make_subplots(
        rows=2,
        cols=2,
        subplot_titles=(
            "Recompensa Media (mayor es mejor)",
            "Tasa de Éxito sin Colisión (%)",
            "Error Posición RMSE en cm (menor es mejor)",
            "Suavidad de Actuación ||Δa|| (menor es mejor)",
        ),
    )

    fig.add_trace(
        go.Bar(
            x=agents,
            y=[m["reward_mean"] for m in metrics_list],
            error_y=dict(type="data", array=[m["reward_std"] for m in metrics_list]),
            marker_color=colors,
            text=[f"{m['reward_mean']:.1f}" for m in metrics_list],
            textposition="auto",
            showlegend=False,
        ),
        row=1,
        col=1,
    )

    fig.add_trace(
        go.Bar(
            x=agents,
            y=[m["success_rate"] for m in metrics_list],
            marker_color=colors,
            text=[f"{m['success_rate']:.0f}%" for m in metrics_list],
            textposition="auto",
            showlegend=False,
        ),
        row=1,
        col=2,
    )

    fig.add_trace(
        go.Bar(
            x=agents,
            y=[m["rmse_cm_mean"] for m in metrics_list],
            error_y=dict(type="data", array=[m["rmse_cm_std"] for m in metrics_list]),
            marker_color=colors,
            text=[f"{m['rmse_cm_mean']:.2f} cm" for m in metrics_list],
            textposition="auto",
            showlegend=False,
        ),
        row=2,
        col=1,
    )

    fig.add_trace(
        go.Bar(
            x=agents,
            y=[m["smoothness_mean"] for m in metrics_list],
            error_y=dict(type="data", array=[m["smoothness_std"] for m in metrics_list]),
            marker_color=colors,
            text=[f"{m['smoothness_mean']:.3f}" for m in metrics_list],
            textposition="auto",
            showlegend=False,
        ),
        row=2,
        col=2,
    )

    fig.update_layout(
        title="Benchmark Físico Comparativo — PyFlyt QuadX-Hover-v4",
        template="plotly_white",
        height=680,
        font=dict(size=12),
    )
    fig.write_html(out_html)


def main():
    parser = argparse.ArgumentParser(description="Benchmark físico comparativo de agentes RL.")
    parser.add_argument("--env", default="PyFlyt/QuadX-Hover-v4", help="Entorno de evaluación.")
    parser.add_argument("--episodes", type=int, default=30, help="Episodios por agente.")
    parser.add_argument("--ppo-model", default="models/ppo_quadx.pt", help="Ruta modelo PPO.")
    parser.add_argument("--sac-model", default="models/sac_quadx.pt", help="Ruta modelo SAC.")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Semilla de evaluación.")
    args = parser.parse_args()

    with SuppressOutput():
        dummy_env = make_env(args.env, render_mode=None, seed=args.seed)

    candidates = [("Random", RandomAgent(dummy_env))]

    if os.path.exists(args.ppo_model):
        ppo = PPOAgent(dummy_env)
        ppo.load_model(args.ppo_model)
        candidates.append(("PPO", ppo))

    if os.path.exists(args.sac_model):
        sac = SACAgent(dummy_env)
        sac.load_model(args.sac_model)
        candidates.append(("SAC", sac))

    with SuppressOutput():
        dummy_env.close()

    all_metrics = []
    for name, agent in candidates:
        res = evaluate_agent(name, agent, args.env, args.episodes, args.seed)
        all_metrics.append(res)

    print(f"\n=== BENCHMARK FÍSICO ({args.episodes} episodios | Seed: {args.seed}) ===")
    print(
        f"{'Agente':<10} | {'Recompensa':<18} | {'Éxito':<7} | "
        f"{'RMSE Pos (cm)':<16} | {'Suavidad ||Δa||':<16} | {'Esfuerzo ||a||':<14}"
    )
    print("-" * 92)
    for m in all_metrics:
        rew_str = f"{m['reward_mean']:7.2f} ± {m['reward_std']:5.2f}"
        rmse_str = f"{m['rmse_cm_mean']:6.2f} ± {m['rmse_cm_std']:4.2f}"
        smooth_str = f"{m['smoothness_mean']:6.4f} ± {m['smoothness_std']:5.4f}"
        print(
            f"{m['agent']:<10} | {rew_str:<18} | {m['success_rate']:5.1f}%  | "
            f"{rmse_str:<16} | {smooth_str:<16} | {m['effort_mean']:6.4f}"
        )

    out_dir = os.path.join("results", "benchmark")
    os.makedirs(out_dir, exist_ok=True)
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    json_path = os.path.join(out_dir, f"benchmark_{ts}.json")
    html_path = os.path.join(out_dir, f"benchmark_{ts}.html")

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(all_metrics, f, indent=2)

    save_benchmark_plot(all_metrics, html_path)
    print(f"\nResultados guardados en: {json_path}")
    print(f"Gráfica guardada en   : {html_path}")


if __name__ == "__main__":
    main()