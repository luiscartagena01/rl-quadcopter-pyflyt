import argparse
import json
import os
import warnings
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import plotly.graph_objects as go
from agents.ppo_agent import PPOAgent
from agents.random_agent import RandomAgent
from agents.sac_agent import SACAgent
from utils.env_factory import make_env
from utils.helpers import DEFAULT_SEED, set_seed

warnings.filterwarnings("ignore", category=UserWarning)

plt.rcParams.update(
    {
        "font.size": 10.0,
        "axes.titlesize": 11.0,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.0,
        "legend.fontsize": 9.5,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "figure.facecolor": "white",
    }
)

COLORS = {
    "Random": "#7F8C8D",
    "PPO": "#D6453A",
    "SAC": "#1B9E77",
}

DEFAULT_TARGET = np.array([0.0, 0.0, 1.0], dtype=np.float64)
FIG_DIR = os.path.join("results", "figures")
TRAJ_DIR = os.path.join("results", "trajectories")


def get_drone_position(env, obs):
    try:
        return np.asarray(env.unwrapped.env.state(0)[3], dtype=np.float64)
    except Exception:
        return np.asarray(obs[9:12], dtype=np.float64)


def get_active_target(env):
    unwrapped = env.unwrapped
    if hasattr(unwrapped, "waypoints") and len(getattr(unwrapped.waypoints, "targets", [])) > 0:
        return np.asarray(unwrapped.waypoints.targets[0], dtype=np.float64)
    if hasattr(unwrapped, "target"):
        return np.asarray(unwrapped.target, dtype=np.float64)
    return DEFAULT_TARGET


def rollout_trajectory(name, agent, env_id, seed):
    set_seed(seed)
    env = make_env(env_id, render_mode=None, seed=seed)
    obs, _ = env.reset(seed=seed)

    unwrapped = env.unwrapped
    is_waypoints = hasattr(unwrapped, "waypoints")

    if is_waypoints:
        initial_targets = [
            np.asarray(t, dtype=np.float64).tolist() for t in unwrapped.waypoints.targets
        ]
        goal_dist = float(
            getattr(
                unwrapped.waypoints,
                "goal_reach_distance",
                getattr(unwrapped, "goal_reach_distance", 0.20),
            )
        )
    else:
        initial_targets = [get_active_target(env).tolist()]
        goal_dist = None

    pos0 = get_drone_position(env, obs)
    target0 = get_active_target(env)

    positions = [pos0.tolist()]
    times = [0.0]
    distances = [float(np.linalg.norm(pos0 - target0))]

    done = False
    crashed = False
    total_rew = 0.0
    step_idx = 0

    while not done:
        active_target = get_active_target(env)
        action = agent.act(obs, deterministic=True)
        obs, reward, terminated, truncated, _ = env.step(action)
        total_rew += float(reward)
        step_idx += 1

        pos = get_drone_position(env, obs)
        if is_waypoints and len(unwrapped.waypoints.targets) == 0:
            dist = float(np.linalg.norm(pos - active_target))
        else:
            dist = float(np.linalg.norm(pos - get_active_target(env)))

        positions.append(pos.tolist())
        times.append(round(step_idx / 30.0, 4))
        distances.append(dist)

        if terminated:
            crashed = True
        done = terminated or truncated

    if is_waypoints:
        remaining = len(unwrapped.waypoints.targets)
        reached = max(0, len(initial_targets) - remaining)
        success = remaining == 0 and not crashed
    else:
        reached = 0 if crashed else 1
        success = not crashed

    env.close()

    return {
        "agent": name,
        "env_id": env_id,
        "seed": seed,
        "steps": step_idx,
        "duration_s": round(step_idx / 30.0, 2),
        "reward": round(total_rew, 2),
        "success": success,
        "waypoints_reached": reached,
        "initial_targets_count": len(initial_targets),
        "crashed": crashed,
        "goal_reach_distance": goal_dist,
        "initial_targets": initial_targets,
        "times": times,
        "positions": positions,
        "distances": distances,
    }


def style_3d_axis(ax):
    """Limpia los ticks y agranda la caja 3D para que los números no se monten."""
    ax.xaxis.set_major_locator(MaxNLocator(5))
    ax.yaxis.set_major_locator(MaxNLocator(5))
    ax.zaxis.set_major_locator(MaxNLocator(5))
    ax.tick_params(axis="both", which="major", labelsize=8.5, pad=3)
    ax.set_xlabel("X (m)", labelpad=8)
    ax.set_ylabel("Y (m)", labelpad=8)
    ax.set_zlabel("Z (m)", labelpad=6)
    ax.view_init(elev=22, azim=-45)
    try:
        ax.set_box_aspect((1.25, 1.25, 0.85), zoom=1.05)
    except TypeError:
        ax.set_box_aspect((1.25, 1.25, 0.85))


def save_fig(fig, stem):
    os.makedirs(FIG_DIR, exist_ok=True)
    fig.savefig(os.path.join(FIG_DIR, f"{stem}.pdf"), bbox_inches="tight", pad_inches=0.15)
    fig.savefig(os.path.join(FIG_DIR, f"{stem}.png"), dpi=300, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def plot_hover_3d(records, seed, stem):
    target = np.asarray(records[0]["initial_targets"][0], dtype=np.float64)
    start = np.asarray(records[0]["positions"][0], dtype=np.float64)

    # Disposición vertical 2x1: cada cubo 3D ocupa todo el ancho de la página
    fig = plt.figure(figsize=(8.2, 9.4))
    ax_full = fig.add_subplot(2, 1, 1, projection="3d")
    ax_zoom = fig.add_subplot(2, 1, 2, projection="3d")

    for rec in records:
        name = rec["agent"]
        pts = np.asarray(rec["positions"], dtype=np.float64)
        label = f"{name} (R={rec['reward']:.1f}, {rec['duration_s']:.1f} s)"
        ax_full.plot(
            pts[:, 0], pts[:, 1], pts[:, 2],
            color=COLORS.get(name, "#34495E"),
            linewidth=2.3 if name != "Random" else 1.5,
            linestyle="-" if name != "Random" else "--",
            alpha=0.95 if name != "Random" else 0.75,
            label=label,
        )
        if name != "Random":
            ax_zoom.plot(
                pts[:, 0], pts[:, 1], pts[:, 2],
                color=COLORS.get(name, "#34495E"),
                linewidth=2.3,
                alpha=0.95,
                label=name,
            )

    for ax in (ax_full, ax_zoom):
        ax.scatter(start[0], start[1], start[2], color="black", marker="^", s=65, label="Inicio")
        ax.scatter(
            target[0], target[1], target[2],
            color="#F1C40F", edgecolor="black", marker="*", s=200, zorder=10,
            label="Objetivo [0, 0, 1]",
        )
        style_3d_axis(ax)

    trained_pts = [np.asarray(r["positions"], dtype=np.float64) for r in records if r["agent"] != "Random"]
    if trained_pts:
        all_pts = np.vstack(trained_pts)
        max_dev = float(np.max(np.abs(all_pts - target)))
        half = max(max_dev * 1.15, 0.15)
        ax_zoom.set_xlim(target[0] - half, target[0] + half)
        ax_zoom.set_ylim(target[1] - half, target[1] + half)
        ax_zoom.set_zlim(target[2] - half, target[2] + half)

    ax_full.set_title("(a) Vista completa (Random, PPO y SAC)", pad=4)
    ax_zoom.set_title("(b) Zoom 3D alrededor del objetivo (PPO vs. SAC)", pad=4)

    handles, labels = ax_full.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.0), frameon=True)
    fig.suptitle(
        f"Trayectorias 3D — PyFlyt/QuadX-Hover-v4 (seed={seed})",
        y=0.98, fontsize=12.5, fontweight="bold",
    )
    fig.subplots_adjust(left=0.05, right=0.95, top=0.93, bottom=0.09, hspace=0.14)
    save_fig(fig, stem)


def plot_waypoints_3d(records, seed, stem):
    wps = np.asarray(records[0]["initial_targets"], dtype=np.float64)
    start = np.asarray(records[0]["positions"][0], dtype=np.float64)
    goal_dist = records[0]["goal_reach_distance"] or 0.20

    # 3D grande arriba (62% de la altura) + distancia 2D abajo
    fig = plt.figure(figsize=(8.4, 9.2))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.65, 1.0], hspace=0.22)
    ax3d = fig.add_subplot(gs[0], projection="3d")
    ax_d = fig.add_subplot(gs[1])

    if len(wps) > 0:
        seq = np.vstack([start, wps])
        ax3d.plot(
            seq[:, 0], seq[:, 1], seq[:, 2],
            color="#555555", linestyle=":", linewidth=1.3, alpha=0.75,
            label="Secuencia objetivo",
        )
        ax3d.scatter(
            wps[:, 0], wps[:, 1], wps[:, 2],
            color="#F1C40F", edgecolor="black", marker="*", s=200, zorder=10,
            label="Waypoints (WP1–WP4)",
        )
        for idx, wp in enumerate(wps, start=1):
            ax3d.text(wp[0], wp[1], wp[2] + 0.12, f"WP{idx}", fontsize=9.5, fontweight="bold")

    ax3d.scatter(start[0], start[1], start[2], color="black", marker="^", s=65, label="Inicio")

    for rec in records:
        name = rec["agent"]
        pts = np.asarray(rec["positions"], dtype=np.float64)
        t = np.asarray(rec["times"], dtype=np.float64)
        dist = np.asarray(rec["distances"], dtype=np.float64)
        wp_tag = f"{rec['waypoints_reached']}/{rec['initial_targets_count']} WP"
        label = f"{name} (R={rec['reward']:.1f}, {wp_tag})"

        ax3d.plot(
            pts[:, 0], pts[:, 1], pts[:, 2],
            color=COLORS.get(name, "#34495E"),
            linewidth=2.3 if name != "Random" else 1.5,
            linestyle="-" if name != "Random" else "--",
            alpha=0.95 if name != "Random" else 0.7,
            label=label,
        )
        ax_d.plot(
            t, dist,
            color=COLORS.get(name, "#34495E"),
            linewidth=2.2 if name != "Random" else 1.4,
            linestyle="-" if name != "Random" else "--",
            alpha=0.95 if name != "Random" else 0.75,
            label=label,
        )

    ax_d.axhline(
        goal_dist, color="#2C3E50", linestyle="--", linewidth=1.3,
        label=f"Radio de captura ({goal_dist:.2f} m)",
    )
    style_3d_axis(ax3d)
    ax3d.set_title("(a) Trayectorias 3D en el espacio", pad=4)

    ax_d.set_xlabel("Tiempo de vuelo (s)")
    ax_d.set_ylabel("Distancia al waypoint activo (m)")
    ax_d.set_title("(b) Distancia al objetivo activo frente al tiempo")
    ax_d.legend(loc="upper right", fontsize=8.5, frameon=True)

    handles, labels = ax3d.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.0), frameon=True)
    fig.suptitle(
        f"Trayectorias 3D — PyFlyt/QuadX-Waypoints-v4 (seed={seed})",
        y=0.98, fontsize=12.5, fontweight="bold",
    )
    fig.subplots_adjust(left=0.10, right=0.95, top=0.93, bottom=0.10)
    save_fig(fig, stem)


def save_plotly_3d(records, is_waypoints, title, out_html):
    fig = go.Figure()
    start = np.asarray(records[0]["positions"][0], dtype=np.float64)
    targets = np.asarray(records[0]["initial_targets"], dtype=np.float64)

    for rec in records:
        name = rec["agent"]
        pts = np.asarray(rec["positions"], dtype=np.float64)
        fig.add_trace(
            go.Scatter3d(
                x=pts[:, 0], y=pts[:, 1], z=pts[:, 2],
                mode="lines",
                name=f"{name} (R={rec['reward']:.1f})",
                line=dict(
                    color=COLORS.get(name, "#34495E"),
                    width=4 if name != "Random" else 2,
                    dash="dash" if name == "Random" else "solid",
                ),
            )
        )

    fig.add_trace(
        go.Scatter3d(
            x=[start[0]], y=[start[1]], z=[start[2]],
            mode="markers+text", text=["Inicio"], textposition="top center", name="Inicio",
            marker=dict(size=6, color="black", symbol="diamond"),
        )
    )

    if len(targets) > 0:
        labels = [f"WP{i}" for i in range(1, len(targets) + 1)] if is_waypoints else ["Objetivo"]
        fig.add_trace(
            go.Scatter3d(
                x=targets[:, 0], y=targets[:, 1], z=targets[:, 2],
                mode="markers+text", text=labels, textposition="top center",
                name="Waypoints" if is_waypoints else "Objetivo",
                marker=dict(size=8, color="#F1C40F", line=dict(color="black", width=1)),
            )
        )

    fig.update_layout(
        title=title,
        scene=dict(xaxis_title="X (m)", yaxis_title="Y (m)", zaxis_title="Z (m)"),
        template="plotly_white",
        height=680,
    )
    fig.write_html(out_html)


def run_env_suite(env_id, ppo_path, sac_path, seed, is_waypoints, stem, tag):
    dummy = make_env(env_id, render_mode=None, seed=seed)
    candidates = [("Random", RandomAgent(dummy))]

    if os.path.exists(ppo_path):
        ppo = PPOAgent(dummy)
        ppo.load_model(ppo_path)
        candidates.append(("PPO", ppo))

    if os.path.exists(sac_path):
        sac = SACAgent(dummy)
        sac.load_model(sac_path)
        candidates.append(("SAC", sac))

    dummy.close()

    records = [rollout_trajectory(name, agent, env_id, seed) for name, agent in candidates]

    os.makedirs(TRAJ_DIR, exist_ok=True)
    json_path = os.path.join(TRAJ_DIR, f"traj_{tag}_seed{seed}.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2)

    html_path = os.path.join(TRAJ_DIR, f"traj_{tag}_seed{seed}.html")
    save_plotly_3d(
        records, is_waypoints=is_waypoints,
        title=f"Trayectoria 3D interactiva — {env_id} (seed={seed})",
        out_html=html_path,
    )

    if is_waypoints:
        plot_waypoints_3d(records, seed, stem)
    else:
        plot_hover_3d(records, seed, stem)

    print(f"Actualizada: {os.path.join(FIG_DIR, stem)}.pdf / .png")


def main():
    parser = argparse.ArgumentParser(description="Registra y grafica trayectorias 3D del dron.")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--episode", type=int, default=0)
    parser.add_argument("--ppo-hover", default="models/ppo_quadx.pt")
    parser.add_argument("--sac-hover", default="models/sac_quadx.pt")
    parser.add_argument("--ppo-wp", default="models/ppo_waypoints.pt")
    parser.add_argument("--sac-wp", default="models/sac_waypoints.pt")
    args = parser.parse_args()

    ep_seed = args.seed + args.episode
    run_env_suite(
        "PyFlyt/QuadX-Hover-v4", args.ppo_hover, args.sac_hover,
        ep_seed, is_waypoints=False, stem="fig6_trajectories_hover", tag="hover",
    )
    run_env_suite(
        "PyFlyt/QuadX-Waypoints-v4", args.ppo_wp, args.sac_wp,
        ep_seed, is_waypoints=True, stem="fig7_trajectories_waypoints", tag="waypoints",
    )


if __name__ == "__main__":
    main()