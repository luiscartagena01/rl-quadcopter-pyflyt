import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import itertools
import json
import math
import os
import shutil
import time
import warnings
from datetime import datetime

import matplotlib
import numpy as np
from tqdm import tqdm

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize

from agents.ppo_agent import PPOAgent
from agents.sac_agent import SACAgent
from utils.env_factory import make_env
from utils.helpers import DEFAULT_SEED, set_seed

warnings.filterwarnings("ignore", category=UserWarning)

SWEEPS_ROOT = os.path.join("results", "sweeps")
FIG_DIR = os.path.join("results", "figures")

EXPERIMENTS = {
    ("ppo", "hover"): {
        "env_id": "PyFlyt/QuadX-Hover-v4",
        "algo_label": "PPO",
        "default_steps": 200_000,
        "ma_window": 25,
        "last_n": 20,
        "best_model_target": os.path.join("models", "ppo_quadx.pt"),
        "base_params": {
            "env_id": "PyFlyt/QuadX-Hover-v4",
            "algorithm": "PPO",
            "device": "cpu",
            "num_threads": 1,
            "gamma": 0.99,
            "gae_lambda": 0.95,
            "vf_coef": 0.5,
            "max_grad_norm": 0.5,
            "rollout_steps": 2048,
            "update_epochs": 10,
            "batch_size": 64,
            "hidden_dim": 128,
        },
        "grid_full": {
            "lr": [1e-4, 3e-4, 1e-3],
            "clip_eps": [0.1, 0.2],
            "ent_coef": [0.0, 0.005],
        },
        "grid_fast": {
            "lr": [3e-4, 1e-3],
            "clip_eps": [0.1, 0.2],
            "ent_coef": [0.005],
        },
    },
    ("sac", "hover"): {
        "env_id": "PyFlyt/QuadX-Hover-v4",
        "algo_label": "SAC",
        "default_steps": 150_000,
        "ma_window": 25,
        "last_n": 20,
        "best_model_target": os.path.join("models", "sac_quadx.pt"),
        "base_params": {
            "env_id": "PyFlyt/QuadX-Hover-v4",
            "algorithm": "SAC",
            "device": "cpu",
            "num_threads": 1,
            "gamma": 0.99,
            "batch_size": 128,
            "learning_starts": 5000,
            "train_freq": 2,
            "gradient_steps": 1,
            "max_grad_norm": 1.0,
            "hidden_dim": 128,
        },
        "grid_full": {
            "lr": [3e-4, 1e-3],
            "tau": [0.005, 0.02],
            "buffer_size": [100_000, 250_000],
        },
        "grid_fast": {
            "lr": [3e-4, 1e-3],
            "tau": [0.005, 0.02],
            "buffer_size": [100_000],
        },
    },
    ("ppo", "waypoints"): {
        "env_id": "PyFlyt/QuadX-Waypoints-v4",
        "algo_label": "PPO",
        "default_steps": 400_000,
        "ma_window": 50,
        "last_n": 50,
        "best_model_target": None,  # Protege el modelo final de 3M pasos
        "base_params": {
            "env_id": "PyFlyt/QuadX-Waypoints-v4",
            "algorithm": "PPO",
            "device": "cpu",
            "num_threads": 1,
            "gamma": 0.995,
            "gae_lambda": 0.95,
            "vf_coef": 0.5,
            "max_grad_norm": 0.5,
            "rollout_steps": 4096,
            "update_epochs": 8,
            "batch_size": 256,
            "hidden_dim": 256,
        },
        "grid_full": {
            "lr": [3e-4, 1e-3],
            "clip_eps": [0.1, 0.2],
            "ent_coef": [0.001, 0.005],
        },
        "grid_fast": {
            "lr": [3e-4, 1e-3],
            "clip_eps": [0.2],
            "ent_coef": [0.001, 0.005],
        },
    },
    ("sac", "waypoints"): {
        "env_id": "PyFlyt/QuadX-Waypoints-v4",
        "algo_label": "SAC",
        "default_steps": 400_000,
        "ma_window": 50,
        "last_n": 50,
        "best_model_target": None,  # Protege el modelo final de 3M pasos
        "base_params": {
            "env_id": "PyFlyt/QuadX-Waypoints-v4",
            "algorithm": "SAC",
            "device": "cpu",
            "num_threads": 1,
            "gamma": 0.995,
            "batch_size": 128,
            "learning_starts": 15_000,
            "train_freq": 3,
            "gradient_steps": 1,
            "max_grad_norm": 1.0,
            "hidden_dim": 256,
        },
        "grid_full": {
            "lr": [3e-4, 1e-3],
            "tau": [0.005, 0.02],
            "buffer_size": [100_000, 350_000],
        },
        "grid_fast": {
            "lr": [3e-4, 1e-3],
            "tau": [0.005, 0.02],
            "buffer_size": [350_000],
        },
    },
}


def get_default_workers():
    logical_cores = os.cpu_count() or 4
    return max(1, min(4, logical_cores - 2))


def format_hp_value(key, val):
    if key == "buffer_size":
        return f"{int(val) // 1000}k" if int(val) % 1000 == 0 else str(int(val))
    return f"{val:g}"


def evaluate_agent(agent, env_id, seed, num_episodes):
    """Evaluación determinista unificada para Hover y Waypoints."""
    env = make_env(env_id, render_mode=None, seed=seed)
    unwrapped = env.unwrapped
    is_waypoints = hasattr(unwrapped, "waypoints")

    rewards = []
    wp_pcts = []
    successes = 0
    crashes = 0

    for ep in range(num_episodes):
        obs, _ = env.reset(seed=seed + ep)
        initial_targets = len(unwrapped.waypoints.targets) if is_waypoints else 0

        done = False
        ep_reward = 0.0
        terminated_flag = False
        env_complete = False
        failed = False

        while not done:
            action = agent.act(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            ep_reward += float(reward)

            if isinstance(info, dict):
                if info.get("env_complete", False):
                    env_complete = True
                if info.get("collision", False) or info.get("out_of_bounds", False):
                    failed = True

            if terminated:
                terminated_flag = True
            done = terminated or truncated

        if is_waypoints:
            remaining = len(unwrapped.waypoints.targets)
            reached = max(0, initial_targets - remaining)
            wp_pct = (reached / initial_targets * 100.0) if initial_targets > 0 else 0.0
            is_success = env_complete or (remaining == 0 and not failed)
            is_crash = bool(terminated_flag and not is_success)
            wp_pcts.append(wp_pct)
        else:
            is_success = not terminated_flag and not failed
            is_crash = bool(terminated_flag or failed)

        rewards.append(ep_reward)
        successes += int(is_success)
        crashes += int(is_crash)

    env.close()

    return {
        "eval_rewards": rewards,
        "eval_mean": float(np.mean(rewards)),
        "eval_std": float(np.std(rewards)),
        "waypoints_pct": float(np.mean(wp_pcts)) if is_waypoints else None,
        "success_rate": float(successes / num_episodes * 100.0),
        "crash_rate": float(crashes / num_episodes * 100.0),
    }


def run_single_experiment(task):
    algo, env_key, run_name, params, last_n, sweep_dir, save_pt = task
    warnings.filterwarnings("ignore", category=UserWarning)

    set_seed(params["seed"])
    t0 = time.time()

    env = make_env(params["env_id"], render_mode=None, seed=params["seed"])
    agent = PPOAgent(env, params=params) if algo == "ppo" else SACAgent(env, params=params)

    train_data = agent.train(total_timesteps=params["total_timesteps"], show_progress=False)
    env.close()

    eval_metrics = evaluate_agent(
        agent=agent,
        env_id=params["env_id"],
        seed=params["seed"],
        num_episodes=params["eval_episodes"],
    )

    elapsed = time.time() - t0
    train_rewards = train_data["rewards"]
    train_last_n = float(np.mean(train_rewards[-last_n:])) if train_rewards else float("nan")
    train_last20 = float(np.mean(train_rewards[-20:])) if train_rewards else float("nan")

    model_path = None
    if save_pt:
        model_path = os.path.join(sweep_dir, f"{run_name}.pt")
        agent.save_model(model_path)

    run_data = {
        "algorithm": params["algorithm"],
        "env_key": env_key,
        "run_name": run_name,
        "params": params,
        "model_path": model_path,
        "elapsed_seconds": round(elapsed, 2),
        "train_last_n": last_n,
        "train_last_n_mean": train_last_n,
        "train_last20_mean": train_last20,
        "train_rewards": train_rewards,
        "train_timesteps": train_data["timesteps"],
        "train_times": train_data["wall_times"],
        **eval_metrics,
    }

    with open(os.path.join(sweep_dir, f"{run_name}.json"), "w", encoding="utf-8") as f:
        json.dump(run_data, f, indent=2)

    return run_data


def moving_average(steps, rewards, window):
    if not rewards:
        return np.array([]), np.array([])
    w = min(window, max(5, len(rewards) // 8))
    if len(rewards) < w:
        return np.asarray(steps, dtype=np.float64) / 1000.0, np.asarray(rewards, dtype=np.float64)
    kernel = np.ones(w, dtype=np.float64) / w
    smooth = np.convolve(np.asarray(rewards, dtype=np.float64), kernel, mode="valid")
    x = np.asarray(steps[w - 1 :], dtype=np.float64) / 1000.0
    return x, smooth


def plot_sweep_figure(all_runs, sweep_dir, algo, env_key, cfg, grid_keys, steps, eval_eps, seed):
    runs_sorted = sorted(all_runs, key=lambda r: r["eval_mean"], reverse=True)
    y_keys = [k for k in grid_keys if k != "lr"]
    is_wp = env_key == "waypoints"

    fig, (ax_curve, ax_hm) = plt.subplots(1, 2, figsize=(12.6, 5.2))
    cmap_lines = plt.get_cmap("tab20")

    for rank, r in enumerate(runs_sorted, start=1):
        p = r["params"]
        x, y = moving_average(r["train_timesteps"], r["train_rewards"], cfg["ma_window"])
        hp_str = ", ".join(f"{k}={format_hp_value(k, p[k])}" for k in grid_keys)
        suffix = f"{r['eval_mean']:.1f}, WP={r['waypoints_pct']:.1f}%" if is_wp else f"{r['eval_mean']:.1f}"
        label = f"#{rank} {hp_str} ({suffix})"
        ax_curve.plot(
            x,
            y,
            color=cmap_lines((rank - 1) % 20),
            linewidth=2.3 if rank <= 3 else 1.2,
            alpha=0.95 if rank <= 3 else 0.55,
            label=label,
        )

    ax_curve.set_title(f"(a) Curvas de aprendizaje (media móvil {cfg['ma_window']} ep.)")
    ax_curve.set_xlabel("Pasos de simulación (k pasos)")
    ax_curve.set_ylabel("Retorno por episodio")
    ax_curve.grid(True, linestyle="--", alpha=0.25)

    x_vals = sorted({r["params"]["lr"] for r in all_runs})
    y_tuples = sorted({tuple(r["params"][k] for k in y_keys) for r in all_runs})
    grid = np.full((len(y_tuples), len(x_vals)), np.nan)
    labels = [["" for _ in x_vals] for _ in y_tuples]

    for r in all_runs:
        p = r["params"]
        ci = x_vals.index(p["lr"])
        ri = y_tuples.index(tuple(p[k] for k in y_keys))
        grid[ri, ci] = r["eval_mean"]
        if is_wp:
            labels[ri][ci] = f"{r['eval_mean']:.1f}\n±{r['eval_std']:.1f}\n({r['waypoints_pct']:.1f}% WP)"
        else:
            labels[ri][ci] = f"{r['eval_mean']:.1f}\n±{r['eval_std']:.1f}"

    vmin = float(np.nanmin(grid))
    vmax = float(np.nanmax(grid))
    if np.isclose(vmin, vmax):
        vmin -= 1.0
        vmax += 1.0

    norm = Normalize(vmin=vmin, vmax=vmax)
    im = ax_hm.imshow(grid, cmap="RdYlGn", norm=norm, aspect="auto")

    for ri in range(len(y_tuples)):
        for ci in range(len(x_vals)):
            if np.isnan(grid[ri, ci]):
                continue
            nv = norm(grid[ri, ci])
            txt_color = "white" if (nv < 0.22 or nv > 0.78) else "#111111"
            ax_hm.text(
                ci,
                ri,
                labels[ri][ci],
                ha="center",
                va="center",
                fontsize=8.6,
                fontweight="bold",
                color=txt_color,
            )

    y_tick_labels = [
        " | ".join(f"{k}={format_hp_value(k, v)}" for k, v in zip(y_keys, tup))
        for tup in y_tuples
    ]
    ax_hm.set_xticks(range(len(x_vals)))
    ax_hm.set_xticklabels([f"{v:g}" for v in x_vals])
    ax_hm.set_yticks(range(len(y_tuples)))
    ax_hm.set_yticklabels(y_tick_labels, fontsize=8.5)
    ax_hm.set_xlabel("lr")
    ax_hm.set_title(f"(b) Evaluación determinista ({eval_eps} ep.)")
    cbar = plt.colorbar(im, ax=ax_hm, fraction=0.046, pad=0.04)
    cbar.set_label("Retorno medio de evaluación")

    ncol = 2 if len(runs_sorted) <= 8 else 3
    n_rows_leg = math.ceil(len(runs_sorted) / ncol)
    bottom_pad = 0.08 + 0.045 * n_rows_leg

    handles, leg_labels = ax_curve.get_legend_handles_labels()
    fig.legend(
        handles,
        leg_labels,
        loc="lower center",
        ncol=ncol,
        fontsize=7.6,
        frameon=True,
        bbox_to_anchor=(0.33, 0.01),
    )

    steps_k = steps // 1000
    fig.suptitle(
        f"Barrido {cfg['algo_label']} en {cfg['env_id']} "
        f"({steps_k}k pasos/config, n=1 semilla: {seed})",
        y=0.98,
        fontsize=12.0,
        fontweight="bold",
    )
    fig.subplots_adjust(left=0.06, right=0.96, top=0.88, bottom=bottom_pad, wspace=0.42)

    os.makedirs(FIG_DIR, exist_ok=True)
    stem = f"sweep_{algo}_{env_key}"
    pdf_fig = os.path.join(FIG_DIR, f"{stem}.pdf")
    png_fig = os.path.join(FIG_DIR, f"{stem}.png")
    fig.savefig(pdf_fig, bbox_inches="tight")
    fig.savefig(png_fig, dpi=300, bbox_inches="tight")
    fig.savefig(os.path.join(sweep_dir, f"{stem}.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)
    return pdf_fig


def run_sweep(algo, env_key, args):
    cfg = EXPERIMENTS[(algo, env_key)]
    steps = args.steps if args.steps is not None else cfg["default_steps"]
    search_space = cfg["grid_full"] if args.grid == "full" else cfg["grid_fast"]
    grid_keys = list(search_space.keys())
    combinations = list(itertools.product(*search_space.values()))

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    sweep_dir = os.path.join(SWEEPS_ROOT, f"{algo}_{env_key}", f"sweep_{timestamp}")
    os.makedirs(sweep_dir, exist_ok=True)

    save_pt = bool(args.save_models or args.save_best)
    tasks = []
    for idx, values in enumerate(combinations, start=1):
        combo = dict(zip(grid_keys, values))
        params = {
            **cfg["base_params"],
            **combo,
            "total_timesteps": steps,
            "eval_episodes": args.eval_episodes,
            "seed": args.seed,
        }
        hp_tag = "_".join(f"{k}-{format_hp_value(k, v)}" for k, v in combo.items())
        run_name = f"run_{idx:02d}_{hp_tag}"
        tasks.append((algo, env_key, run_name, params, cfg["last_n"], sweep_dir, save_pt))

    print(
        f"\n=== BARRIDO {cfg['algo_label']} / {env_key.upper()} ===\n"
        f"Configs: {len(tasks)} ({args.grid}) | Pasos: {steps:,} | "
        f"Workers: {args.workers} | Eval: {args.eval_episodes} ep. -> {sweep_dir}\n"
    )

    t_global = time.time()
    all_runs = []
    summary = []
    best_eval_mean = -float("inf")
    best_run = None

    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(run_single_experiment, t): t[2] for t in tasks}
        pbar = tqdm(
            as_completed(futures),
            total=len(futures),
            desc=f"{cfg['algo_label']} {env_key}",
            ncols=95,
        )

        for future in pbar:
            res = future.result()
            all_runs.append(res)
            p = res["params"]

            row = {
                "run_name": res["run_name"],
                "algorithm": res["algorithm"],
                "env_id": p["env_id"],
                **{k: p[k] for k in grid_keys},
                "eval_mean": round(res["eval_mean"], 2),
                "eval_std": round(res["eval_std"], 2),
                "success_rate": round(res["success_rate"], 2),
                "crash_rate": round(res["crash_rate"], 2),
                "waypoints_pct": round(res["waypoints_pct"], 2) if res["waypoints_pct"] is not None else None,
                "train_last_n": res["train_last_n"],
                "train_last_n_mean": round(res["train_last_n_mean"], 2),
                "time_s": round(res["elapsed_seconds"], 1),
            }
            summary.append(row)
            summary_sorted = sorted(summary, key=lambda x: x["eval_mean"], reverse=True)

            with open(os.path.join(sweep_dir, "summary.json"), "w", encoding="utf-8") as f:
                json.dump(summary_sorted, f, indent=2)

            if res["eval_mean"] > best_eval_mean:
                best_eval_mean = res["eval_mean"]
                best_run = res

            wp_msg = f" | WP={res['waypoints_pct']:>5.1f}%" if res["waypoints_pct"] is not None else ""
            pbar.set_postfix({"mejor": f"{best_eval_mean:.1f}"})
            tqdm.write(
                f"Completado: {res['run_name']:<40} | "
                f"R={res['eval_mean']:>7.2f} ± {res['eval_std']:<6.2f}{wp_msg} | "
                f"Éxito={res['success_rate']:>5.1f}% | {res['elapsed_seconds']/60:.1f} min"
            )

    if args.save_best and best_run and best_run["model_path"]:
        best_local = os.path.join(sweep_dir, f"{algo}_{env_key}_best.pt")
        shutil.copy2(best_run["model_path"], best_local)
        if cfg["best_model_target"]:
            os.makedirs("models", exist_ok=True)
            shutil.copy2(best_run["model_path"], cfg["best_model_target"])
            print(f"Mejor modelo copiado a {cfg['best_model_target']}")
        else:
            print(
                f"Mejor modelo guardado en {best_local} "
                "(no se sobrescribe models/*_waypoints.pt de 3M pasos)."
            )
        if not args.save_models:
            for r in all_runs:
                if r["model_path"] and os.path.exists(r["model_path"]):
                    os.remove(r["model_path"])

    fig_path = plot_sweep_figure(
        all_runs, sweep_dir, algo, env_key, cfg, grid_keys, steps, args.eval_episodes, args.seed
    )
    total_min = (time.time() - t_global) / 60.0

    print(f"\n--- RESUMEN {cfg['algo_label']} / {env_key.upper()} ({total_min:.1f} min) ---")
    for rank, row in enumerate(summary_sorted, start=1):
        hp_str = ", ".join(f"{k}={format_hp_value(k, row[k])}" for k in grid_keys)
        wp_msg = f" | WP={row['waypoints_pct']:>5.1f}%" if row["waypoints_pct"] is not None else ""
        print(
            f"{rank:2d}. {hp_str:<34} | "
            f"R={row['eval_mean']:>7.2f} ± {row['eval_std']:<6.2f}{wp_msg} | "
            f"Éxito={row['success_rate']:>5.1f}% | {row['time_s']}s"
        )
    print(f"Figura: {fig_path} (.png) | JSONs: {sweep_dir}")


def main():
    parser = argparse.ArgumentParser(
        description="Barrido paralelo unificado para PPO/SAC en Hover y Waypoints."
    )
    parser.add_argument("--algo", choices=["ppo", "sac", "all"], required=True)
    parser.add_argument("--env", choices=["hover", "waypoints", "all"], required=True)
    parser.add_argument("--grid", choices=["full", "fast"], default="full")
    parser.add_argument("--steps", type=int, default=None, help="Sobrescribe los pasos por defecto.")
    parser.add_argument("--workers", type=int, default=get_default_workers())
    parser.add_argument("--eval-episodes", type=int, default=20)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--save-models", action="store_true", help="Guarda el .pt de cada configuración.")
    parser.add_argument(
        "--save-best",
        action="store_true",
        help="Guarda el mejor .pt (en Hover actualiza models/*_quadx.pt).",
    )
    args = parser.parse_args()

    algos = ["ppo", "sac"] if args.algo == "all" else [args.algo]
    envs = ["hover", "waypoints"] if args.env == "all" else [args.env]

    for env_key in envs:
        for algo in algos:
            run_sweep(algo, env_key, args)


if __name__ == "__main__":
    main()