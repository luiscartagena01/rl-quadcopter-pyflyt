import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import itertools
import json
import os
import shutil
import time
import warnings
from datetime import datetime
import numpy as np
from tqdm import tqdm
from agents.sac_agent import SACAgent
from scripts.plot_sweep import plot_sweep
from utils.env_factory import make_env
from utils.helpers import DEFAULT_SEED, SuppressOutput, set_seed

warnings.filterwarnings("ignore", category=UserWarning)


def get_default_workers():
    logical_cores = os.cpu_count() or 4
    return max(1, min(6, logical_cores - 2))


def run_single_experiment(task):
    idx, run_name, params, sweep_dir = task
    warnings.filterwarnings("ignore", category=UserWarning)

    set_seed(params["seed"])
    t0 = time.time()

    with SuppressOutput():
        env = make_env(params["env_id"], render_mode=None, seed=params["seed"])

    agent = SACAgent(env, params=params)
    train_data = agent.train(total_timesteps=params["total_timesteps"], show_progress=False)
    train_rewards = train_data["rewards"]
    eval_rewards = agent.test(total_episodes=params["eval_episodes"], show_progress=False)

    with SuppressOutput():
        env.close()

    elapsed = time.time() - t0
    eval_mean = float(np.mean(eval_rewards))
    eval_std = float(np.std(eval_rewards))
    train_last20 = float(np.mean(train_rewards[-20:])) if train_rewards else float("nan")

    model_path = os.path.join(sweep_dir, f"{run_name}.pt")
    agent.save_model(model_path)

    run_data = {
        "run_name": run_name,
        "params": params,
        "model_path": model_path,
        "elapsed_seconds": round(elapsed, 2),
        "eval_mean": eval_mean,
        "eval_std": eval_std,
        "train_last20_mean": train_last20,
        "train_rewards": train_rewards,
        "train_timesteps": train_data["timesteps"],
        "train_times": train_data["wall_times"],
        "eval_rewards": eval_rewards,
    }
    with open(os.path.join(sweep_dir, f"{run_name}.json"), "w", encoding="utf-8") as f:
        json.dump(run_data, f, indent=2)

    return run_data


def main():
    parser = argparse.ArgumentParser(description="Barrido paralelo de hiperparámetros SAC.")
    parser.add_argument(
        "--workers",
        type=int,
        default=get_default_workers(),
        help="Procesos paralelos simultáneos (por defecto: auto, máx 6).",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=150_000,
        help="Pasos de entrenamiento por configuración (por defecto: 150000).",
    )
    args = parser.parse_args()

    base_params = {
        "env_id": "PyFlyt/QuadX-Hover-v4",
        "algorithm": "SAC",
        "device": "cpu",
        "num_threads": 1,
        "total_timesteps": args.steps,
        "eval_episodes": 20,
        "gamma": 0.99,
        "batch_size": 128,
        "learning_starts": 5000,
        "train_freq": 2,
        "gradient_steps": 1,
        "max_grad_norm": 1.0,
        "hidden_dim": 128,
        "seed": DEFAULT_SEED,
    }

    search_space = {
        "lr": [3e-4, 1e-3],
        "tau": [0.005, 0.02],
        "buffer_size": [100_000, 250_000],
    }

    keys = list(search_space.keys())
    combinations = list(itertools.product(*search_space.values()))

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    sweep_dir = os.path.join("results", "sac_sweep", f"sweep_{timestamp}")
    os.makedirs(sweep_dir, exist_ok=True)

    tasks = []
    for idx, values in enumerate(combinations, start=1):
        combo = dict(zip(keys, values))
        params = {**base_params, **combo}
        run_name = f"run_{idx:02d}_" + "_".join(f"{k}-{v}" for k, v in combo.items())
        tasks.append((idx, run_name, params, sweep_dir))

    print(
        f"Iniciando barrido paralelo SAC: {len(tasks)} configuraciones | "
        f"{args.workers} procesos simultáneos | {args.steps:,} pasos/config -> {sweep_dir}\n"
    )

    t_global = time.time()
    summary = []
    best_eval_mean = -float("inf")
    best_config = None

    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(run_single_experiment, task): task[1] for task in tasks}
        pbar = tqdm(as_completed(futures), total=len(futures), desc="Sweep SAC", ncols=95)

        for future in pbar:
            res = future.result()
            p = res["params"]
            row = {
                "run_name": res["run_name"],
                "lr": p["lr"],
                "tau": p["tau"],
                "buffer_size": p["buffer_size"],
                "eval_mean": round(res["eval_mean"], 2),
                "eval_std": round(res["eval_std"], 2),
                "train_last20": round(res["train_last20_mean"], 2),
                "time_s": round(res["elapsed_seconds"], 1),
            }
            summary.append(row)
            summary_sorted = sorted(summary, key=lambda x: x["eval_mean"], reverse=True)

            with open(os.path.join(sweep_dir, "summary.json"), "w", encoding="utf-8") as f:
                json.dump(summary_sorted, f, indent=2)

            if res["eval_mean"] > best_eval_mean:
                best_eval_mean = res["eval_mean"]
                best_config = res["run_name"]
                os.makedirs("models", exist_ok=True)
                shutil.copy2(res["model_path"], os.path.join("models", "sac_quadx.pt"))
                shutil.copy2(res["model_path"], os.path.join(sweep_dir, "sac_best.pt"))

            pbar.set_postfix({"mejor": f"{best_eval_mean:.1f}"})
            tqdm.write(
                f"Completado: {res['run_name']:<38} | "
                f"Eval: {res['eval_mean']:>7.2f} ± {res['eval_std']:<6.2f} | "
                f"{res['elapsed_seconds']:.1f}s"
            )

    total_min = (time.time() - t_global) / 60.0
    print(f"\n=== RESUMEN FINAL DEL BARRIDO SAC ({total_min:.1f} min totales) ===")
    for rank, row in enumerate(summary_sorted, start=1):
        print(
            f"{rank:2d}. {row['run_name']:<39} | "
            f"Eval: {row['eval_mean']:>7.2f} ± {row['eval_std']:<6.2f} | "
            f"Tiempo: {row['time_s']}s"
        )
    print(f"\nMejor modelo guardado en models/sac_quadx.pt ({best_config}, Eval={best_eval_mean:.2f})")
    plot_sweep(sweep_dir=sweep_dir, show=False)


if __name__ == "__main__":
    main()