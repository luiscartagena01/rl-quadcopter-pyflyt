import glob
import json
import os
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "legend.fontsize": 8.5,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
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

FIG_DIR = os.path.join("results", "figures")


def moving_average(values, window):
    arr = np.asarray(values, dtype=float)
    if len(arr) < window:
        return arr
    kernel = np.ones(window) / float(window)
    return np.convolve(arr, kernel, mode="valid")


def format_val(v):
    if isinstance(v, float):
        return f"{v:g}"
    if isinstance(v, int) and v >= 10_000 and v % 1000 == 0:
        return f"{v // 1000}k"
    return str(v)


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_fig(fig, stem):
    os.makedirs(FIG_DIR, exist_ok=True)
    fig.savefig(os.path.join(FIG_DIR, f"{stem}.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(FIG_DIR, f"{stem}.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def get_single_sweep_dir(pattern):
    dirs = [d for d in sorted(glob.glob(pattern)) if os.path.isdir(d)]
    if not dirs:
        raise FileNotFoundError(f"No se encontró carpeta de barrido para: {pattern}")
    return dirs[-1]


def load_best_sweep_run(sweep_dir):
    run_files = sorted(glob.glob(os.path.join(sweep_dir, "run_*.json")))
    if not run_files:
        raise FileNotFoundError(f"No hay archivos run_*.json en: {sweep_dir}")
    runs = [load_json(p) for p in run_files]
    runs.sort(key=lambda r: r["eval_mean"], reverse=True)
    return runs[0], runs


def detect_swept_params(runs):
    ignore = {"seed", "num_threads", "total_timesteps", "eval_episodes", "log_interval", "max_time"}
    swept = []
    for k in runs[0]["params"].keys():
        if k in ignore:
            continue
        if len({str(r["params"].get(k)) for r in runs}) > 1:
            swept.append(k)
    if "lr" in swept:
        swept.remove("lr")
        swept.insert(0, "lr")
    return swept


def compute_sample_efficiency(timesteps, rewards, thresholds, window=25):
    arr_r = np.asarray(rewards, dtype=float)
    arr_t = np.asarray(timesteps, dtype=float)
    if len(arr_r) < window:
        smooth_r = arr_r
        smooth_t = arr_t
        offset = 1
    else:
        smooth_r = moving_average(arr_r, window)
        smooth_t = arr_t[window - 1 :]
        offset = window

    out = {}
    for th in thresholds:
        hits = np.where(smooth_r >= th)[0]
        if len(hits) > 0:
            idx = int(hits[0])
            out[str(th)] = {"steps": int(smooth_t[idx]), "episode": int(idx + offset)}
        else:
            out[str(th)] = None
    return out


def plot_learning_curves(env_label, ppo_curve, sac_curve, random_row, seed, window, stem, step_div=1000.0, step_unit="k pasos"):
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3), sharey=True)

    series = [("PPO", ppo_curve), ("SAC", sac_curve)]
    for ax, x_key, x_label, div in [
        (axes[0], "timesteps", f"Pasos de simulación ({step_unit})", step_div),
        (axes[1], "times_min", "Tiempo de entrenamiento activo (min)", 1.0),
    ]:
        for name, c in series:
            x = np.asarray(c[x_key], dtype=float) / div
            y = np.asarray(c["rewards"], dtype=float)
            ax.plot(x, y, color=COLORS[name], alpha=0.14, linewidth=0.7)
            if len(y) >= window:
                sy = moving_average(y, window)
                sx = x[window - 1 :]
                ax.plot(
                    sx,
                    sy,
                    color=COLORS[name],
                    linewidth=2.2,
                    label=f"{name} (media móvil {window} ep., n=1 semilla: {seed})",
                )
            else:
                ax.plot(
                    x,
                    y,
                    color=COLORS[name],
                    linewidth=2.2,
                    label=f"{name} (n=1 semilla: {seed})",
                )

        r_mean = random_row["reward_mean"]
        r_std = random_row["reward_std"]
        ax.axhline(
            r_mean,
            color=COLORS["Random"],
            linestyle="--",
            linewidth=1.8,
            label=f"Baseline Random (μ={r_mean:.1f} ± {r_std:.1f}, {random_row['episodes']} ep.)",
        )
        ax.axhspan(r_mean - r_std, r_mean + r_std, color=COLORS["Random"], alpha=0.12)
        ax.set_xlabel(x_label)

    axes[0].set_ylabel("Retorno por episodio (recompensa acumulada)")
    axes[0].set_title("(a) Aprendizaje frente a pasos de simulación")
    axes[1].set_title("(b) Aprendizaje frente a tiempo real en CPU")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.14), frameon=True)
    fig.suptitle(f"Curvas de aprendizaje — {env_label} (n=1 semilla: {seed})", y=1.02, fontweight="bold")
    fig.tight_layout()
    save_fig(fig, stem)


def plot_sweep(runs, algo_name, window, stem):
    swept_keys = detect_swept_params(runs)
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.8), gridspec_kw={"width_ratios": [1.22, 1.0]})

    cmap_lines = plt.get_cmap("tab20")
    ax_l = axes[0]
    for idx, run in enumerate(runs):
        p = run["params"]
        desc = ", ".join(f"{k}={format_val(p[k])}" for k in swept_keys)
        label = f"#{idx+1} {desc} ({run['eval_mean']:.1f})"
        x = np.asarray(run["train_timesteps"], dtype=float) / 1000.0
        y = np.asarray(run["train_rewards"], dtype=float)
        if len(y) >= window:
            sy = moving_average(y, window)
            sx = x[window - 1 :]
        else:
            sy, sx = y, x
        is_top = idx < 3
        ax_l.plot(
            sx,
            sy,
            color=cmap_lines(idx % 20),
            linewidth=2.3 if is_top else 1.2,
            alpha=0.95 if is_top else 0.55,
            zorder=10 - idx if is_top else 1,
            label=label,
        )

    seed = runs[0]["params"].get("seed", "?")
    steps_k = runs[0]["params"].get("total_timesteps", 0) // 1000
    ax_l.set_xlabel("Pasos de simulación (k pasos)")
    ax_l.set_ylabel("Retorno por episodio (recompensa acumulada)")
    ax_l.set_title(f"(a) Curvas de aprendizaje (media móvil {window} ep.)")
    ax_l.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, fontsize=7.6, frameon=True)

    # Heatmap
    ax_h = axes[1]
    x_key = swept_keys[0]
    y_keys = swept_keys[1:]
    x_vals = sorted({r["params"][x_key] for r in runs})
    y_combos = sorted({tuple(r["params"][k] for k in y_keys) for r in runs}) if y_keys else [()]

    z = np.full((len(y_combos), len(x_vals)), np.nan)
    s_mat = np.full((len(y_combos), len(x_vals)), np.nan)
    for r in runs:
        xi = x_vals.index(r["params"][x_key])
        yi = y_combos.index(tuple(r["params"][k] for k in y_keys)) if y_keys else 0
        z[yi, xi] = r["eval_mean"]
        s_mat[yi, xi] = r["eval_std"]

    vmin, vmax = np.nanmin(z), np.nanmax(z)
    im = ax_h.imshow(z, cmap="RdYlGn", aspect="auto", vmin=vmin, vmax=vmax)
    cbar = fig.colorbar(im, ax=ax_h, fraction=0.046, pad=0.04)
    cbar.set_label("Retorno medio de evaluación")

    ax_h.set_xticks(np.arange(len(x_vals)))
    ax_h.set_xticklabels([format_val(v) for v in x_vals])
    ax_h.set_xlabel(x_key)

    ax_h.set_yticks(np.arange(len(y_combos)))
    if y_keys:
        ax_h.set_yticklabels(
            [" | ".join(f"{k}={format_val(v)}" for k, v in zip(y_keys, c)) for c in y_combos],
            fontsize=8,
        )
    else:
        ax_h.set_yticklabels(["Única"])

    span = max(vmax - vmin, 1e-6)
    for yi in range(len(y_combos)):
        for xi in range(len(x_vals)):
            val = z[yi, xi]
            if np.isnan(val):
                continue
            norm = (val - vmin) / span
            txt_color = "black" if 0.25 < norm < 0.78 else "white"
            ax_h.text(
                xi,
                yi,
                f"{val:.1f}\n±{s_mat[yi, xi]:.1f}",
                ha="center",
                va="center",
                color=txt_color,
                fontsize=8.3,
                fontweight="bold" if val == vmax else "normal",
            )

    ax_h.set_title("(b) Mapa de calor — Evaluación determinista (20 ep.)")
    ax_h.grid(False)

    fig.suptitle(
        f"Barrido de hiperparámetros {algo_name} en PyFlyt/QuadX-Hover-v4 ({steps_k}k pasos, n=1 semilla: {seed})",
        y=1.01,
        fontweight="bold",
    )
    fig.tight_layout()
    save_fig(fig, stem)


def _annotate_bars(ax, rects, values, errs, fmt, min_pad=0.03):
    y_lo, y_hi = ax.get_ylim()
    rng = max(y_hi - y_lo, 1e-6)
    for rect, val, err in zip(rects, values, errs):
        xc = rect.get_x() + rect.get_width() / 2.0
        if val >= 0:
            y_pos = val + err + rng * min_pad
            ax.text(xc, y_pos, fmt.format(val), ha="center", va="bottom", fontsize=7.8, fontweight="bold")
        else:
            y_pos = val - err - rng * min_pad
            ax.text(xc, y_pos, fmt.format(val), ha="center", va="top", fontsize=7.8, fontweight="bold")


def plot_benchmark_grid(hover_bench, wp_bench, stem):
    fig, axes = plt.subplots(2, 4, figsize=(13.6, 6.6))
    rows = [("QuadX-Hover-v4 (30 ep. det.)", hover_bench, False), ("QuadX-Waypoints-v4 (30 ep. det.)", wp_bench, True)]

    for r_idx, (env_title, data, is_wp) in enumerate(rows):
        agents = [d["agent"] for d in data]
        colors = [COLORS.get(a, "#34495E") for a in agents]
        x = np.arange(len(agents))

        # Col 0: Reward
        ax = axes[r_idx, 0]
        vals = [d["reward_mean"] for d in data]
        errs = [d["reward_std"] for d in data]
        rects = ax.bar(x, vals, yerr=errs, capsize=3.5, color=colors, edgecolor="black", linewidth=0.6)
        lo = min(v - e for v, e in zip(vals, errs))
        hi = max(v + e for v, e in zip(vals, errs))
        pad = (hi - lo) * 0.22
        ax.set_ylim(min(lo - pad, -20.0), hi + pad)
        ax.axhline(0, color="black", linewidth=0.7)
        _annotate_bars(ax, rects, vals, errs, "{:.1f}", min_pad=0.025)
        ax.set_xticks(x)
        ax.set_xticklabels(agents)
        ax.set_ylabel(f"{env_title}\nRetorno (μ ± σ)" if r_idx == 0 else f"{env_title}\nRetorno (μ ± σ)")
        if r_idx == 0:
            ax.set_title("Retorno de evaluación (↑)")

        # Col 1: Success rate (+ WPs% in Waypoints)
        ax = axes[r_idx, 1]
        if not is_wp:
            vals = [d["success_rate"] for d in data]
            rects = ax.bar(x, vals, color=colors, edgecolor="black", linewidth=0.6)
            ax.set_ylim(0, 118)
            _annotate_bars(ax, rects, vals, [0] * len(vals), "{:.0f}%", min_pad=0.025)
            ax.set_ylabel("Porcentaje (%)")
            ax.set_title("Tasa de éxito (%) (↑)")
        else:
            w = 0.36
            succ = [d["success_rate"] for d in data]
            wps = [d["waypoints_pct"] for d in data]
            r1 = ax.bar(x - w / 2, succ, width=w, color=colors, edgecolor="black", linewidth=0.6)
            r2 = ax.bar(
                x + w / 2,
                wps,
                width=w,
                color=colors,
                alpha=0.55,
                hatch="///",
                edgecolor="black",
                linewidth=0.6,
            )
            ax.set_ylim(0, max(35.0, max(wps) * 1.38))
            _annotate_bars(ax, r1, succ, [0] * len(succ), "{:.1f}%", min_pad=0.03)
            _annotate_bars(ax, r2, wps, [0] * len(wps), "{:.1f}%", min_pad=0.03)
            ax.set_ylabel("Porcentaje (%)")
            ax.legend(
                handles=[
                    Patch(facecolor="#B0B0B0", edgecolor="black", label="Éxito 4/4"),
                    Patch(facecolor="#B0B0B0", alpha=0.55, hatch="///", edgecolor="black", label="% Waypoints"),
                ],
                loc="upper left",
                fontsize=7.2,
                frameon=True,
            )
        ax.set_xticks(x)
        ax.set_xticklabels(agents)

        # Col 2: RMSE cm
        ax = axes[r_idx, 2]
        vals = [d["rmse_cm_mean"] for d in data]
        errs = [d["rmse_cm_std"] for d in data]
        rects = ax.bar(x, vals, yerr=errs, capsize=3.5, color=colors, edgecolor="black", linewidth=0.6)
        hi = max(v + e for v, e in zip(vals, errs))
        ax.set_ylim(0, hi * 1.24)
        _annotate_bars(ax, rects, vals, errs, "{:.1f}", min_pad=0.025)
        ax.set_xticks(x)
        ax.set_xticklabels(agents)
        ax.set_ylabel("Error RMSE (cm)")
        if r_idx == 0:
            ax.set_title("RMSE al objetivo en cm (↓)")

        # Col 3: Smoothness ||Δa||
        ax = axes[r_idx, 3]
        vals = [d["smoothness_mean"] for d in data]
        errs = [d["smoothness_std"] for d in data]
        rects = ax.bar(x, vals, yerr=errs, capsize=3.5, color=colors, edgecolor="black", linewidth=0.6)
        hi = max(v + e for v, e in zip(vals, errs))
        ax.set_ylim(0, hi * 1.24)
        _annotate_bars(ax, rects, vals, errs, "{:.2f}", min_pad=0.025)
        ax.set_xticks(x)
        ax.set_xticklabels(agents)
        ax.set_ylabel("||Δa|| medio por paso")
        if r_idx == 0:
            ax.set_title("Suavidad de actuación ||Δa|| (↓)")

    fig.suptitle(
        "Comparativa física determinista de los mejores modelos (Random vs. PPO vs. SAC, 30 ep./entorno)",
        y=1.02,
        fontweight="bold",
    )
    fig.tight_layout()
    save_fig(fig, stem)


def main():
    ppo_sweep_dir = get_single_sweep_dir(os.path.join("results", "ppo_sweep", "sweep_*"))
    sac_sweep_dir = get_single_sweep_dir(os.path.join("results", "sac_sweep", "sweep_*"))

    ppo_hover_best, ppo_sweep_runs = load_best_sweep_run(ppo_sweep_dir)
    sac_hover_best, sac_sweep_runs = load_best_sweep_run(sac_sweep_dir)

    ppo_wp_path = sorted(glob.glob(os.path.join("results", "ppo_train", "*.json")))[-1]
    sac_wp_path = sorted(glob.glob(os.path.join("results", "sac_train", "*.json")))[-1]
    ppo_wp = load_json(ppo_wp_path)
    sac_wp = load_json(sac_wp_path)

    hover_bench = load_json(os.path.join("results", "benchmark", "benchmark_hover.json"))
    wp_bench = load_json(os.path.join("results", "benchmark", "benchmark_waypoints.json"))

    hover_random = next(r for r in hover_bench if r["agent"] == "Random")
    wp_random = next(r for r in wp_bench if r["agent"] == "Random")
    seed = ppo_hover_best["params"].get("seed", 29526745)

    # 1. Curvas de aprendizaje conjuntas con baseline
    plot_learning_curves(
        env_label="PyFlyt/QuadX-Hover-v4",
        ppo_curve={
            "timesteps": ppo_hover_best["train_timesteps"],
            "times_min": np.asarray(ppo_hover_best["train_times"]) / 60.0,
            "rewards": ppo_hover_best["train_rewards"],
        },
        sac_curve={
            "timesteps": sac_hover_best["train_timesteps"],
            "times_min": np.asarray(sac_hover_best["train_times"]) / 60.0,
            "rewards": sac_hover_best["train_rewards"],
        },
        random_row=hover_random,
        seed=seed,
        window=25,
        stem="fig1_learning_curves_hover",
        step_div=1000.0,
        step_unit="k pasos",
    )

    plot_learning_curves(
        env_label="PyFlyt/QuadX-Waypoints-v4",
        ppo_curve={
            "timesteps": ppo_wp["timesteps"],
            "times_min": np.asarray(ppo_wp["wall_times"]) / 60.0,
            "rewards": ppo_wp["rewards"],
        },
        sac_curve={
            "timesteps": sac_wp["timesteps"],
            "times_min": np.asarray(sac_wp["wall_times"]) / 60.0,
            "rewards": sac_wp["rewards"],
        },
        random_row=wp_random,
        seed=ppo_wp["params"].get("seed", seed),
        window=100,
        stem="fig2_learning_curves_waypoints",
        step_div=1e6,
        step_unit="M pasos",
    )

    # 2. Barridos de hiperparámetros (curvas + heatmap)
    plot_sweep(ppo_sweep_runs, "PPO", window=25, stem="fig3_sweep_ppo")
    plot_sweep(sac_sweep_runs, "SAC", window=25, stem="fig4_sweep_sac")

    # 3. Benchmark comparativo final (2 entornos x 4 métricas)
    plot_benchmark_grid(hover_bench, wp_bench, stem="fig5_benchmark_comparison")

    # 4. Resumen cuantitativo consolidado (eficiencia de muestras, tiempos y tablas)
    summary_report = {
        "best_models": {
            "PPO_Hover": {
                "source_json": ppo_hover_best["run_name"],
                "params": ppo_hover_best["params"],
                "episodes_trained": len(ppo_hover_best["train_rewards"]),
                "final_steps": int(ppo_hover_best["train_timesteps"][-1]),
                "elapsed_min": round(ppo_hover_best["elapsed_seconds"] / 60.0, 2),
                "eval_20ep_mean": round(ppo_hover_best["eval_mean"], 2),
                "eval_20ep_std": round(ppo_hover_best["eval_std"], 2),
                "sample_efficiency_ma25": compute_sample_efficiency(
                    ppo_hover_best["train_timesteps"], ppo_hover_best["train_rewards"], [0, 500, 800, 900], window=25
                ),
            },
            "SAC_Hover": {
                "source_json": sac_hover_best["run_name"],
                "params": sac_hover_best["params"],
                "episodes_trained": len(sac_hover_best["train_rewards"]),
                "final_steps": int(sac_hover_best["train_timesteps"][-1]),
                "elapsed_min": round(sac_hover_best["elapsed_seconds"] / 60.0, 2),
                "eval_20ep_mean": round(sac_hover_best["eval_mean"], 2),
                "eval_20ep_std": round(sac_hover_best["eval_std"], 2),
                "sample_efficiency_ma25": compute_sample_efficiency(
                    sac_hover_best["train_timesteps"], sac_hover_best["train_rewards"], [0, 500, 800, 900], window=25
                ),
            },
            "PPO_Waypoints": {
                "source_json": os.path.basename(ppo_wp_path),
                "params": ppo_wp["params"],
                "episodes_trained": len(ppo_wp["rewards"]),
                "final_steps": int(ppo_wp["timesteps"][-1]),
                "elapsed_min": round(ppo_wp["wall_times"][-1] / 60.0, 2),
                "sample_efficiency_ma100": compute_sample_efficiency(
                    ppo_wp["timesteps"], ppo_wp["rewards"], [0, 100, 200], window=100
                ),
            },
            "SAC_Waypoints": {
                "source_json": os.path.basename(sac_wp_path),
                "params": sac_wp["params"],
                "episodes_trained": len(sac_wp["rewards"]),
                "final_steps": int(sac_wp["timesteps"][-1]),
                "elapsed_min": round(sac_wp["wall_times"][-1] / 60.0, 2),
                "sample_efficiency_ma100": compute_sample_efficiency(
                    sac_wp["timesteps"], sac_wp["rewards"], [0, 100, 200], window=100
                ),
            },
        },
        "hover_benchmark_30ep": hover_bench,
        "waypoints_benchmark_30ep": wp_bench,
    }

    summary_path = os.path.join("results", "summary_report.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary_report, f, indent=2)

    print(f"Figuras PDF/PNG generadas en: {FIG_DIR}")
    for fname in sorted(os.listdir(FIG_DIR)):
        print(f"  - {fname}")
    print(f"\nResumen consolidado guardado en: {summary_path}\n")

    print("=== EFICIENCIA DE MUESTRAS Y COSTE (MEJORES MODELOS) ===")
    for key, info in summary_report["best_models"].items():
        eff = info.get("sample_efficiency_ma25") or info.get("sample_efficiency_ma100")
        print(
            f"{key:<14} | pasos={info['final_steps']:>9,} | ep={info['episodes_trained']:>6,} "
            f"| tiempo={info['elapsed_min']:>6.2f} min | umbrales={eff}"
        )


if __name__ == "__main__":
    main()