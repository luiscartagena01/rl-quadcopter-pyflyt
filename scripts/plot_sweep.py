import argparse
import glob
import json
import os
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots


def get_latest_sweep_dir(base_dir="results"):
    """Busca la carpeta sweep_* más reciente en results/ppo_sweep o results/sac_sweep."""
    candidates = glob.glob(os.path.join(base_dir, "*_sweep", "sweep_*"))
    if not candidates:
        candidates = glob.glob(os.path.join(base_dir, "sweep_*"))
    valid_dirs = [
        d for d in candidates if os.path.isdir(d) and glob.glob(os.path.join(d, "run_*.json"))
    ]
    if not valid_dirs:
        raise FileNotFoundError(f"No hay barridos completados con resultados en '{base_dir}'.")
    return max(valid_dirs, key=os.path.getmtime)


def detect_swept_params(runs):
    """Detecta automáticamente qué hiperparámetros variaron entre las ejecuciones."""
    ignore_keys = {"seed", "num_threads", "total_timesteps", "eval_episodes", "log_interval", "max_time"}
    all_keys = list(runs[0]["params"].keys())
    swept = []
    for k in all_keys:
        if k in ignore_keys:
            continue
        vals = {str(r["params"].get(k)) for r in runs}
        if len(vals) > 1:
            swept.append(k)

    # Priorizar 'lr' en el eje X si está presente
    if "lr" in swept:
        swept.remove("lr")
        swept.insert(0, "lr")
    return swept


def format_val(v):
    if isinstance(v, float):
        return f"{v:g}"
    if isinstance(v, int) and v >= 10_000 and v % 1000 == 0:
        return f"{v // 1000}k"
    return str(v)


def plot_sweep(sweep_dir=None, window=25, show=True):
    if sweep_dir is None:
        sweep_dir = get_latest_sweep_dir()

    run_files = sorted(glob.glob(os.path.join(sweep_dir, "run_*.json")))
    if not run_files:
        raise FileNotFoundError(f"No se encontraron archivos run_*.json en '{sweep_dir}'.")

    runs = []
    for path in run_files:
        with open(path, "r", encoding="utf-8") as f:
            runs.append(json.load(f))

    runs.sort(key=lambda r: r["eval_mean"], reverse=True)
    swept_keys = detect_swept_params(runs)

    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            f"Curvas de aprendizaje (media móvil {window} ep.)",
            "Mapa de calor — Recompensa en evaluación (μ ± σ)",
        ),
        column_widths=[0.54, 0.46],
        horizontal_spacing=0.11,
    )

    palette = px.colors.qualitative.Dark24
    x_title = "Episodio"

    for idx, run in enumerate(runs):
        p = run["params"]
        rank = f"#{idx + 1}"
        param_desc = " | ".join(f"{k}={format_val(p[k])}" for k in swept_keys)
        legend_label = f"{rank}  {param_desc}"
        color = palette[idx % len(palette)]
        rewards = np.array(run["train_rewards"], dtype=float)

        if "train_times" in run and len(run["train_times"]) == len(rewards):
            x_raw = np.array(run["train_times"], dtype=float) / 60.0
            x_title = "Tiempo de entrenamiento activo (minutos)"
            x_unit = "min"
        elif "train_timesteps" in run and len(run["train_timesteps"]) == len(rewards):
            x_raw = np.array(run["train_timesteps"], dtype=float)
            x_title = "Pasos de simulación (Timesteps)"
            x_unit = "pasos"
        else:
            x_raw = np.arange(1, len(rewards) + 1)
            x_unit = "ep"

        if len(rewards) >= window:
            smooth = np.convolve(rewards, np.ones(window) / window, mode="valid")
            x = x_raw[window - 1 :]
        else:
            smooth = rewards
            x = x_raw

        fig.add_trace(
            go.Scatter(
                x=x,
                y=smooth,
                mode="lines",
                name=legend_label,
                line=dict(width=2.8 if idx == 0 else 1.8, color=color),
                hovertemplate=f"{legend_label}<br>%{{x:.2f}} {x_unit}<br>Recompensa: %{{y:.1f}}<extra></extra>",
            ),
            row=1,
            col=1,
        )

    # Construcción de ejes del Heatmap (X = primer parámetro, Y = combinación del resto)
    if swept_keys:
        x_key = swept_keys[0]
        y_keys = swept_keys[1:]

        x_vals_raw = sorted({r["params"][x_key] for r in runs})
        x_labels = [f"{x_key}={format_val(v)}" for v in x_vals_raw]

        if y_keys:
            y_combos = sorted({tuple(r["params"][k] for k in y_keys) for r in runs})
            y_labels = [
                " | ".join(f"{k}={format_val(v)}" for k, v in zip(y_keys, combo))
                for combo in y_combos
            ]
        else:
            y_combos = [()]
            y_labels = ["Configuración"]

        z_matrix = np.full((len(y_combos), len(x_vals_raw)), np.nan)
        text_matrix = np.full((len(y_combos), len(x_vals_raw)), "", dtype=object)

        for r in runs:
            xi = x_vals_raw.index(r["params"][x_key])
            yi = y_combos.index(tuple(r["params"][k] for k in y_keys)) if y_keys else 0
            z_matrix[yi, xi] = r["eval_mean"]
            text_matrix[yi, xi] = f"{r['eval_mean']:.1f}<br>±{r['eval_std']:.1f}"

        fig.add_trace(
            go.Heatmap(
                z=z_matrix,
                x=x_labels,
                y=y_labels,
                text=text_matrix,
                texttemplate="%{text}",
                textfont=dict(size=12),
                colorscale="RdYlGn",
                colorbar=dict(title="Eval μ", x=1.01, len=0.85),
                hovertemplate="%{y}<br>%{x}<br>Recompensa Eval: %{z:.2f}<extra></extra>",
            ),
            row=1,
            col=2,
        )

    algo_name = runs[0]["params"].get("algorithm", "RL").upper()
    fig.update_xaxes(title_text=x_title, row=1, col=1)
    fig.update_yaxes(title_text="Recompensa acumulada", row=1, col=1)
    fig.update_xaxes(title_text=swept_keys[0] if swept_keys else "", row=1, col=2)

    fig.update_layout(
        title=f"Barrido de Hiperparámetros {algo_name} — {os.path.basename(sweep_dir)}",
        template="plotly_white",
        height=620,
        margin=dict(l=60, r=80, t=85, b=60),
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.16,
            xanchor="left",
            x=0.0,
            title="Ranking (clic para ocultar/mostrar):",
        ),
        hovermode="closest",
    )

    out_path = os.path.join(sweep_dir, "sweep_comparison.html")
    fig.write_html(out_path)
    print(f"Gráfica con Heatmap guardada en: {out_path}")

    if show:
        fig.show()

    return out_path


def main():
    parser = argparse.ArgumentParser(description="Graficar resultados de un barrido con Heatmap.")
    parser.add_argument(
        "sweep_dir",
        nargs="?",
        default=None,
        help="Ruta opcional a la carpeta sweep_* (por defecto usa la última válida).",
    )
    parser.add_argument("--window", type=int, default=25, help="Ventana de media móvil.")
    parser.add_argument("--no-show", action="store_true", help="No abrir la gráfica en el navegador.")
    args = parser.parse_args()

    plot_sweep(sweep_dir=args.sweep_dir, window=args.window, show=not args.no_show)


if __name__ == "__main__":
    main()