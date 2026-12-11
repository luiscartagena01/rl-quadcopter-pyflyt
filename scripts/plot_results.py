import argparse
import os
import json
import numpy as np
import plotly.graph_objects as go


COLORS = [
    ("#636EFA", "#EF553B"),
    ("#00CC96", "#AB63FA"),
    ("#FFA15A", "#19D3F3"),
    ("#FF6692", "#B6E880"),
]


def moving_average(values, window):
    if len(values) < window:
        return np.array(values)
    kernel = np.ones(window) / window
    return np.convolve(values, kernel, mode="valid")


def plot_experiments(json_paths, window=25, x_axis="time"):
    fig = go.Figure()

    for idx, path in enumerate(json_paths):
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        rewards = np.array(data["rewards"], dtype=float)
        raw_color, smooth_color = COLORS[idx % len(COLORS)]
        label_base = f"{data.get('subfolder', 'exp')} ({data.get('time_string', '')})"
        mean_val = data.get("mean_reward", float(np.mean(rewards)))
        std_val = data.get("std_reward", float(np.std(rewards)))

        if x_axis == "time" and "wall_times" in data:
            x_vals = np.array(data["wall_times"], dtype=float) / 60.0
            x_title = "Tiempo de entrenamiento (minutos)"
            x_unit = "min"
        elif x_axis == "timesteps" and "timesteps" in data:
            x_vals = np.array(data["timesteps"], dtype=float)
            x_title = "Pasos de simulación (Timesteps)"
            x_unit = "pasos"
        else:
            x_vals = np.arange(1, len(rewards) + 1)
            x_title = "Episodio"
            x_unit = "ep"

        fig.add_trace(
            go.Scatter(
                x=x_vals,
                y=rewards,
                mode="lines+markers",
                marker=dict(size=4),
                line=dict(width=1, color=raw_color),
                opacity=0.45,
                name=f"{label_base} | μ={mean_val:.2f} ± {std_val:.2f} [Episodio]",
                hovertemplate=f"%{{x:.2f}} {x_unit}<br>Recompensa: %{{y:.2f}}<extra></extra>",
            )
        )

        if len(rewards) >= window:
            smooth_y = moving_average(rewards, window)
            smooth_x = x_vals[window - 1 :]
            fig.add_trace(
                go.Scatter(
                    x=smooth_x,
                    y=smooth_y,
                    mode="lines",
                    line=dict(width=2.5, color=smooth_color),
                    name=f"{label_base} | μ={mean_val:.2f} ± {std_val:.2f} [Media móvil ({window})]",
                    hovertemplate=f"%{{x:.2f}} {x_unit}<br>Media móvil: %{{y:.2f}}<extra></extra>",
                )
            )

        fig.add_hline(
            y=mean_val,
            line_dash="dash",
            line_color="#2A3F5F",
            annotation_text=f"Media {data.get('subfolder', '')}: {mean_val:.2f}",
            annotation_position="top right",
        )

    fig.update_layout(
        title="Resultados de Experimentos RL - PyFlyt QuadX",
        xaxis_title=x_title,
        yaxis_title="Recompensa Total",
        template="plotly_white",
        hovermode="x unified",
        font=dict(size=13),
    )

    os.makedirs("results", exist_ok=True)
    out_html = os.path.join("results", f"comparativa_{x_axis}.html")
    fig.write_html(out_html)
    fig.show()


def main():
    parser = argparse.ArgumentParser(description="Graficar resultados de experimentos RL.")
    parser.add_argument("files", nargs="+", help="Rutas a archivos .json de resultados.")
    parser.add_argument("--window", type=int, default=25, help="Ventana de media móvil.")
    parser.add_argument(
        "--x-axis",
        choices=["time", "timesteps", "episodes"],
        default="time",
        help="Eje horizontal: time (minutos), timesteps (pasos) o episodes.",
    )
    args = parser.parse_args()
    plot_experiments(args.files, window=args.window, x_axis=args.x_axis)


if __name__ == "__main__":
    main()