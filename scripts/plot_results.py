import argparse
import glob
import json
import os
import numpy as np
import plotly.graph_objects as go


def get_latest_json(results_dir="results"):
    """
    Busca el archivo .json más reciente dentro de results/ y sus subcarpetas.
    """
    files = glob.glob(os.path.join(results_dir, "**", "*.json"), recursive=True)
    if not files:
        raise FileNotFoundError(f"No se encontraron archivos JSON en '{results_dir}'.")
    return max(files, key=os.path.getmtime)


def moving_average(values, window=5):
    """
    Calcula la media móvil suavizada. (más agradable a la vista)
    """
    if len(values) < window or window <= 1:
        return values
    return np.convolve(values, np.ones(window) / window, mode="valid")


def plot_experiments(json_paths, window=5, save_html=True):
    """
    Genera una gráfica interactiva con Plotly a partir de uno o varios JSON.
    """
    fig = go.Figure()

    for path in json_paths:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        rewards = data["rewards"]
        episodes = list(range(1, len(rewards) + 1))
        mean_val = data["mean_reward"]
        std_val = data["mean_variance"]

        # Etiqueta limpia: subcarpeta + timestamp
        folder = os.path.basename(os.path.dirname(path))
        label = f"{folder} ({data['time_string']}) | μ={mean_val:.2f} ± {std_val:.2f}"

        # Curva por episodio (semitransparente si hay suavizado)
        fig.add_trace(
            go.Scatter(
                x=episodes,
                y=rewards,
                mode="lines+markers",
                name=f"{label} [Episodio]",
                opacity=0.45 if len(rewards) >= window and window > 1 else 1.0,
            )
        )

        # Curva suavizada (media móvil) si hay suficientes episodios
        if len(rewards) >= window and window > 1:
            smooth = moving_average(rewards, window=window)
            smooth_x = list(range(window, len(rewards) + 1))
            fig.add_trace(
                go.Scatter(
                    x=smooth_x,
                    y=smooth,
                    mode="lines",
                    name=f"{label} [Media móvil ({window})]",
                    line=dict(width=3),
                )
            )

        # Línea horizontal con la media global del experimento
        fig.add_hline(
            y=mean_val,
            line_dash="dash",
            annotation_text=f"Media {folder}: {mean_val:.2f}",
            annotation_position="top right",
        )

    fig.update_layout(
        title="Resultados de Experimentos RL - PyFlyt QuadX",
        xaxis_title="Episodio",
        yaxis_title="Recompensa Total",
        template="plotly_white",
        hovermode="x unified",
    )

    if save_html:
        os.makedirs("results/plots", exist_ok=True)
        out_html = "results/plots/latest_plot.html"
        fig.write_html(out_html)
        print(f"Gráfica guardada en: {out_html}")

    fig.show()


def main():
    parser = argparse.ArgumentParser(description="Visualizar resultados JSON de experimentos RL.")
    parser.add_argument(
        "files",
        nargs="*",
        help="Rutas a archivos JSON. Si se omite, grafica el más reciente.",
    )
    parser.add_argument(
        "--window",
        type=int,
        default=5,
        help="Ventana de media móvil para suavizar curvas (por defecto: 5).",
    )
    args = parser.parse_args()

    json_paths = args.files if args.files else [get_latest_json()]
    print(f"Graficando: {json_paths}")
    plot_experiments(json_paths, window=args.window)


if __name__ == "__main__":
    main()