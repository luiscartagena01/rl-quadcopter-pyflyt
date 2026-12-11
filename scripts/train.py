import argparse
import os
import warnings
import yaml
from agents.ppo_agent import PPOAgent
from agents.sac_agent import SACAgent
from utils.env_factory import make_env
from utils.helpers import DEFAULT_SEED, SuppressOutput, set_seed
from utils.logger import save_results

warnings.filterwarnings("ignore", category=UserWarning)

AGENT_REGISTRY = {
    "PPO": PPOAgent,
    "SAC": SACAgent,
}


def load_config(config_path):
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def main():
    parser = argparse.ArgumentParser(description="Entrenar agente RL desde configuración YAML.")
    parser.add_argument(
        "--config",
        required=True,
        help="Ruta al archivo YAML (ej. configs/ppo_hover.yaml o configs/sac_hover.yaml).",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Ruta opcional para el modelo .pt (por defecto: models/<algo>_quadx.pt).",
    )
    args = parser.parse_args()

    params = load_config(args.config)
    algo = params["algorithm"].upper()
    if algo not in AGENT_REGISTRY:
        raise ValueError(f"Algoritmo '{algo}' no soportado. Opciones: {list(AGENT_REGISTRY)}")

    seed = params.get("seed", DEFAULT_SEED)
    params["seed"] = seed
    output_path = args.output or os.path.join("models", f"{algo.lower()}_quadx.pt")
    set_seed(seed)

    with SuppressOutput():
        env = make_env(params["env_id"], render_mode=None, seed=seed)

    agent = AGENT_REGISTRY[algo](env, params=params)
    try:
        train_data = agent.train(
            total_timesteps=params["total_timesteps"],
            max_time=params.get("max_time"),
        )
    except KeyboardInterrupt:
        print("\nEntrenamiento cancelado manualmente.")
        try:
            with SuppressOutput():
                env.close()
        except Exception:
            pass
        return

    agent.save_model(output_path)
    eval_rewards = agent.test(total_episodes=params.get("eval_episodes", 20))

    with SuppressOutput():
        env.close()

    algo_tag = algo.lower()
    save_results(train_data, params, subfolder=f"{algo_tag}_train")
    save_results(eval_rewards, params, subfolder=f"{algo_tag}_eval")
    print(f"Modelo guardado en: {output_path}")


if __name__ == "__main__":
    main()