import datetime
import json
import os
import numpy as np


def _is_json_serializable(value):
    try:
        json.dumps(value)
        return True
    except (TypeError, OverflowError):
        return False


def save_results(results, params, subfolder="experiment"):
    """Guarda recompensas y cronología (pasos y tiempo real) en JSON."""
    now = datetime.datetime.now()
    time_string = now.strftime("%Y%m%d_%H%M%S")
    out_dir = os.path.join("results", subfolder)
    os.makedirs(out_dir, exist_ok=True)
    filepath = os.path.join(out_dir, f"{time_string}.json")

    if isinstance(results, dict):
        rewards = results["rewards"]
        timesteps = results.get("timesteps")
        wall_times = results.get("wall_times")
    else:
        rewards = results
        timesteps = None
        wall_times = None

    serializable_params = {k: v for k, v in params.items() if _is_json_serializable(v)}
    data = {
        "time_string": time_string,
        "subfolder": subfolder,
        "params": serializable_params,
        "n_episodes": len(rewards),
        "rewards": [float(r) for r in rewards],
        "mean_reward": float(np.mean(rewards)) if rewards else 0.0,
        "std_reward": float(np.std(rewards)) if rewards else 0.0,
    }
    if timesteps is not None:
        data["timesteps"] = [int(t) for t in timesteps]
    if wall_times is not None:
        data["wall_times"] = [float(t) for t in wall_times]

    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)

    return filepath