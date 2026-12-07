import numpy as np
import datetime
import os
import json

def save_results(results, params, subfolder="baseline"):

    """
    Save results as json
    :param results:
    :param params:
    :param subfolder:
    """

    now = datetime.datetime.now()
    time_string = now.strftime("%Y%m%d_%H%M%S")
    experiment_filename = f"results/{subfolder}/{time_string}.json"

    experiment_data = {
        "time_string": time_string,
        "experiment_filename": experiment_filename,
        "params": params,
        "rewards": [float(r) for r in results],
        "mean_reward": float(np.mean(results)),
        "mean_variance": float(np.std(results))
    }

    os.makedirs(f"results/{subfolder}", exist_ok=True)
    with open(experiment_filename, "w") as f:
        json.dump(experiment_data, f, indent=4)