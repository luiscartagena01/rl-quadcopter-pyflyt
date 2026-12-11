import random
import time
import numpy as np

DEFAULT_SEED = 29526745


def set_seed(seed=DEFAULT_SEED):
    """Fija las semillas de Python, NumPy y PyTorch para reproducibilidad."""
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class ActiveTimer:
    """Temporizador de entrenamiento inmune a suspensiones del sistema operativo."""

    def __init__(self, max_step_delta=5.0):
        self.max_step_delta = max_step_delta
        self._last = time.perf_counter()
        self.elapsed = 0.0

    def tick(self):
        now = time.perf_counter()
        delta = now - self._last
        self._last = now
        if delta > 0.0:
            self.elapsed += min(delta, self.max_step_delta)
        return self.elapsed


class SuppressOutput:
    """Context manager seguro en Windows (PyFlyt limpia su propia salida en consola)."""

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False