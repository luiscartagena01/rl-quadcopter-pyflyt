from abc import ABC, abstractmethod


class BaseAgent(ABC):
    """Interfaz común para todos los agentes de aprendizaje por refuerzo."""

    def __init__(self, environment, params=None):
        self.env = environment
        self.params = params or {}

    @abstractmethod
    def act(self, obs, deterministic=True):
        """Devuelve una acción dado un vector de observación."""

    def train(self, total_timesteps, show_progress=True):
        """Entrena el agente durante un número de pasos (si aplica)."""
        raise NotImplementedError(f"{self.__class__.__name__} no requiere entrenamiento.")

    @abstractmethod
    def test(self, total_episodes=20, show_progress=True):
        """Evalúa el agente durante N episodios y devuelve las recompensas."""

    def save_model(self, path):
        """Guarda los pesos y parámetros del agente en disco."""
        raise NotImplementedError(f"{self.__class__.__name__} no tiene modelo entrenable.")

    def load_model(self, path):
        """Carga los pesos del agente desde disco."""
        raise NotImplementedError(f"{self.__class__.__name__} no tiene modelo entrenable.")