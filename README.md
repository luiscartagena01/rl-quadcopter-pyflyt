# Control Continuo de Cuadricópteros con RL en PyFlyt (PPO vs. SAC)

Proyecto individual de la asignatura **Introducción a la Inteligencia Artificial** (Grado en Ciencia de Datos e Inteligencia Artificial, Universidad Miguel Hernández de Elche, curso 2026/27).

Implementa desde cero en PyTorch dos algoritmos actor-crítico para control continuo —**PPO** (*Proximal Policy Optimization*) y **SAC** (*Soft Actor-Critic*)—, sin utilizar Stable-Baselines3, y los compara frente a una política aleatoria de referencia (**Random**) sobre dos entornos de física 3D de `PyFlyt`:

- **`PyFlyt/QuadX-Hover-v4`**: estabilización y vuelo estacionario sobre `[0, 0, 1]` m (observación 13D, acción continua 4D en `[-1, 1]`).
- **`PyFlyt/QuadX-Waypoints-v4`**: navegación secuencial por 4 objetivos aleatorios con radio de captura de `0.20` m (observación aplanada 25D mediante `FlattenWaypointsWrapper`, acción continua 4D en `[-1, 1]`).

---

## Hardware de referencia

Todos los entrenamientos, barridos, evaluaciones y registros de trayectoria incluidos en este repositorio se ejecutaron en **CPU**:

- **Procesador:** Intel(R) Core(TM) Ultra 7 355 (8 núcleos / 8 hilos)
- **Memoria RAM:** 15,6 GB
- **PyTorch:** `2.15.0+cpu` | **Semilla fija:** `29526745`

---

## Estructura del repositorio

```text
rl-quadcopter-pyflyt/
├── agents/
│   ├── base_agent.py               # Interfaz común BaseAgent
│   ├── random_agent.py             # Política aleatoria uniforme de referencia
│   ├── ppo_agent.py                # Implementación propia de PPO (GAE + clipping)
│   └── sac_agent.py                # Implementación propia de SAC (doble crítico + alpha auto)
├── configs/
│   ├── ppo_hover.yaml              # Configuración base PPO en Hover
│   ├── sac_hover.yaml              # Configuración base SAC en Hover
│   ├── ppo_hover_best.yaml         # Ganador barrido PPO en Hover (run_10)
│   ├── sac_hover_best.yaml         # Ganador barrido SAC en Hover (run_07)
│   ├── ppo_waypoints.yaml          # Configuración PPO en Waypoints (3M pasos / 3h)
│   └── sac_waypoints.yaml          # Configuración SAC en Waypoints (3M pasos / 3h)
├── models/
│   ├── ppo_quadx.pt                # Modelo final PPO Hover (0.16 MB)
│   ├── sac_quadx.pt                # Modelo final SAC Hover (0.40 MB)
│   ├── ppo_waypoints.pt            # Modelo final PPO Waypoints (0.58 MB)
│   └── sac_waypoints.pt            # Modelo final SAC Waypoints (1.46 MB)
├── results/
│   ├── baseline/                   # Evaluación inicial Random en Hover
│   ├── benchmark/                  # benchmark_hover.json y benchmark_waypoints.json (30 ep.)
│   ├── ppo_sweep/ y sac_sweep/     # Barridos iniciales de Hover usados en fig1..fig4
│   ├── sweeps/                     # Barridos unificados (Hover y Waypoints, scripts/sweep.py)
│   ├── ppo_train/ y ppo_eval/      # Registro completo PPO Waypoints
│   ├── sac_train/ y sac_eval/      # Registro completo SAC Waypoints
│   ├── trajectories/               # Trayectorias 3D crudas (JSON) e interactivas (HTML)
│   ├── figures/                    # Figuras estáticas PDF/PNG para la memoria
│   └── summary_report.json         # Métricas consolidadas y eficiencia en muestras
├── scripts/
│   ├── train.py                    # Entrenamiento desde archivo YAML
│   ├── sweep.py                    # Barrido paralelo unificado (PPO/SAC, Hover/Waypoints)
│   ├── benchmark.py                # Evaluación física determinista (Random, PPO, SAC)
│   ├── watch_agent.py              # Visualización en PyBullet + telemetría Plotly
│   ├── plot_results.py             # Curvas interactivas Plotly de entrenamiento
│   ├── plot_sweep.py               # Curvas y mapas de calor interactivos de barridos
│   ├── generate_report_assets.py   # Generación de fig1..fig5 y summary_report.json
│   └── plot_trajectories.py        # Registro y gráficas 3D (fig6..fig7 + HTML)
├── utils/
│   ├── env_factory.py              # Factoría de entornos y FlattenWaypointsWrapper
│   ├── helpers.py                  # Semillas (DEFAULT_SEED=29526745) y ActiveTimer
│   └── logger.py                   # Guardado de resultados en JSON
├── requirements.txt                # Versiones exactas de dependencias
├── COMANDOS.txt                    # Comandos útiles
└── README.md

============ REPRODUCIR EXPERIMENTOS =========================

- Entrenamiento de los modelos finales (semilla fija 29526745)
python scripts/train.py --config configs/ppo_hover_best.yaml
python scripts/train.py --config configs/sac_hover_best.yaml
python scripts/train.py --config configs/ppo_waypoints.yaml
python scripts/train.py --config configs/sac_waypoints.yaml

- Evaluación determinista oficial (30 episodios/entorno)
python scripts/benchmark.py

- Registro y gráficas de trayectorias 3D
python scripts/plot_trajectories.py