import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal
from agents.base_agent import BaseAgent
from utils.helpers import ActiveTimer, SuppressOutput

LOG_STD_MIN = -20
LOG_STD_MAX = 2


class ReplayBuffer:
    """Buffer circular preasignado en NumPy para almacenamiento rápido de transiciones."""

    def __init__(self, obs_dim, act_dim, capacity=250_000):
        self.capacity = capacity
        self.ptr = 0
        self.size = 0

        self.obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.next_obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.actions = np.zeros((capacity, act_dim), dtype=np.float32)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.terminateds = np.zeros(capacity, dtype=np.float32)

    def add(self, obs, action, reward, next_obs, terminated):
        self.obs[self.ptr] = obs
        self.actions[self.ptr] = action
        self.rewards[self.ptr] = reward
        self.next_obs[self.ptr] = next_obs
        self.terminateds[self.ptr] = float(terminated)

        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size, device):
        idx = np.random.randint(0, self.size, size=batch_size)
        return (
            torch.as_tensor(self.obs[idx], device=device),
            torch.as_tensor(self.actions[idx], device=device),
            torch.as_tensor(self.rewards[idx], device=device).unsqueeze(-1),
            torch.as_tensor(self.next_obs[idx], device=device),
            torch.as_tensor(self.terminateds[idx], device=device).unsqueeze(-1),
        )


class SquashedGaussianActor(nn.Module):
    """Política estocástica acotada a [-1, 1] mediante tanh con reparametrización."""

    def __init__(self, obs_dim, act_dim, hidden_dim=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.mean_layer = nn.Linear(hidden_dim, act_dim)
        self.log_std_layer = nn.Linear(hidden_dim, act_dim)

    def forward(self, obs):
        h = self.net(obs)
        mean = self.mean_layer(h)
        log_std = torch.clamp(self.log_std_layer(h), LOG_STD_MIN, LOG_STD_MAX)
        return mean, log_std

    def sample(self, obs):
        mean, log_std = self(obs)
        std = log_std.exp()
        normal = Normal(mean, std)
        z = normal.rsample()
        action = torch.tanh(z)

        log_prob = normal.log_prob(z) - torch.log(1.0 - action.pow(2) + 1e-6)
        log_prob = log_prob.sum(dim=-1, keepdim=True)
        return action, log_prob, torch.tanh(mean)


class TwinQCritic(nn.Module):
    """Doble red Crítico Q1(s, a) y Q2(s, a) para mitigar sobreestimación."""

    def __init__(self, obs_dim, act_dim, hidden_dim=128):
        super().__init__()
        self.q1 = nn.Sequential(
            nn.Linear(obs_dim + act_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )
        self.q2 = nn.Sequential(
            nn.Linear(obs_dim + act_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, obs, action):
        sa = torch.cat([obs, action], dim=-1)
        return self.q1(sa), self.q2(sa)


class SACAgent(BaseAgent):
    """Agente SAC (Soft Actor-Critic) para control continuo."""

    def __init__(self, environment, params=None):
        super().__init__(environment, params)

        self.obs_dim = environment.observation_space.shape[0]
        self.act_dim = environment.action_space.shape[0]

        req_device = self.params.get("device", "auto")
        if req_device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(req_device)

        if self.device.type == "cpu":
            torch.set_num_threads(self.params.get("num_threads", 4))

        self.lr = self.params.get("lr", 3e-4)
        self.gamma = self.params.get("gamma", 0.99)
        self.tau = self.params.get("tau", 0.005)
        self.batch_size = self.params.get("batch_size", 128)
        self.buffer_size = self.params.get("buffer_size", 250_000)
        self.learning_starts = self.params.get("learning_starts", 5_000)
        self.train_freq = self.params.get("train_freq", 2)
        self.gradient_steps = self.params.get("gradient_steps", 1)
        self.max_grad_norm = self.params.get("max_grad_norm", 1.0)
        self.log_interval = self.params.get("log_interval", 10_000)
        self.hidden_dim = self.params.get("hidden_dim", 128)

        self.actor = SquashedGaussianActor(self.obs_dim, self.act_dim, self.hidden_dim).to(self.device)
        self.critic = TwinQCritic(self.obs_dim, self.act_dim, self.hidden_dim).to(self.device)
        self.critic_target = TwinQCritic(self.obs_dim, self.act_dim, self.hidden_dim).to(self.device)
        self.critic_target.load_state_dict(self.critic.state_dict())

        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=self.lr)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=self.lr)

        self.target_entropy = -float(self.act_dim)
        self.log_alpha = torch.zeros(1, requires_grad=True, device=self.device)
        self.alpha_optimizer = torch.optim.Adam([self.log_alpha], lr=self.lr)

        self.buffer = ReplayBuffer(self.obs_dim, self.act_dim, capacity=self.buffer_size)

    @property
    def alpha(self):
        return self.log_alpha.exp()

    @torch.no_grad()
    def act(self, obs, deterministic=True):
        """Selecciona una acción determinista (evaluación) o estocástica (exploración)."""
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        if deterministic:
            _, _, action = self.actor.sample(obs_t)
        else:
            action, _, _ = self.actor.sample(obs_t)
        return np.clip(action.squeeze(0).cpu().numpy(), -1.0, 1.0)

    def _update(self):
        """Actualiza Críticos, Actor, Temperatura alpha y Redes Objetivo."""
        obs, actions, rewards, next_obs, terminateds = self.buffer.sample(
            self.batch_size, self.device
        )

        with torch.no_grad():
            next_actions, next_log_prob, _ = self.actor.sample(next_obs)
            q1_next, q2_next = self.critic_target(next_obs, next_actions)
            min_q_next = torch.min(q1_next, q2_next) - self.alpha * next_log_prob
            q_target = rewards + self.gamma * (1.0 - terminateds) * min_q_next

        q1, q2 = self.critic(obs, actions)
        critic_loss = F.mse_loss(q1, q_target) + F.mse_loss(q2, q_target)

        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
        self.critic_optimizer.step()

        new_actions, log_prob, _ = self.actor.sample(obs)
        q1_new, q2_new = self.critic(obs, new_actions)
        min_q_new = torch.min(q1_new, q2_new)
        actor_loss = (self.alpha.detach() * log_prob - min_q_new).mean()

        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
        self.actor_optimizer.step()

        alpha_loss = -(self.log_alpha * (log_prob + self.target_entropy).detach()).mean()

        self.alpha_optimizer.zero_grad()
        alpha_loss.backward()
        self.alpha_optimizer.step()

        with torch.no_grad():
            for param, target_param in zip(
                self.critic.parameters(), self.critic_target.parameters()
            ):
                target_param.data.mul_(1.0 - self.tau)
                target_param.data.add_(self.tau * param.data)

    def train(self, total_timesteps=150_000, max_time=None, show_progress=True):
        """Entrena el agente SAC y registra recompensas, pasos y tiempo activo."""
        episode_rewards = []
        episode_timesteps = []
        episode_times = []
        current_ep_reward = 0.0

        with SuppressOutput():
            obs, _ = self.env.reset()

        timer = ActiveTimer()
        final_step = 0

        if show_progress:
            limit_str = f" | Límite: {max_time}s" if max_time else ""
            print(
                f"\r--- Entrenando SAC ({self.device}) | Pasos máx: {total_timesteps:,}{limit_str} ---",
                flush=True,
            )

        for step in range(1, total_timesteps + 1):
            final_step = step
            if step < self.learning_starts:
                action = self.env.action_space.sample()
            else:
                action = self.act(obs, deterministic=False)

            next_obs, reward, terminated, truncated, _ = self.env.step(action)
            done = terminated or truncated

            self.buffer.add(obs, action, float(reward), next_obs, terminated)

            current_ep_reward += float(reward)
            obs = next_obs

            if step >= self.learning_starts and step % self.train_freq == 0:
                for _ in range(self.gradient_steps):
                    self._update()

            elapsed_now = timer.tick()

            if done:
                episode_rewards.append(current_ep_reward)
                episode_timesteps.append(step)
                episode_times.append(round(elapsed_now, 3))
                current_ep_reward = 0.0
                with SuppressOutput():
                    obs, _ = self.env.reset()
                timer.tick()

            if show_progress and (step % self.log_interval == 0 or step == total_timesteps):
                elapsed = timer.elapsed
                fps = step / max(elapsed, 1e-6)
                rew_str = (
                    f"{np.mean(episode_rewards[-10:]):7.1f}"
                    if episode_rewards
                    else "    N/A"
                )
                print(
                    f"\r[SAC | {elapsed:5.1f}s | {step:7,d} pasos] "
                    f"Ep: {len(episode_rewards):4d} | Rew(10): {rew_str} | "
                    f"Alpha: {self.alpha.item():.3f} | {fps:5.0f} it/s",
                    flush=True,
                )

            if max_time is not None and elapsed_now >= max_time:
                break

        if show_progress:
            total_min = timer.elapsed / 60.0
            print(
                f"\r--- Entrenamiento SAC completado en {total_min:.2f} min ({final_step:,} pasos) ---",
                flush=True,
            )

        return {
            "rewards": episode_rewards,
            "timesteps": episode_timesteps,
            "wall_times": episode_times,
        }

    def test(self, total_episodes=20, show_progress=True):
        """Evalúa la política determinista aprendida durante N episodios."""
        results = []
        for _ in range(total_episodes):
            with SuppressOutput():
                obs, _ = self.env.reset()
            done = False
            ep_reward = 0.0
            while not done:
                action = self.act(obs, deterministic=True)
                obs, reward, terminated, truncated, _ = self.env.step(action)
                ep_reward += float(reward)
                done = terminated or truncated
            results.append(ep_reward)

        if show_progress:
            print(
                f"\r[SAC Eval] {total_episodes} episodios | "
                f"Media: {np.mean(results):.2f} ± {np.std(results):.2f}",
                flush=True,
            )
        return results

    def save_model(self, path="models/sac_quadx.pt"):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save(
            {
                "actor_state_dict": self.actor.state_dict(),
                "critic_state_dict": self.critic.state_dict(),
                "critic_target_state_dict": self.critic_target.state_dict(),
                "log_alpha": self.log_alpha.detach().cpu(),
                "params": self.params,
            },
            path,
        )

    def load_model(self, path="models/sac_quadx.pt"):
        checkpoint = torch.load(path, map_location=self.device, weights_only=True)
        saved_params = checkpoint.get("params", {})
        saved_hidden = saved_params.get("hidden_dim", self.hidden_dim)
        if saved_hidden != self.hidden_dim:
            self.hidden_dim = saved_hidden
            self.actor = SquashedGaussianActor(self.obs_dim, self.act_dim, self.hidden_dim).to(self.device)
            self.critic = TwinQCritic(self.obs_dim, self.act_dim, self.hidden_dim).to(self.device)
            self.critic_target = TwinQCritic(self.obs_dim, self.act_dim, self.hidden_dim).to(self.device)
        self.actor.load_state_dict(checkpoint["actor_state_dict"])
        self.critic.load_state_dict(checkpoint["critic_state_dict"])
        self.critic_target.load_state_dict(checkpoint["critic_target_state_dict"])
        self.actor.eval()