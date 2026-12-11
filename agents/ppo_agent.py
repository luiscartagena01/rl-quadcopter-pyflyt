import os
import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Normal
from agents.base_agent import BaseAgent
from utils.helpers import ActiveTimer, SuppressOutput


class ActorCritic(nn.Module):
    """Red Actor-Crítico para espacios de acción continuos."""

    def __init__(self, obs_dim, act_dim, hidden_dim=128):
        super().__init__()
        self.actor_mean = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, act_dim),
            nn.Tanh(),
        )
        self.actor_logstd = nn.Parameter(torch.zeros(1, act_dim))

        self.critic = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )

    def get_value(self, obs):
        return self.critic(obs)

    def get_action_and_value(self, obs, action=None):
        mean = self.actor_mean(obs)
        std = torch.exp(self.actor_logstd.expand_as(mean))
        dist = Normal(mean, std)
        if action is None:
            action = dist.sample()
        log_prob = dist.log_prob(action).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        return action, log_prob, entropy, self.critic(obs)


class PPOAgent(BaseAgent):
    """Agente PPO (Proximal Policy Optimization) para control continuo."""

    def __init__(self, environment, params=None):
        super().__init__(environment, params)

        self.obs_dim = environment.observation_space.shape[0]
        self.act_dim = environment.action_space.shape[0]

        req_device = self.params.get("device", "cpu")
        if req_device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(req_device)

        if self.device.type == "cpu":
            torch.set_num_threads(self.params.get("num_threads", 1))

        self.lr = self.params.get("lr", 3e-4)
        self.gamma = self.params.get("gamma", 0.99)
        self.gae_lambda = self.params.get("gae_lambda", 0.95)
        self.clip_eps = self.params.get("clip_eps", 0.2)
        self.update_epochs = self.params.get("update_epochs", 10)
        self.batch_size = self.params.get("batch_size", 64)
        self.rollout_steps = self.params.get("rollout_steps", 2048)
        self.ent_coef = self.params.get("ent_coef", 0.001)
        self.vf_coef = self.params.get("vf_coef", 0.5)
        self.max_grad_norm = self.params.get("max_grad_norm", 0.5)
        self.log_interval = self.params.get("log_interval", 20_000)
        self.hidden_dim = self.params.get("hidden_dim", 128)

        self.policy = ActorCritic(self.obs_dim, self.act_dim, self.hidden_dim).to(self.device)
        self.optimizer = torch.optim.Adam(self.policy.parameters(), lr=self.lr, eps=1e-5)

    @torch.no_grad()
    def act(self, obs, deterministic=True):
        """Selecciona una acción para evaluación o visualización."""
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        if deterministic:
            action = self.policy.actor_mean(obs_t)
        else:
            action, _, _, _ = self.policy.get_action_and_value(obs_t)
        return np.clip(action.squeeze(0).cpu().numpy(), -1.0, 1.0)

    def _compute_gae(self, rewards, terminateds, dones, values, next_value):
        """Calcula ventajas GAE distinguiendo fallo terminal de límite de tiempo."""
        advantages = torch.zeros_like(rewards)
        last_gae = 0.0
        for t in reversed(range(len(rewards))):
            next_non_terminal = 1.0 - terminateds[t]
            next_episode_cont = 1.0 - dones[t]
            next_val = next_value if t == len(rewards) - 1 else values[t + 1]

            delta = rewards[t] + self.gamma * next_val * next_non_terminal - values[t]
            last_gae = delta + self.gamma * self.gae_lambda * next_episode_cont * last_gae
            advantages[t] = last_gae
        returns = advantages + values
        return advantages, returns

    def _update(self, obs_b, act_b, logp_b, adv_b, ret_b):
        """Actualiza Actor y Crítico mediante mini-batches."""
        adv_b = (adv_b - adv_b.mean()) / (adv_b.std() + 1e-8)
        n_samples = obs_b.shape[0]
        indices = np.arange(n_samples)

        for _ in range(self.update_epochs):
            np.random.shuffle(indices)
            for start in range(0, n_samples, self.batch_size):
                mb_idx = indices[start : start + self.batch_size]
                _, new_logp, entropy, new_val = self.policy.get_action_and_value(
                    obs_b[mb_idx], act_b[mb_idx]
                )
                ratio = torch.exp(new_logp - logp_b[mb_idx])

                surr1 = ratio * adv_b[mb_idx]
                surr2 = torch.clamp(ratio, 1.0 - self.clip_eps, 1.0 + self.clip_eps) * adv_b[mb_idx]
                policy_loss = -torch.min(surr1, surr2).mean()

                value_loss = 0.5 * ((new_val.squeeze(-1) - ret_b[mb_idx]) ** 2).mean()
                entropy_loss = -entropy.mean()

                loss = policy_loss + self.vf_coef * value_loss + self.ent_coef * entropy_loss

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
                self.optimizer.step()

    def train(self, total_timesteps=200_000, max_time=None, show_progress=True):
        """Entrena el agente PPO y registra recompensas, pasos y tiempo activo."""
        episode_rewards = []
        episode_timesteps = []
        episode_times = []
        current_ep_reward = 0.0

        with SuppressOutput():
            obs, _ = self.env.reset()

        obs_buf = torch.zeros((self.rollout_steps, self.obs_dim), device=self.device)
        act_buf = torch.zeros((self.rollout_steps, self.act_dim), device=self.device)
        logp_buf = torch.zeros(self.rollout_steps, device=self.device)
        rew_buf = torch.zeros(self.rollout_steps, device=self.device)
        term_buf = torch.zeros(self.rollout_steps, device=self.device)
        done_buf = torch.zeros(self.rollout_steps, device=self.device)
        val_buf = torch.zeros(self.rollout_steps, device=self.device)

        num_updates = max(1, total_timesteps // self.rollout_steps)
        effective_steps = num_updates * self.rollout_steps
        next_log_step = self.log_interval
        global_step = 0
        timer = ActiveTimer()
        time_limit_reached = False

        if show_progress:
            limit_str = f" | Límite: {max_time}s" if max_time else ""
            print(
                f"\r--- Entrenando PPO ({self.device}) | Pasos máx: {effective_steps:,}{limit_str} ---",
                flush=True,
            )

        for update in range(1, num_updates + 1):
            for step in range(self.rollout_steps):
                global_step += 1
                obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
                obs_buf[step] = obs_t

                with torch.no_grad():
                    action_t, logp_t, _, val_t = self.policy.get_action_and_value(obs_t.unsqueeze(0))

                action_np = np.clip(action_t.squeeze(0).cpu().numpy(), -1.0, 1.0)
                next_obs, reward, terminated, truncated, _ = self.env.step(action_np)
                done = terminated or truncated

                act_buf[step] = action_t.squeeze(0)
                logp_buf[step] = logp_t.squeeze(0)
                rew_buf[step] = float(reward)
                term_buf[step] = float(terminated)
                done_buf[step] = float(done)
                val_buf[step] = val_t.squeeze()

                current_ep_reward += float(reward)
                obs = next_obs
                elapsed_now = timer.tick()

                if done:
                    episode_rewards.append(current_ep_reward)
                    episode_timesteps.append(global_step)
                    episode_times.append(round(elapsed_now, 3))
                    current_ep_reward = 0.0
                    with SuppressOutput():
                        obs, _ = self.env.reset()
                    timer.tick()

                if max_time is not None and elapsed_now >= max_time:
                    time_limit_reached = True
                    break

            if time_limit_reached:
                break

            with torch.no_grad():
                next_obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
                next_value = self.policy.get_value(next_obs_t).squeeze()

            advantages, returns = self._compute_gae(rew_buf, term_buf, done_buf, val_buf, next_value)
            self._update(obs_buf, act_buf, logp_buf, advantages, returns)
            timer.tick()

            if show_progress and (global_step >= next_log_step or update == num_updates):
                elapsed = timer.elapsed
                fps = global_step / max(elapsed, 1e-6)
                rew_str = (
                    f"{np.mean(episode_rewards[-10:]):7.1f}"
                    if episode_rewards
                    else "    N/A"
                )
                print(
                    f"\r[PPO | {elapsed:5.1f}s | {global_step:7,d} pasos] "
                    f"Ep: {len(episode_rewards):4d} | Rew(10): {rew_str} | {fps:5.0f} it/s",
                    flush=True,
                )
                while next_log_step <= global_step:
                    next_log_step += self.log_interval

        if show_progress:
            total_min = timer.elapsed / 60.0
            print(
                f"\r--- Entrenamiento PPO completado en {total_min:.2f} min ({global_step:,} pasos) ---",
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
                f"\r[PPO Eval] {total_episodes} episodios | "
                f"Media: {np.mean(results):.2f} ± {np.std(results):.2f}",
                flush=True,
            )
        return results

    def save_model(self, path="models/ppo_quadx.pt"):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save(
            {"policy_state_dict": self.policy.state_dict(), "params": self.params},
            path,
        )

    def load_model(self, path="models/ppo_quadx.pt"):
        checkpoint = torch.load(path, map_location=self.device, weights_only=True)
        saved_params = checkpoint.get("params", {})
        saved_hidden = saved_params.get("hidden_dim", self.hidden_dim)
        if saved_hidden != self.hidden_dim:
            self.hidden_dim = saved_hidden
            self.policy = ActorCritic(self.obs_dim, self.act_dim, self.hidden_dim).to(self.device)
        self.policy.load_state_dict(checkpoint["policy_state_dict"])
        self.policy.eval()