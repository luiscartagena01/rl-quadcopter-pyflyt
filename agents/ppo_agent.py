import os
import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Normal
from tqdm import tqdm
from utils.helpers import SuppressOutput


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
            nn.Tanh(),  # Acota la salida media al rango [-1, 1] de PyFlyt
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


class PPOAgent:
    """Agente PPO (Proximal Policy Optimization) para control continuo."""

    def __init__(self, environment, params=None):
        self.env = environment
        self.params = params or {}

        self.obs_dim = environment.observation_space.shape[0]
        self.act_dim = environment.action_space.shape[0]
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Hiperparámetros principales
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
        hidden_dim = self.params.get("hidden_dim", 128)

        self.policy = ActorCritic(self.obs_dim, self.act_dim, hidden_dim).to(self.device)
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

    def _compute_gae(self, rewards, dones, values, next_value):
        """Calcula ventajas mediante Generalized Advantage Estimation (GAE)."""
        advantages = torch.zeros_like(rewards)
        last_gae = 0.0
        for t in reversed(range(len(rewards))):
            if t == len(rewards) - 1:
                next_non_terminal = 1.0 - dones[t]
                next_val = next_value
            else:
                next_non_terminal = 1.0 - dones[t]
                next_val = values[t + 1]
            delta = rewards[t] + self.gamma * next_val * next_non_terminal - values[t]
            last_gae = delta + self.gamma * self.gae_lambda * next_non_terminal * last_gae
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

    def train(self, total_timesteps=200_000):
        """Entrena el agente y devuelve la lista de recompensas por episodio."""
        episode_rewards = []
        current_ep_reward = 0.0

        with SuppressOutput():
            obs, _ = self.env.reset()

        obs_buf = torch.zeros((self.rollout_steps, self.obs_dim), device=self.device)
        act_buf = torch.zeros((self.rollout_steps, self.act_dim), device=self.device)
        logp_buf = torch.zeros(self.rollout_steps, device=self.device)
        rew_buf = torch.zeros(self.rollout_steps, device=self.device)
        done_buf = torch.zeros(self.rollout_steps, device=self.device)
        val_buf = torch.zeros(self.rollout_steps, device=self.device)

        num_updates = max(1, total_timesteps // self.rollout_steps)
        pbar = tqdm(range(num_updates), desc=f"PPO Train ({self.device})", ncols=95)

        for _ in pbar:
            for step in range(self.rollout_steps):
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
                done_buf[step] = float(done)
                val_buf[step] = val_t.squeeze()

                current_ep_reward += float(reward)
                obs = next_obs

                if done:
                    episode_rewards.append(current_ep_reward)
                    current_ep_reward = 0.0
                    with SuppressOutput():
                        obs, _ = self.env.reset()

            with torch.no_grad():
                next_obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
                next_value = self.policy.get_value(next_obs_t).squeeze()

            advantages, returns = self._compute_gae(rew_buf, done_buf, val_buf, next_value)
            self._update(obs_buf, act_buf, logp_buf, advantages, returns)

            if len(episode_rewards) >= 10:
                mean_10 = np.mean(episode_rewards[-10:])
                pbar.set_postfix({"ep": len(episode_rewards), "rew_10": f"{mean_10:.1f}"})

        return episode_rewards

    def test(self, total_episodes=20):
        """Evalúa la política determinista aprendida durante N episodios."""
        results = []
        for _ in tqdm(range(total_episodes), desc="PPO Eval", ncols=90):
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
        return results

    def save_model(self, path="models/ppo_quadx.pt"):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save(
            {"policy_state_dict": self.policy.state_dict(), "params": self.params},
            path,
        )

    def load_model(self, path="models/ppo_quadx.pt"):
        checkpoint = torch.load(path, map_location=self.device, weights_only=True)
        self.policy.load_state_dict(checkpoint["policy_state_dict"])
        self.policy.eval()