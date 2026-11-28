"""DQN (discrete action set in a continuous world) and PPO (continuous actions)."""
from collections import deque
import random
import numpy as np
import torch
from torch import nn
from torch.distributions import Normal
from environment import (
    BASE_OBSERVATION_SIZE,
    CORE_OBSERVATION_SIZE,
    OBSERVATION_LAYOUT_VERSION,
    OBSERVATION_SIZE,
    VISION_RAY_ANGLES_DEGREES,
)


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def mlp(input_size, output_size, hidden=128):
    return nn.Sequential(
        nn.Linear(input_size, hidden), nn.ReLU(),
        nn.Linear(hidden, hidden), nn.ReLU(),
        nn.Linear(hidden, output_size)
    )


def forward_with_activations(model, inputs, output_transform=None):
    values = [inputs.squeeze(0).detach().cpu().numpy().copy()]
    output = inputs
    layers = list(model)
    for index, layer in enumerate(layers):
        output = layer(output)
        if isinstance(layer, nn.ReLU):
            values.append(output.squeeze(0).detach().cpu().numpy().copy())
    if output_transform is not None:
        output = output_transform(output)
    values.append(output.squeeze(0).detach().cpu().numpy().copy())
    return output, values


def _adapt_observation_weights(saved_tensor, current_tensor, observation_layout):
    adapted = torch.zeros_like(current_tensor)
    source_size = saved_tensor.shape[1]
    core_size = min(CORE_OBSERVATION_SIZE, source_size, current_tensor.shape[1])
    adapted[:, :core_size] = saved_tensor[:, :core_size]
    ray_count = len(VISION_RAY_ANGLES_DEGREES)

    if observation_layout < 2 and source_size >= CORE_OBSERVATION_SIZE + ray_count + 1:
        source_ray_start = CORE_OBSERVATION_SIZE + 1
        source_health_index = CORE_OBSERVATION_SIZE
    else:
        source_ray_start = CORE_OBSERVATION_SIZE
        source_health_index = source_ray_start + ray_count

    target_ray_start = BASE_OBSERVATION_SIZE
    available_rays = min(ray_count, max(0, source_size - source_ray_start))
    adapted[:, target_ray_start:target_ray_start + available_rays] = saved_tensor[
        :, source_ray_start:source_ray_start + available_rays
    ]
    target_health_index = BASE_OBSERVATION_SIZE + ray_count
    if source_health_index < source_size:
        adapted[:, target_health_index] = saved_tensor[:, source_health_index]
    return adapted


def _adapt_dqn_action_weights(saved_tensor, current_tensor):
    adapted = current_tensor.clone()
    old_to_new = (0, 1, 2, 6, 7, 8, 9, 10, 11)
    for old_index, new_index in enumerate(old_to_new):
        adapted[new_index] = saved_tensor[old_index]
    return adapted


def load_compatible_weights(model, saved_state, observation_layout=1):
    current_state = model.state_dict()
    saved_keys = set(saved_state)
    current_keys = set(current_state)
    if saved_keys != current_keys:
        missing = sorted(current_keys - saved_keys)
        unexpected = sorted(saved_keys - current_keys)
        raise ValueError(f"Checkpoint incompatibile: chiavi mancanti {missing}, inattese {unexpected}")

    adapted_state = {}
    for key, current_tensor in current_state.items():
        saved_tensor = saved_state[key]
        is_observation_layer = (
            key.endswith("0.weight")
            and current_tensor.ndim == 2
            and current_tensor.shape[1] == OBSERVATION_SIZE
        )
        if saved_tensor.shape == current_tensor.shape:
            if is_observation_layer and observation_layout < OBSERVATION_LAYOUT_VERSION:
                adapted_state[key] = _adapt_observation_weights(
                    saved_tensor, current_tensor, observation_layout)
            else:
                adapted_state[key] = saved_tensor
        elif (key.endswith("0.weight") and saved_tensor.ndim == 2
              and current_tensor.ndim == 2
              and saved_tensor.shape[0] == current_tensor.shape[0]
              and saved_tensor.shape[1] < current_tensor.shape[1]):
            if is_observation_layer:
                adapted_state[key] = _adapt_observation_weights(
                    saved_tensor, current_tensor, observation_layout)
            else:
                expanded = torch.zeros_like(current_tensor)
                expanded[:, :saved_tensor.shape[1]] = saved_tensor
                adapted_state[key] = expanded
        elif (key in ("4.weight", "4.bias")
              and saved_tensor.ndim == current_tensor.ndim
              and saved_tensor.shape[0] == 9
              and current_tensor.shape[0] == 12
              and saved_tensor.shape[1:] == current_tensor.shape[1:]):
            adapted_state[key] = _adapt_dqn_action_weights(saved_tensor, current_tensor)
        else:
            raise ValueError(
                f"Checkpoint incompatibile per {key}: "
                f"atteso {tuple(current_tensor.shape)}, trovato {tuple(saved_tensor.shape)}"
            )
    model.load_state_dict(adapted_state)


class ReplayBuffer:
    def __init__(self, capacity=100_000):
        self.data = deque(maxlen=capacity)

    def add(self, *transition):
        self.data.append(transition)

    def sample(self, batch_size):
        batch = random.sample(self.data, batch_size)
        s, a, r, ns, d = zip(*batch)
        return (np.asarray(s, np.float32), np.asarray(a, np.int64),
                np.asarray(r, np.float32), np.asarray(ns, np.float32),
                np.asarray(d, np.float32))

    def __len__(self):
        return len(self.data)


class DQNAgent:
    """DQN chooses among horizontal movement and four jump/crouch commands."""
    def __init__(self, obs_size=OBSERVATION_SIZE, action_count=12, lr=1e-3, gamma=0.99):
        self.action_count = action_count
        self.gamma = gamma
        self.online = mlp(obs_size, action_count).to(DEVICE)
        self.target = mlp(obs_size, action_count).to(DEVICE)
        self.target.load_state_dict(self.online.state_dict())
        self.optimizer = torch.optim.Adam(self.online.parameters(), lr=lr)
        self.buffer = ReplayBuffer()
        self.steps = 0
        self.track_activations = False
        self.last_activations = []
        self.epsilon_start, self.epsilon_end, self.epsilon_decay = 1.0, 0.04, 35_000
        self.batch_size = 128

    @property
    def epsilon(self):
        return self.epsilon_end + (self.epsilon_start - self.epsilon_end) * np.exp(-self.steps / self.epsilon_decay)

    def act(self, state, explore=True):
        self.steps += int(explore)
        if explore and random.random() < self.epsilon:
            if self.track_activations:
                with torch.no_grad():
                    x = torch.tensor(state, dtype=torch.float32, device=DEVICE).unsqueeze(0)
                    _, self.last_activations = forward_with_activations(self.online, x)
            return random.randrange(self.action_count)
        with torch.no_grad():
            x = torch.tensor(state, dtype=torch.float32, device=DEVICE).unsqueeze(0)
            if self.track_activations:
                q_values, self.last_activations = forward_with_activations(self.online, x)
            else:
                q_values = self.online(x)
            return int(q_values.argmax(dim=1).item())

    def remember(self, state, action, reward, next_state, done):
        self.buffer.add(state, action, reward, next_state, done)

    def learn(self):
        if len(self.buffer) < self.batch_size:
            return None
        s, a, r, ns, d = self.buffer.sample(self.batch_size)
        s = torch.tensor(s, device=DEVICE)
        a = torch.tensor(a, device=DEVICE).unsqueeze(1)
        r = torch.tensor(r, device=DEVICE)
        ns = torch.tensor(ns, device=DEVICE)
        d = torch.tensor(d, device=DEVICE)
        q = self.online(s).gather(1, a).squeeze(1)
        with torch.no_grad():
            next_actions = self.online(ns).argmax(dim=1, keepdim=True)
            next_q = self.target(ns).gather(1, next_actions).squeeze(1)
            target = r + self.gamma * next_q * (1 - d)
        loss = nn.functional.smooth_l1_loss(q, target)
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.online.parameters(), 5.0)
        self.optimizer.step()
        if self.steps % 500 == 0:
            self.target.load_state_dict(self.online.state_dict())
        return float(loss.item())

    def save(self, path):
        torch.save({
            "algorithm": "dqn",
            "obs_size": self.online[0].in_features,
            "observation_layout": OBSERVATION_LAYOUT_VERSION,
            "model": self.online.state_dict(),
            "steps": self.steps,
        }, path)

    def load(self, path):
        ckpt = torch.load(path, map_location=DEVICE, weights_only=True)
        if ckpt.get("algorithm") not in (None, "dqn"):
            raise ValueError("Il checkpoint non appartiene a un agente DQN")
        observation_layout = ckpt.get("observation_layout", 1)
        load_compatible_weights(self.online, ckpt["model"], observation_layout)
        self.target.load_state_dict(self.online.state_dict())
        self.steps = ckpt.get("steps", 0)


class ActorCritic(nn.Module):
    def __init__(self, obs_size=OBSERVATION_SIZE, action_size=2):
        super().__init__()
        self.actor = mlp(obs_size, action_size)
        self.critic = mlp(obs_size, 1)
        self.log_std = nn.Parameter(torch.full((action_size,), -0.5))
        self.track_activations = False
        self.last_activations = []
        self.last_critic_activations = []

    def distribution(self, states):
        mean = torch.tanh(self.actor(states))
        std = torch.exp(self.log_std).expand_as(mean)
        return Normal(mean, std)

    def act(self, state, deterministic=False):
        x = torch.tensor(state, dtype=torch.float32, device=DEVICE).unsqueeze(0)
        with torch.no_grad():
            if self.track_activations:
                mean, self.last_activations = forward_with_activations(self.actor, x, torch.tanh)
                critic_value, self.last_critic_activations = forward_with_activations(
                    self.critic, x)
                dist = Normal(mean, torch.exp(self.log_std).expand_as(mean))
            else:
                dist = self.distribution(x)
                critic_value = self.critic(x)
                self.last_critic_activations = []
            action = dist.mean if deterministic else dist.sample()
            action = action.clamp(-1, 1)
            log_prob = dist.log_prob(action).sum(-1)
            value = critic_value.squeeze(-1)
        return action.squeeze(0).cpu().numpy(), float(log_prob.item()), float(value.item())


class PPOAgent:
    """PPO outputs horizontal acceleration and a jump/crouch command."""
    def __init__(self, obs_size=OBSERVATION_SIZE, lr=3e-4, gamma=0.99, gae_lambda=0.95):
        self.net = ActorCritic(obs_size).to(DEVICE)
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=lr)
        self.gamma, self.gae_lambda = gamma, gae_lambda
        self.clip = 0.2
        self.rollout = []
        self.track_activations = False
        self.last_activations = []
        self.last_critic_activations = []
        self.update_epochs = 8
        self.batch_size = 256

    def act(self, state, explore=True):
        self.net.track_activations = self.track_activations
        result = self.net.act(state, deterministic=not explore)
        if self.track_activations:
            self.last_activations = self.net.last_activations
            self.last_critic_activations = self.net.last_critic_activations
        else:
            self.last_critic_activations = []
        return result

    def remember(self, state, action, log_prob, value, reward, done):
        self.rollout.append((state, action, log_prob, value, reward, done))

    def learn(self, next_state):
        if not self.rollout:
            return None
        with torch.no_grad():
            ns = torch.tensor(next_state, dtype=torch.float32, device=DEVICE).unsqueeze(0)
            next_value = float(self.net.critic(ns).item())
        states, actions, old_logps, values, rewards, dones = zip(*self.rollout)
        advantages = np.zeros(len(rewards), dtype=np.float32)
        gae = 0.0
        for t in reversed(range(len(rewards))):
            nv = next_value if t == len(rewards)-1 else values[t+1]
            nonterminal = 1.0 - float(dones[t])
            delta = rewards[t] + self.gamma * nv * nonterminal - values[t]
            gae = delta + self.gamma * self.gae_lambda * nonterminal * gae
            advantages[t] = gae
        returns = advantages + np.asarray(values, dtype=np.float32)
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        s = torch.tensor(np.asarray(states), dtype=torch.float32, device=DEVICE)
        a = torch.tensor(np.asarray(actions), dtype=torch.float32, device=DEVICE)
        old_lp = torch.tensor(np.asarray(old_logps), dtype=torch.float32, device=DEVICE)
        adv = torch.tensor(advantages, dtype=torch.float32, device=DEVICE)
        ret = torch.tensor(returns, dtype=torch.float32, device=DEVICE)
        indices = np.arange(len(s))
        last_loss = None
        for _ in range(self.update_epochs):
            np.random.shuffle(indices)
            for start in range(0, len(indices), self.batch_size):
                idx = indices[start:start+self.batch_size]
                dist = self.net.distribution(s[idx])
                logp = dist.log_prob(a[idx]).sum(-1)
                entropy = dist.entropy().sum(-1).mean()
                ratio = torch.exp(logp - old_lp[idx])
                unclipped = ratio * adv[idx]
                clipped = torch.clamp(ratio, 1-self.clip, 1+self.clip) * adv[idx]
                policy_loss = -torch.min(unclipped, clipped).mean()
                value_loss = nn.functional.mse_loss(self.net.critic(s[idx]).squeeze(-1), ret[idx])
                loss = policy_loss + 0.5 * value_loss - 0.01 * entropy
                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), 0.5)
                self.optimizer.step()
                last_loss = float(loss.item())
        self.rollout.clear()
        return last_loss

    def save(self, path):
        torch.save({
            "algorithm": "ppo",
            "obs_size": self.net.actor[0].in_features,
            "observation_layout": OBSERVATION_LAYOUT_VERSION,
            "model": self.net.state_dict(),
        }, path)

    def load(self, path):
        ckpt = torch.load(path, map_location=DEVICE, weights_only=True)
        if ckpt.get("algorithm") not in (None, "ppo"):
            raise ValueError("Il checkpoint non appartiene a un agente PPO")
        observation_layout = ckpt.get("observation_layout", 1)
        load_compatible_weights(self.net, ckpt["model"], observation_layout)
