import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical
import numpy as np
import logging
from collections import deque

class DecentralisedActorNetwork(nn.Module):
    def __init__(self, obs_dim: int, hidden_dim: int = 128, lstm_hidden_dim: int = 64):
        super(DecentralisedActorNetwork, self).__init__()
        
        self.hidden_dim = hidden_dim
        self.lstm_hidden_dim = lstm_hidden_dim

        self.feature_net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU()
        )

        self.lstm = nn.LSTM(hidden_dim, lstm_hidden_dim, batch_first=True)

        self.policy_head = nn.Sequential(
            nn.Linear(lstm_hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 2)  # 2 actions: Cooperate (0), Defect (1)
        )
        
        self._init_weights()
    
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=0.5)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.LSTM):
                for name, param in m.named_parameters():
                    if 'weight_ih' in name:
                        nn.init.orthogonal_(param, gain=1.0)
                    elif 'weight_hh' in name:
                        nn.init.orthogonal_(param, gain=1.0)
                    elif 'bias' in name:
                        nn.init.constant_(param, 0)
    
    def forward(self, obs, hidden_state=None):
        features = self.feature_net(obs)
        
        if features.dim() == 2:
            features = features.unsqueeze(1)  # (batch, 1, hidden_dim)
        
        if hidden_state is not None:
            lstm_out, new_hidden = self.lstm(features, hidden_state)
        else:
            lstm_out, new_hidden = self.lstm(features)

        lstm_out = lstm_out.squeeze(1)

        logits = self.policy_head(lstm_out)
        
        return Categorical(logits=logits), new_hidden
    
    def get_action(self, obs, deterministic=False, hidden_state=None):
        dist, new_hidden = self.forward(obs, hidden_state)
        
        if deterministic:
            action = torch.argmax(dist.probs, dim=-1)
        else:
            action = dist.sample()
            
        log_prob = dist.log_prob(action)
        return action, log_prob, new_hidden
    
    def evaluate_actions(self, obs, actions, hidden_state=None):
        dist, new_hidden = self.forward(obs, hidden_state)
        log_probs = dist.log_prob(actions)
        entropy = dist.entropy()
        return log_probs, entropy, new_hidden
    
    def get_initial_hidden_state(self, batch_size, device):
        h0 = torch.zeros(1, batch_size, self.lstm_hidden_dim, device=device)
        c0 = torch.zeros(1, batch_size, self.lstm_hidden_dim, device=device)
        return h0, c0

class DecentralisedCriticNetwork(nn.Module):
    def __init__(self, obs_dim: int, hidden_dim: int = 128, lstm_hidden_dim: int = 64):
        super(DecentralisedCriticNetwork, self).__init__()
        
        self.hidden_dim = hidden_dim
        self.lstm_hidden_dim = lstm_hidden_dim

        self.feature_net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU()
        )

        self.lstm = nn.LSTM(hidden_dim, lstm_hidden_dim, batch_first=True)

        self.value_head = nn.Sequential(
            nn.Linear(lstm_hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1)
        )
        
        self._init_weights()
    
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=1.0)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.LSTM):
                for name, param in m.named_parameters():
                    if 'weight_ih' in name:
                        nn.init.orthogonal_(param, gain=1.0)
                    elif 'weight_hh' in name:
                        nn.init.orthogonal_(param, gain=1.0)
                    elif 'bias' in name:
                        nn.init.constant_(param, 0)
    
    def forward(self, obs, hidden_state=None):
        features = self.feature_net(obs)

        if features.dim() == 2:
            features = features.unsqueeze(1)  # (batch, 1, hidden_dim)

        if hidden_state is not None:
            lstm_out, new_hidden = self.lstm(features, hidden_state)
        else:
            lstm_out, new_hidden = self.lstm(features)

        lstm_out = lstm_out.squeeze(1)  # Remove sequence dimension

        value = self.value_head(lstm_out)
        
        return value, new_hidden
    
    def get_initial_hidden_state(self, batch_size, device):
        h0 = torch.zeros(1, batch_size, self.lstm_hidden_dim, device=device)
        c0 = torch.zeros(1, batch_size, self.lstm_hidden_dim, device=device)
        return h0, c0

class DecentralisedRolloutBuffer:
    def __init__(self, max_size: int, obs_dim: int):
        self.max_size = max_size
        self.obs_dim = obs_dim
        
        self.observations = np.zeros((max_size, obs_dim), dtype=np.float32)
        self.actions = np.zeros(max_size, dtype=np.int64)
        self.rewards = np.zeros(max_size, dtype=np.float32)
        self.values = np.zeros(max_size, dtype=np.float32)
        self.log_probs = np.zeros(max_size, dtype=np.float32)
        self.dones = np.zeros(max_size, dtype=np.bool_)
        self.advantages = np.zeros(max_size, dtype=np.float32)
        self.returns = np.zeros(max_size, dtype=np.float32)

        self.actor_hidden_states = []  # List of (h, c) tuples
        self.critic_hidden_states = []  # List of (h, c) tuples
        
        self.ptr = 0
        self.size = 0
    
    def store(self, obs, action, reward, value, log_prob, done, actor_hidden_state=None, critic_hidden_state=None):
        assert self.ptr < self.max_size
        
        self.observations[self.ptr] = obs
        self.actions[self.ptr] = action
        self.rewards[self.ptr] = reward
        self.values[self.ptr] = value
        self.log_probs[self.ptr] = log_prob
        self.dones[self.ptr] = done

        if actor_hidden_state is not None:
            self.actor_hidden_states.append(actor_hidden_state)
        if critic_hidden_state is not None:
            self.critic_hidden_states.append(critic_hidden_state)
        
        self.ptr += 1
        self.size = min(self.size + 1, self.max_size)
    
    def compute_advantages(self, gamma = 0.99, gae_lambda = 0.95, last_value = 0.0):
        advantages = np.zeros(self.ptr)
        last_gae_lam = 0
        
        for step in reversed(range(self.ptr)):
            if step == self.ptr - 1:
                next_non_terminal = 1.0 - self.dones[step]
                next_value = last_value
            else:
                next_non_terminal = 1.0 - self.dones[step + 1]
                next_value = self.values[step + 1]
            
            # TD error
            delta = (self.rewards[step] + 
                    gamma * next_value * next_non_terminal - 
                    self.values[step])
            
            advantages[step] = last_gae_lam = (
                delta + gamma * gae_lambda * next_non_terminal * last_gae_lam
            )
        
        self.advantages[:self.ptr] = advantages
        self.returns[:self.ptr] = advantages + self.values[:self.ptr]
    
    def get_batch(self, batch_size):
        indices = np.random.choice(self.ptr, batch_size, replace=False)
        
        batch = {
            'observations': torch.FloatTensor(self.observations[indices]),
            'actions': torch.LongTensor(self.actions[indices]),
            'old_log_probs': torch.FloatTensor(self.log_probs[indices]),
            'advantages': torch.FloatTensor(self.advantages[indices]),
            'returns': torch.FloatTensor(self.returns[indices]),
            'values': torch.FloatTensor(self.values[indices])
        }
        
        if self.actor_hidden_states and self.critic_hidden_states:

            actor_hidden_batch = []
            critic_hidden_batch = []
            
            for idx in indices:
                if idx < len(self.actor_hidden_states):
                    actor_hidden = self.actor_hidden_states[idx]
                    critic_hidden = self.critic_hidden_states[idx]
                    
                    actor_h = (torch.FloatTensor(actor_hidden[0]).unsqueeze(1), torch.FloatTensor(actor_hidden[1]).unsqueeze(1))
                    critic_h = (torch.FloatTensor(critic_hidden[0]).unsqueeze(1), torch.FloatTensor(critic_hidden[1]).unsqueeze(1))
                    
                    actor_hidden_batch.append(actor_h)
                    critic_hidden_batch.append(critic_h)
                else:
                    zero_hidden = (torch.zeros(1, 1, 64), torch.zeros(1, 1, 64))  # (num_layers, batch_size, hidden_dim)
                    actor_hidden_batch.append(zero_hidden)
                    critic_hidden_batch.append(zero_hidden)
            
            batch['actor_hidden_states'] = actor_hidden_batch
            batch['critic_hidden_states'] = critic_hidden_batch
        else:
            batch_size = len(indices)
            zero_hidden = (torch.zeros(1, 1, 64), torch.zeros(1, 1, 64))  # (num_layers, batch_size, hidden_dim)
            batch['actor_hidden_states'] = [zero_hidden] * batch_size
            batch['critic_hidden_states'] = [zero_hidden] * batch_size
        
        return batch
    
    def clear(self):
        self.ptr = 0
        self.size = 0
        self.actor_hidden_states.clear()
        self.critic_hidden_states.clear()


class DecentralisedPPOAgent:
    def __init__(self, agent_id, obs_dim, learning_mode = 'static',
                 lr_actor = 3e-4, lr_critic = 1e-3, gamma = 0.99, 
                 gae_lambda = 0.95, clip_epsilon = 0.2, entropy_coef = 0.01,
                 value_coef = 0.5, max_grad_norm = 0.5,
                 batch_size = 16, update_frequency = 1, device = 'cpu'):
        
        self.agent_id = agent_id
        self.obs_dim = obs_dim
        self.learning_mode = learning_mode
        self.batch_size = batch_size
        self.update_frequency = update_frequency
        self.device = device
        
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_epsilon = clip_epsilon
        self.entropy_coef = entropy_coef
        self.value_coef = value_coef
        self.max_grad_norm = max_grad_norm

        self.actor = DecentralisedActorNetwork(obs_dim, lstm_hidden_dim=64)
        self.critic = DecentralisedCriticNetwork(obs_dim, lstm_hidden_dim=64)

        self.actor_optimiser = torch.optim.Adam(self.actor.parameters(), lr=lr_actor)
        self.critic_optimiser = torch.optim.Adam(self.critic.parameters(), lr=lr_critic)

        self.buffer = DecentralisedRolloutBuffer(max_size=10000, obs_dim=obs_dim)
        
        self.training_mode = True
        self.update_count = 0

        if learning_mode == 'online':
            self.experience_buffer = deque(maxlen=batch_size * 4)
            self.current_actor_hidden = None
            self.current_critic_hidden = None
            self.last_state = None
            self.last_action = None
            self.last_log_prob = None
            self.last_value = None
            self.cooperation_count = 0
            self.total_actions = 0
        
        logging.info(f"Initialised Decentralised PPO Agent {agent_id} with obs_dim: {obs_dim}")
    
    def get_action(self, obs, deterministic=False, hidden_state=None):
        with torch.no_grad():
            obs_tensor = torch.FloatTensor(obs).unsqueeze(0).to(self.device)
            
            if hidden_state is not None:
                h_tensor = torch.FloatTensor(hidden_state[0]).unsqueeze(0).to(self.device)
                c_tensor = torch.FloatTensor(hidden_state[1]).unsqueeze(0).to(self.device)
                hidden_tensor = (h_tensor, c_tensor)
                action, log_prob, new_hidden = self.actor.get_action(obs_tensor, deterministic, hidden_tensor)
                new_hidden_np = (new_hidden[0].squeeze(0).cpu().numpy(), 
                                new_hidden[1].squeeze(0).cpu().numpy())
            else:
                action, log_prob, new_hidden = self.actor.get_action(obs_tensor, deterministic)
                new_hidden_np = (np.zeros(64), np.zeros(64))  # Default size

            if self.learning_mode == 'online':
                self.last_state = obs.copy()
                self.last_action = action[0].item()
                self.last_log_prob = log_prob[0].item()
                self.current_actor_hidden = new_hidden

                value, self.current_critic_hidden = self.critic(obs_tensor, self.current_critic_hidden)
                self.last_value = value.item()

                if action[0].item() == 0:
                    self.cooperation_count += 1
                self.total_actions += 1
            
        return action[0].item(), log_prob[0].item(), new_hidden_np
    
    def get_value(self, obs, hidden_state=None):
        with torch.no_grad():
            obs_tensor = torch.FloatTensor(obs).unsqueeze(0)
            
            if hidden_state is not None:
                h_tensor = torch.FloatTensor(hidden_state[0]).unsqueeze(0)
                c_tensor = torch.FloatTensor(hidden_state[1]).unsqueeze(0)
                hidden_tensor = (h_tensor, c_tensor)
                value, new_hidden = self.critic(obs_tensor, hidden_tensor)
                new_hidden_np = (new_hidden[0].squeeze(0).cpu().numpy(), 
                                new_hidden[1].squeeze(0).cpu().numpy())
            else:
                value, new_hidden = self.critic(obs_tensor)
                new_hidden_np = (np.zeros(64), np.zeros(64))  # Default size
            
        return value.item(), new_hidden_np
    
    def store_experience(self, obs: np.ndarray, action: int, reward: float, 
                        value: float, log_prob: float, done: bool,
                        actor_hidden_state=None,
                        critic_hidden_state=None):

        self.buffer.store(obs, action, reward, value, log_prob, done, 
                         actor_hidden_state, critic_hidden_state)
    
    def update(self, *args, **kwargs):
        if self.learning_mode == 'static':
            return self._static_update(*args, **kwargs)
        else:
            return self._online_update(*args, **kwargs)
    
    def _static_update(self, num_epochs=10, batch_size=64):
        if self.buffer.size == 0:
            return {}

        self.buffer.compute_advantages(self.gamma, self.gae_lambda)

        total_actor_loss = 0
        total_critic_loss = 0
        total_entropy = 0
        num_updates = 0
        
        for epoch in range(num_epochs):

            num_batches = max(1, self.buffer.size // batch_size)
            
            for _ in range(num_batches):
                batch = self.buffer.get_batch(batch_size)

                actor_loss, entropy = self._update_actor(batch)
                total_actor_loss += actor_loss
                total_entropy += entropy

                critic_loss = self._update_critic(batch)
                total_critic_loss += critic_loss
                
                num_updates += 1
        
        self.update_count += 1

        metrics = {
            'actor_loss': total_actor_loss / num_updates,
            'critic_loss': total_critic_loss / num_updates,
            'entropy': total_entropy / num_updates,
            'buffer_size': self.buffer.size
        }
        
        return metrics
    
    def _online_update(self, obs, action, reward, next_obs, done, **kwargs):
        if self.last_state is None:
            return
        

        experience = (self.last_state, self.last_action, reward, next_obs, done, self.last_log_prob, self.last_value)
        self.experience_buffer.append(experience)
        
        if len(self.experience_buffer) >= self.batch_size and self.update_count % self.update_frequency == 0:
            self._perform_online_update()
        
        self.update_count += 1
    
    def _perform_online_update(self):
        if len(self.experience_buffer) < self.batch_size:
            return

        batch = list(self.experience_buffer)[-self.batch_size:]
        observations = torch.FloatTensor(np.array([exp[0] for exp in batch])).to(self.device)
        actions = torch.LongTensor(np.array([exp[1] for exp in batch])).to(self.device)
        rewards = torch.FloatTensor(np.array([exp[2] for exp in batch])).to(self.device)
        log_probs = torch.FloatTensor(np.array([exp[5] for exp in batch])).to(self.device)
        values = torch.FloatTensor(np.array([exp[6] for exp in batch])).to(self.device)

        self.actor_optimiser.zero_grad()

        new_log_probs, _, _ = self.actor.evaluate_actions(observations, actions)

        policy_loss = -(new_log_probs.squeeze() * rewards).mean()
        policy_loss.backward()
        
        self.actor_optimiser.step()
    
    def _update_actor(self, batch):
        observations = batch['observations']
        actions = batch['actions']
        old_log_probs = batch['old_log_probs']
        advantages = batch['advantages']
        actor_hidden_states = batch['actor_hidden_states']

        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        batch_size = observations.size(0)
        new_log_probs_list = []
        entropy_list = []
        
        for i in range(batch_size):
            obs_i = observations[i:i+1]
            action_i = actions[i:i+1]
            hidden_i = actor_hidden_states[i]
            
            log_probs_i, entropy_i, _ = self.actor.evaluate_actions(obs_i, action_i, hidden_i)
            new_log_probs_list.append(log_probs_i)
            entropy_list.append(entropy_i)
        
        new_log_probs = torch.cat(new_log_probs_list, dim=0)
        entropy = torch.cat(entropy_list, dim=0)
        

        ratio = torch.exp(new_log_probs - old_log_probs)
        
        surr1 = ratio * advantages
        surr2 = torch.clamp(ratio, 1 - self.clip_epsilon, 1 + self.clip_epsilon) * advantages

        actor_loss = -torch.min(surr1, surr2).mean()

        entropy_loss = -self.entropy_coef * entropy.mean()

        total_loss = actor_loss + entropy_loss

        self.actor_optimiser.zero_grad()
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
        self.actor_optimiser.step()
        
        return actor_loss.item(), entropy.mean().item()
    
    def _update_critic(self, batch):
        observations = batch['observations']
        returns = batch['returns']
        critic_hidden_states = batch['critic_hidden_states']
        
        batch_size = observations.size(0)
        values_list = []
        
        for i in range(batch_size):
            obs_i = observations[i:i+1]
            hidden_i = critic_hidden_states[i]
            
            value_i, _ = self.critic(obs_i, hidden_i)
            values_list.append(value_i)
        
        values = torch.cat(values_list, dim=0).squeeze()

        critic_loss = F.mse_loss(values, returns)

        self.critic_optimiser.zero_grad()
        critic_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
        self.critic_optimiser.step()
        
        return critic_loss.item()
    
    def save(self, filepath: str):
        save_dict = {
            'actor_state_dict': self.actor.state_dict(),
            'critic_state_dict': self.critic.state_dict(),
            'actor_optimiser_state_dict': self.actor_optimiser.state_dict(),
            'critic_optimiser_state_dict': self.critic_optimiser.state_dict(),
            'update_count': self.update_count,
            'learning_mode': self.learning_mode
        }

        if self.learning_mode == 'online':
            save_dict.update({
                'cooperation_count': getattr(self, 'cooperation_count', 0),
                'total_actions': getattr(self, 'total_actions', 0)
            })
        
        torch.save(save_dict, filepath)
        logging.info(f"Decentralized PPO Agent {self.agent_id} saved to {filepath}")
    
    def load(self, filepath: str):
        checkpoint = torch.load(filepath)
        self.actor.load_state_dict(checkpoint['actor_state_dict'])
        self.critic.load_state_dict(checkpoint['critic_state_dict'])
        self.actor_optimiser.load_state_dict(checkpoint['actor_optimiser_state_dict'])
        self.critic_optimiser.load_state_dict(checkpoint['critic_optimiser_state_dict'])
        
        if 'update_count' in checkpoint:
            self.update_count = checkpoint['update_count']
        
        if 'learning_mode' in checkpoint:
            self.learning_mode = checkpoint['learning_mode']
        
        if 'cooperation_count' in checkpoint:
            self.cooperation_count = checkpoint['cooperation_count']
            self.total_actions = checkpoint['total_actions']
        
        logging.info(f"Decentralised PPO Agent {self.agent_id} loaded from {filepath}")
    
    def set_eval_mode(self):
        self.actor.eval()
        self.critic.eval()
        self.training_mode = False
    
    
    def reset(self):
        self.buffer.clear()

        if self.learning_mode == 'online':
            self.experience_buffer.clear()
            self.current_actor_hidden = None
            self.current_critic_hidden = None
            self.last_state = None
            self.last_action = None
            self.last_log_prob = None
            self.last_value = None
    
    def get_cooperation_rate(self) -> float:
        if self.buffer.size == 0:
            return 0.5
        
        recent_actions = self.buffer.actions[:self.buffer.size]
        cooperation_rate = np.mean(recent_actions == 0)  # Action 0 is cooperate
        return cooperation_rate
    
    def get_gradient_norms(self):
        actor_norm = 0.0
        critic_norm = 0.0
        
        if self.actor is not None:
            actor_norm = torch.nn.utils.clip_grad_norm_(self.actor.parameters(), float('inf'))
        
        if self.critic is not None:
            critic_norm = torch.nn.utils.clip_grad_norm_(self.critic.parameters(), float('inf'))
        
        return {
            'actor_grad_norm': actor_norm,
            'critic_grad_norm': critic_norm
        }
 
    def get_initial_hidden_states(self):
        batch_size = 1
        device = next(self.actor.parameters()).device
        
        actor_hidden = self.actor.get_initial_hidden_state(batch_size, device)
        critic_hidden = self.critic.get_initial_hidden_state(batch_size, device)
        
        # Convert to numpy arrays for storage
        actor_hidden_np = (actor_hidden[0].cpu().numpy(), actor_hidden[1].cpu().numpy())
        critic_hidden_np = (critic_hidden[0].cpu().numpy(), critic_hidden[1].cpu().numpy())
        
        return actor_hidden_np, critic_hidden_np
