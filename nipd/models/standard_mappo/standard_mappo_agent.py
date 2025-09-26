import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical
import numpy as np
import logging
from tqdm import tqdm

class StandardActorNetwork(nn.Module):

    def __init__(self, local_obs_dim, hidden_dim = 128, lstm_hidden_dim = 64):
        super(StandardActorNetwork, self).__init__()
        
        self.hidden_dim = hidden_dim
        self.lstm_hidden_dim = lstm_hidden_dim

        self.feature_net = nn.Sequential(
            nn.Linear(local_obs_dim, hidden_dim),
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
                    if 'weight' in name:
                        nn.init.orthogonal_(param, gain=1.0)
                    elif 'bias' in name:
                        nn.init.constant_(param, 0)
    
    def forward(self, local_obs, hidden_state = None):

        features = self.feature_net(local_obs)

        if len(features.shape) == 2:
            features = features.unsqueeze(1)

        lstm_out, hidden_state = self.lstm(features, hidden_state)

        logits = self.policy_head(lstm_out.squeeze(1))
        
        if self.training:
            logits = logits + torch.randn_like(logits) * 0.01
        
        dist = Categorical(logits=logits)
        
        return dist, hidden_state
    
    def get_action(self, local_obs, hidden_state= None, deterministic: bool = False):
        dist, new_hidden_state = self.forward(local_obs, hidden_state)
        
        if deterministic:
            action = torch.argmax(dist.probs, dim=-1)
        else:
            action = dist.sample()
            
        log_prob = dist.log_prob(action)
        return action, log_prob, new_hidden_state
    
    def evaluate_actions(self, local_obs, actions, hidden_state= None):
        dist, new_hidden_state = self.forward(local_obs, hidden_state)
        log_probs = dist.log_prob(actions)
        entropy = dist.entropy()
        return log_probs, entropy, new_hidden_state
    
    def get_initial_hidden_state(self, batch_size, device):
        h0 = torch.zeros(1, batch_size, self.lstm_hidden_dim, device=device)
        c0 = torch.zeros(1, batch_size, self.lstm_hidden_dim, device=device)
        return h0, c0


class StandardCriticNetwork(nn.Module):
    def __init__(self, global_state_dim, hidden_dim = 128, lstm_hidden_dim = 64):
        super(StandardCriticNetwork, self).__init__()
        
        self.hidden_dim = hidden_dim
        self.lstm_hidden_dim = lstm_hidden_dim

        self.feature_net = nn.Sequential(
            nn.Linear(global_state_dim, hidden_dim),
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
                    if 'weight' in name:
                        nn.init.orthogonal_(param, gain=1.0)
                    elif 'bias' in name:
                        nn.init.constant_(param, 0)
    
    def forward(self, global_state, hidden_state = None):

        features = self.feature_net(global_state)

        if len(features.shape) == 2:
            features = features.unsqueeze(1)

        lstm_out, hidden_state = self.lstm(features, hidden_state)

        value = self.value_head(lstm_out.squeeze(1))
        
        return value, hidden_state
    
    def get_initial_hidden_state(self, batch_size, device):
        h0 = torch.zeros(1, batch_size, self.lstm_hidden_dim, device=device)
        c0 = torch.zeros(1, batch_size, self.lstm_hidden_dim, device=device)
        return h0, c0


class StandardRolloutBuffer:
    def __init__(self, max_size, num_agents, local_obs_dim, global_state_dim):

        self.max_size = max_size
        self.num_agents = num_agents
        self.local_obs_dim = local_obs_dim
        self.global_state_dim = global_state_dim

        self.local_observations = np.zeros((max_size, num_agents, local_obs_dim), dtype=np.float32)
        self.global_states = np.zeros((max_size, global_state_dim), dtype=np.float32)
        self.actions = np.zeros((max_size, num_agents), dtype=np.int64)
        self.rewards = np.zeros((max_size, num_agents), dtype=np.float32)
        self.values = np.zeros((max_size, num_agents), dtype=np.float32)
        self.log_probs = np.zeros((max_size, num_agents), dtype=np.float32)
        self.dones = np.zeros((max_size, num_agents), dtype=np.bool_)
        self.advantages = np.zeros((max_size, num_agents), dtype=np.float32)
        self.returns = np.zeros((max_size, num_agents), dtype=np.float32)
        
        self.actor_hidden_states = np.zeros((max_size, num_agents, 2, 64), dtype=np.float32)  # (h, c) for each agent
        self.critic_hidden_states = np.zeros((max_size, 2, 64), dtype=np.float32)  # (h, c) for critic
        
        self.ptr = 0
        self.size = 0
    
    def store(self, local_obs, global_state, actions, 
              rewards, values, log_probs, dones, actor_hidden_states = None, critic_hidden_states = None):

        assert self.ptr < self.max_size
        
        self.local_observations[self.ptr] = local_obs
        self.global_states[self.ptr] = global_state
        self.actions[self.ptr] = actions
        self.rewards[self.ptr] = rewards
        self.values[self.ptr] = values
        self.log_probs[self.ptr] = log_probs
        self.dones[self.ptr] = dones
        

        if actor_hidden_states is not None:
            for i, (h, c) in enumerate(actor_hidden_states):
                if i < self.num_agents:  # Safety check
                    self.actor_hidden_states[self.ptr, i, 0] = h.flatten()[:64]  # Ensure correct size
                    self.actor_hidden_states[self.ptr, i, 1] = c.flatten()[:64]
        
        if critic_hidden_states is not None:
            h, c = critic_hidden_states
            self.critic_hidden_states[self.ptr, 0] = h.flatten()[:64]  # Ensure correct size
            self.critic_hidden_states[self.ptr, 1] = c.flatten()[:64]
        
        self.ptr += 1
        self.size = min(self.size + 1, self.max_size)
    
    def compute_advantages(self, gamma: float = 0.99, gae_lambda: float = 0.95, 
                          last_values = None):
        if last_values is None:
            last_values = np.zeros(self.num_agents)
        
        advantages = np.zeros((self.ptr, self.num_agents))
        returns = np.zeros((self.ptr, self.num_agents))
        
        for agent_id in range(self.num_agents):
            last_gae_lam = 0
            
            for step in reversed(range(self.ptr)):
                if step == self.ptr - 1:
                    next_non_terminal = 1.0 - self.dones[step, agent_id]
                    next_values = last_values[agent_id]
                else:
                    next_non_terminal = 1.0 - self.dones[step + 1, agent_id]
                    next_values = self.values[step + 1, agent_id]
                

                delta = (self.rewards[step, agent_id] + 
                        gamma * next_values * next_non_terminal - 
                        self.values[step, agent_id])
                
                advantages[step, agent_id] = last_gae_lam = (
                    delta + gamma * gae_lambda * next_non_terminal * last_gae_lam
                )

                if step == self.ptr - 1:
                    returns[step, agent_id] = (self.rewards[step, agent_id] + 
                                             gamma * last_values[agent_id] * next_non_terminal)
                else:
                    returns[step, agent_id] = (self.rewards[step, agent_id] + 
                                             gamma * returns[step + 1, agent_id] * next_non_terminal)
        
        self.advantages[:self.ptr] = advantages
        self.returns[:self.ptr] = returns
        
    def get_batch(self, batch_size):

        indices = np.random.choice(self.ptr, batch_size, replace=False)
        
        batch = {
            'local_observations': torch.FloatTensor(self.local_observations[indices]),
            'global_states': torch.FloatTensor(self.global_states[indices]),
            'actions': torch.LongTensor(self.actions[indices]),
            'old_log_probs': torch.FloatTensor(self.log_probs[indices]),
            'advantages': torch.FloatTensor(self.advantages[indices]),
            'returns': torch.FloatTensor(self.returns[indices]),
            'values': torch.FloatTensor(self.values[indices])
        }
        

        actor_hidden_batch = []
        critic_hidden_batch = []
        
        for idx in indices:

            agent_hidden_states = []
            for agent_id in range(self.num_agents):
                h = torch.FloatTensor(self.actor_hidden_states[idx, agent_id, 0])
                c = torch.FloatTensor(self.actor_hidden_states[idx, agent_id, 1])
                agent_hidden_states.append((h, c))
            actor_hidden_batch.append(agent_hidden_states)
        
            h = torch.FloatTensor(self.critic_hidden_states[idx, 0])
            c = torch.FloatTensor(self.critic_hidden_states[idx, 1])
            critic_hidden_batch.append((h, c))
        
        batch['actor_hidden_states'] = actor_hidden_batch
        batch['critic_hidden_states'] = critic_hidden_batch
        
        return batch
    
    def clear(self):
        self.ptr = 0
        self.size = 0



class StandardMAPPOAgent:
    def __init__(self, num_agents, local_obs_dim, global_state_dim,
                 learning_mode = 'static', lr_actor = 1e-4, lr_critic = 3e-4, 
                 gamma = 0.99, gae_lambda = 0.95, clip_epsilon = 0.2, 
                 entropy_coef = 0.05, value_coef = 0.5, cooperation_bonus = 0.0, 
                 max_grad_norm = 0.5, batch_size = 16, update_frequency = 1, 
                 device = 'cpu'):
        
        self.num_agents = num_agents
        self.local_obs_dim = local_obs_dim
        self.global_state_dim = global_state_dim
        self.learning_mode = learning_mode
        
        
        # Hyperparameters
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_epsilon = clip_epsilon
        self.entropy_coef = entropy_coef
        self.value_coef = value_coef
        self.cooperation_bonus = cooperation_bonus

        self.max_grad_norm = max_grad_norm
        self.batch_size = batch_size
        self.update_frequency = update_frequency
        self.device = device

        self.actor = StandardActorNetwork(local_obs_dim, lstm_hidden_dim=64)
        self.critic = StandardCriticNetwork(global_state_dim, lstm_hidden_dim=64)

        self.actor_optimiser = torch.optim.Adam(self.actor.parameters(), lr=lr_actor)
        self.critic_optimiser = torch.optim.Adam(self.critic.parameters(), lr=lr_critic)

        self.buffer = StandardRolloutBuffer(
            max_size=2000,
            num_agents=num_agents,
            local_obs_dim=local_obs_dim,
            global_state_dim=global_state_dim
        )

        self.training_mode = True
        self.update_count = 0

        if learning_mode == 'online':
            from collections import deque
            self.experience_buffer = deque(maxlen=batch_size * 4)
            self.opponent_history = deque(maxlen=10)
            self.own_history = deque(maxlen=10)
            self.reward_history = deque(maxlen=10)
            self.opponent_defection_rate = 0.0
            self.opponent_cooperation_rate = 0.0
            self.recent_opponent_actions = deque(maxlen=5)
            self.last_state = None
            self.last_action = None
            self.last_log_prob = None
            self.last_value = None
            self.current_actor_hidden = None
            self.current_critic_hidden = None
        
        logging.info(f"Initialized Standard MAPPO Agent with {num_agents} agents")
        logging.info(f"Local obs dim: {local_obs_dim}, Global state dim: {global_state_dim}")
    
    def get_initial_hidden_states(self):
        device = next(self.actor.parameters()).device

        actor_hidden_states = []
        for _ in range(self.num_agents):
            h, c = self.actor.get_initial_hidden_state(1, device)
            actor_hidden_states.append((h.squeeze(0).cpu().numpy(), c.squeeze(0).cpu().numpy()))

        critic_h, critic_c = self.critic.get_initial_hidden_state(1, device)
        critic_hidden_state = (critic_h.squeeze(0).cpu().numpy(), critic_c.squeeze(0).cpu().numpy())
        
        return actor_hidden_states, critic_hidden_state
    
    def get_gradient_norms(self):
        actor_norm = 0.0
        critic_norm = 0.0
        
        for param in self.actor.parameters():
            if param.grad is not None:
                actor_norm += param.grad.data.norm(2).item() ** 2
        actor_norm = actor_norm ** 0.5

        for param in self.critic.parameters():
            if param.grad is not None:
                critic_norm += param.grad.data.norm(2).item() ** 2
        critic_norm = critic_norm ** 0.5
        
        return {'actor': actor_norm, 'critic': critic_norm}
    
    def get_action(self, local_obs, deterministic: bool = False, 
                  hidden_states = None,
                  step = None, episode_moves = None):

        with torch.no_grad():
            local_obs_tensor = torch.FloatTensor(local_obs)
            actions = []
            log_probs = []
            new_hidden_states = []
            
            for i in range(len(local_obs)):
                if hidden_states is not None and i < len(hidden_states):
                    h, c = hidden_states[i]
                    h_tensor = torch.FloatTensor(h).unsqueeze(0)
                    c_tensor = torch.FloatTensor(c).unsqueeze(0)
                    hidden_state = (h_tensor, c_tensor)
                else:
                    hidden_state = None
                
                action, log_prob, new_hidden = self.actor.get_action(local_obs_tensor[i:i+1], hidden_state, deterministic)
                actions.append(action[0].item())
                log_probs.append(log_prob[0].item())
                new_hidden_states.append((new_hidden[0].squeeze(0).numpy(), new_hidden[1].squeeze(0).numpy()))

                if self.learning_mode == 'online' and i == 0:
                    self.last_state = local_obs[i].copy()
                    self.last_action = action[0].item()
                    self.last_log_prob = log_prob[0].item()
                    self.current_actor_hidden = new_hidden
                    
                    if len(local_obs[i]) > 1:
                        opponent_action = int(local_obs[i][1] > 0.5)
                        self.opponent_history.append(opponent_action)
                        self.own_history.append(action[0].item())
                        
                        if len(self.opponent_history) > 0:
                            self.opponent_defection_rate = sum(1 for a in self.opponent_history if a == 1) / len(self.opponent_history)
                            self.opponent_cooperation_rate = 1.0 - self.opponent_defection_rate
            
        return np.array(actions), np.array(log_probs), new_hidden_states
    
    
    def get_value(self, global_state, hidden_state = None):
        with torch.no_grad():
            global_state_tensor = torch.FloatTensor(global_state).unsqueeze(0)
            
            if hidden_state is not None:
                h, c = hidden_state
                h_tensor = torch.FloatTensor(h).unsqueeze(0)
                c_tensor = torch.FloatTensor(c).unsqueeze(0)
                hidden_state_tensor = (h_tensor, c_tensor)
            else:
                hidden_state_tensor = None
            
            values, new_hidden = self.critic(global_state_tensor, hidden_state_tensor)
            
        return values.squeeze().numpy(), (new_hidden[0].squeeze(0).numpy(), new_hidden[1].squeeze(0).numpy())
    
    def store_experience(self, local_obs, global_state, 
                        actions, rewards, 
                        values, log_probs, dones,
                        actor_hidden_states = None,
                        critic_hidden_states = None,
                        shaped_rewards = None):

        learning_rewards = shaped_rewards if shaped_rewards is not None else rewards
        
        self.buffer.store(local_obs, global_state, actions, learning_rewards, values, log_probs, dones,
                         actor_hidden_states, critic_hidden_states)
    
    def update(self, *args, **kwargs):
        if self.learning_mode == 'static':
            return self._static_update(*args, **kwargs)
        else:
            return self._online_update(*args, **kwargs)
    
    def _static_update(self, num_epochs = 10, batch_size = 64):
        if self.buffer.size == 0:
            return {}
        self.buffer.compute_advantages(self.gamma, self.gae_lambda)

        total_actor_loss = 0
        total_critic_loss = 0
        total_entropy = 0
        num_updates = 0

        with tqdm(total=num_epochs, desc="Agent Update", leave=False, ncols=60) as update_pbar:
            for epoch in range(num_epochs):
                effective_batch_size = min(batch_size, max(1, self.buffer.size // 2))
                num_batches = max(2, self.buffer.size // effective_batch_size)
                
                for _ in range(num_batches):
                    batch = self.buffer.get_batch(effective_batch_size)

                    actor_loss, entropy = self._update_actor(batch)
                    total_actor_loss += actor_loss
                    total_entropy += entropy

                    critic_loss = self._update_critic(batch)
                    total_critic_loss += critic_loss
                    
                    num_updates += 1

                update_pbar.set_postfix({
                    'Actor Loss': f'{total_actor_loss/(epoch+1):.4f}',
                    'Critic Loss': f'{total_critic_loss/(epoch+1):.4f}'
                })
                update_pbar.update(1)
        
        self.update_count += 1

        metrics = {
            'actor_loss': total_actor_loss / num_updates,
            'critic_loss': total_critic_loss / num_updates,
            'entropy': total_entropy / num_updates,
            'buffer_size': self.buffer.size
        }

        return metrics
    
    def _online_update(self, obs, action, reward, next_obs, done, global_state = None, **kwargs):
        if self.last_state is None:
            return

        experience = (self.last_state, self.last_action, self.last_log_prob, reward, next_obs)
        self.experience_buffer.append(experience)
        
        if len(self.experience_buffer) >= self.batch_size and self.update_count % self.update_frequency == 0:
            self._perform_online_update()
        
        self.update_count += 1
    
    def _perform_online_update(self):
        if len(self.experience_buffer) < self.batch_size:
            return
        
        batch = list(self.experience_buffer)[-self.batch_size:]

        states = torch.FloatTensor(np.array([exp[0] for exp in batch])).to(self.device)
        actions = torch.LongTensor(np.array([exp[1] for exp in batch])).to(self.device)
        old_log_probs = torch.FloatTensor(np.array([exp[2] for exp in batch])).to(self.device)
        rewards = torch.FloatTensor(np.array([exp[3] for exp in batch])).to(self.device)

        self.actor_optimiser.zero_grad()

        dist, _ = self.actor(states.unsqueeze(0))
        new_log_probs = dist.log_prob(actions)
        

        ratio = torch.exp(new_log_probs - old_log_probs)

        advantages = rewards - rewards.mean()
        

        surr1 = ratio * advantages
        surr2 = torch.clamp(ratio, 1 - self.clip_epsilon, 1 + self.clip_epsilon) * advantages
        actor_loss = -torch.min(surr1, surr2).mean()
        
        actor_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
        self.actor_optimiser.step()
    
    def _update_actor(self, batch):
        local_observations = batch['local_observations']
        actions = batch['actions']
        old_log_probs = batch['old_log_probs']
        advantages = batch['advantages']
        actor_hidden_states = batch['actor_hidden_states']

        advantage_std = advantages.std()
        if advantage_std > 1e-8:
            advantages = (advantages - advantages.mean()) / (advantage_std + 1e-8)
        

        batch_size = local_observations.size(0)
        num_agents = local_observations.size(1)
        
        obs_flat = local_observations.view(-1, local_observations.size(-1))
        actions_flat = actions.view(-1)
        advantages_flat = advantages.view(-1)
        old_log_probs_flat = old_log_probs.view(-1)

        if actor_hidden_states:
            h_states = []
            c_states = []
            for i in range(batch_size):
                for j in range(num_agents):
                    if i < len(actor_hidden_states) and j < len(actor_hidden_states[i]):
                        h, c = actor_hidden_states[i][j]
                        if isinstance(h, np.ndarray):
                            h_states.append(torch.FloatTensor(h))
                            c_states.append(torch.FloatTensor(c))
                        else:
                            h_states.append(h.squeeze())
                            c_states.append(c.squeeze())
                    else:

                        h_states.append(torch.zeros(64))
                        c_states.append(torch.zeros(64))

            h_batch = torch.stack(h_states).unsqueeze(0)  # (1, batch_size*num_agents, hidden_dim)
            c_batch = torch.stack(c_states).unsqueeze(0)
            hidden_state = (h_batch, c_batch)
        else:
            hidden_state = None
        
        new_log_probs, entropy, _ = self.actor.evaluate_actions(obs_flat, actions_flat, hidden_state)

        ratio = torch.exp(new_log_probs - old_log_probs_flat)

        surr1 = ratio * advantages_flat
        surr2 = torch.clamp(ratio, 1 - self.clip_epsilon, 1 + self.clip_epsilon) * advantages_flat

        actor_loss = -torch.min(surr1, surr2).mean()

        entropy_loss = -self.entropy_coef * entropy.mean()
        
        total_loss = actor_loss + entropy_loss

        self.actor_optimiser.zero_grad()
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
        self.actor_optimiser.step()
        
        return actor_loss.item(), entropy.mean().item()
    
    def _update_critic(self, batch):
        global_states = batch['global_states']
        returns = batch['returns']
        critic_hidden_states = batch['critic_hidden_states']
        

        batch_size = global_states.size(0)
        
        if critic_hidden_states:
            h_states = []
            c_states = []
            for i in range(batch_size):
                if i < len(critic_hidden_states):
                    h, c = critic_hidden_states[i]
                    if isinstance(h, np.ndarray):
                        h_states.append(torch.FloatTensor(h))
                        c_states.append(torch.FloatTensor(c))
                    else:
                        h_states.append(h.squeeze())
                        c_states.append(c.squeeze())
                else:
                    h_states.append(torch.zeros(64))
                    c_states.append(torch.zeros(64))

            h_batch = torch.stack(h_states).unsqueeze(0)  # (1, batch_size, hidden_dim)
            c_batch = torch.stack(c_states).unsqueeze(0)
            hidden_state = (h_batch, c_batch)
        else:
            hidden_state = None
        
        values, _ = self.critic(global_states, hidden_state)
        values = values.squeeze()

        returns_mean = returns.mean(dim=1)

        critic_loss = F.mse_loss(values, returns_mean)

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
                'opponent_defection_rate': getattr(self, 'opponent_defection_rate', 0.0),
                'opponent_cooperation_rate': getattr(self, 'opponent_cooperation_rate', 0.0)
            })
        
        torch.save(save_dict, filepath)
        logging.info(f"Standard MAPPO Agent saved to {filepath}")
    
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
        
        if 'opponent_defection_rate' in checkpoint:
            self.opponent_defection_rate = checkpoint['opponent_defection_rate']
            self.opponent_cooperation_rate = checkpoint['opponent_cooperation_rate']
        
        logging.info(f"Standard MAPPO Agent loaded from {filepath}")
    
    def set_eval_mode(self):
        self.actor.eval()
        self.critic.eval()
        self.training_mode = False
    
    def reset(self):
        # Clear the buffer for new episode
        self.buffer.clear()
     
        if self.learning_mode == 'online':
            self.experience_buffer.clear()
            self.opponent_history.clear()
            self.own_history.clear()
            self.reward_history.clear()
            self.last_state = None
            self.last_action = None
            self.last_log_prob = None
            self.last_value = None
            self.current_actor_hidden = None
            self.current_critic_hidden = None
    
    def get_cooperation_rate(self) -> float:
        if self.buffer.size == 0:
            return 0.5  # Neutral prior
        
        recent_actions = self.buffer.actions[:self.buffer.size]
        cooperation_rate = np.mean(recent_actions == 0)  # Action 0 is cooperate
        return cooperation_rate