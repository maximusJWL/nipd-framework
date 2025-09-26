import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import logging
from collections import deque

class QNetwork(nn.Module):
    
    def __init__(self, input_dim = 4, hidden_dim = 64, lstm_hidden_dim = 64):
        super(QNetwork, self).__init__()
        
        self.hidden_dim = hidden_dim
        self.lstm_hidden_dim = lstm_hidden_dim

        self.feature_net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU()
        )

        self.lstm = nn.LSTM(hidden_dim, lstm_hidden_dim, batch_first=True)

        self.q_head = nn.Sequential(
            nn.Linear(lstm_hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 2)  # 2 actions: Cooperate (0), Defect (1)
        )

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
    
    def forward(self, x, hidden_state=None):

        features = self.feature_net(x)

        if features.dim() == 2:
            features = features.unsqueeze(1)  # (batch, 1, hidden_dim)

        if hidden_state is not None:
            lstm_out, new_hidden = self.lstm(features, hidden_state)
        else:
            lstm_out, new_hidden = self.lstm(features)
        
        lstm_out = lstm_out.squeeze(1)

        q_values = self.q_head(lstm_out)
        
        return q_values, new_hidden
    
    
    def get_initial_hidden_state(self, batch_size, device):
        """Get initial hidden state for LSTM"""
        h0 = torch.zeros(1, batch_size, self.lstm_hidden_dim, device=device)
        c0 = torch.zeros(1, batch_size, self.lstm_hidden_dim, device=device)
        return h0, c0


class QNetworkAgent:
    def __init__(self, agent_id, input_dim = 4, learning_mode = 'static',
                 hidden_dim = 64, lr = 1e-3, gamma = 0.99, 
                 temperature = 1.0, batch_size = 32, update_frequency = 1, 
                 device = 'cpu'):
        self.agent_id = agent_id
        self.input_dim = input_dim
        self.learning_mode = learning_mode
        self.hidden_dim = hidden_dim
        
        self.lr = lr
        self.gamma = gamma
        self.temperature = temperature
        self.batch_size = batch_size
        self.update_frequency = update_frequency
        self.device = device

        self.q_network = QNetwork(input_dim, hidden_dim).to(device)
        self.target_network = QNetwork(input_dim, hidden_dim).to(device)
        self.target_network.load_state_dict(self.q_network.state_dict())

        self.optimiser = torch.optim.Adam(self.q_network.parameters(), lr=lr)
        
        self.memory = deque(maxlen=10000)
        
        if learning_mode == 'online':
            self.experience_buffer = deque(maxlen=batch_size * 4)
            self.update_count = 0
            self.opponent_history = deque(maxlen=10)
            self.own_history = deque(maxlen=10)
            self.reward_history = deque(maxlen=10)
            self.state_history = deque(maxlen=10)
            self.opponent_defection_rate = 0.0
            self.opponent_cooperation_rate = 0.0
            self.recent_opponent_actions = deque(maxlen=5)
            self.temperature_decay = 0.999
            self.min_temperature = 0.1
            self.last_state = None
            self.last_action = None
            self.last_reward = None
        
        self.hidden_state = None
        self.target_hidden_state = None

        self.training_losses = []
        self.cooperation_rate = 0.5  # Initial neutral prior

        self.decision_matrix = {
            (0, 0): {'cooperate': 0, 'defect': 0},  # CC
            (0, 1): {'cooperate': 0, 'defect': 0},  # CD
            (1, 0): {'cooperate': 0, 'defect': 0},  # DC
            (1, 1): {'cooperate': 0, 'defect': 0}   # DD
        }
        
        logging.info(f"Q-Network Agent {agent_id} initialized with input_dim={input_dim}, hidden_dim={hidden_dim}")
    
    def get_action(self, observation, deterministic=False, hidden_state=None):
        q_obs = observation

        obs_tensor = torch.tensor(q_obs, dtype=torch.float32).unsqueeze(0).to(self.device)

        if hidden_state is not None:
            h_tensor = torch.FloatTensor(hidden_state[0]).unsqueeze(0).to(self.device)  # Add batch dimension
            c_tensor = torch.FloatTensor(hidden_state[1]).unsqueeze(0).to(self.device)  # Add batch dimension
            hidden_tensor = (h_tensor, c_tensor)
        else:
            hidden_tensor = self.hidden_state
        
        own_prev = int(q_obs[0]) if q_obs[0] in [0, 1] else 0
        neighbor_prev = int(q_obs[1]) if q_obs[1] in [0, 1] else 0

        temperature = 0.1 if deterministic else self.temperature
        q_values, new_hidden = self.q_network.forward(obs_tensor, hidden_tensor)
        
        self.q_network.last_q_values = q_values
        
        q_probs = F.softmax(q_values / temperature, dim=-1)
        action = torch.multinomial(q_probs, 1)
        action = action.item()
        
        self.hidden_state = new_hidden
        
        new_hidden_np = (new_hidden[0].squeeze(0).detach().cpu().numpy(), 
                         new_hidden[1].squeeze(0).detach().cpu().numpy())

        self._update_decision_matrix(own_prev, neighbor_prev, action)

        self.cooperation_rate = 0.9 * self.cooperation_rate + 0.1 * (1 - action)
        
        if self.learning_mode == 'online':
            self.last_state = observation.copy()
            self.last_action = action

            if len(observation) > 1:
                opponent_action = int(observation[1] > 0.5)
                self.opponent_history.append(opponent_action)
                self.own_history.append(action)
                
                if len(self.opponent_history) > 0:
                    self.opponent_defection_rate = sum(1 for a in self.opponent_history if a == 1) / len(self.opponent_history)
                    self.opponent_cooperation_rate = 1.0 - self.opponent_defection_rate
        
        return action, None, new_hidden_np
    
    def _update_decision_matrix(self, own_prev: int, neighbor_prev: int, action: int):
        key = (own_prev, neighbor_prev)
        if key in self.decision_matrix:
            if action == 0:  # Cooperate
                self.decision_matrix[key]['cooperate'] += 1
            else:  # Defect
                self.decision_matrix[key]['defect'] += 1

    def update(self, *args, **kwargs):
        if self.learning_mode == 'static':
            return self.train_step()
        else:
            return self._online_update(*args, **kwargs)

    
    def _online_update(self, obs, action, reward, next_obs, done, **kwargs):
        if self.last_state is None:
            return
    
        experience = (self.last_state, self.last_action, reward, next_obs, done)
        self.experience_buffer.append(experience)
        
        if len(self.experience_buffer) >= self.batch_size and self.update_count % self.update_frequency == 0:

            batch = list(self.experience_buffer)[-self.batch_size:]
            states = torch.FloatTensor(np.array([exp[0] for exp in batch])).to(self.device)
            actions = torch.LongTensor(np.array([exp[1] for exp in batch])).to(self.device)
            rewards = torch.FloatTensor(np.array([exp[2] for exp in batch])).to(self.device)
            next_states = torch.FloatTensor(np.array([exp[3] for exp in batch])).to(self.device)
            dones = torch.BoolTensor(np.array([exp[4] for exp in batch])).to(self.device)
            self.optimiser.zero_grad()
            
            current_q_values, _ = self.q_network.forward(states)
            current_q = current_q_values.gather(1, actions.unsqueeze(1)).squeeze(1)
            
            with torch.no_grad():
                next_q_values, _ = self.target_network.forward(next_states)
                next_q = next_q_values.max(1)[0]
                target_q = rewards + (self.gamma * next_q * ~dones)
            
            loss = F.mse_loss(current_q, target_q)
            loss.backward()
            self.optimiser.step()
            if self.update_count % 100 == 0:
                self.target_network.load_state_dict(self.q_network.state_dict())
        self.update_count += 1
    
    def train_step(self):
        if len(self.memory) < self.batch_size:
            return None

        batch = np.random.choice(len(self.memory), self.batch_size, replace=False)

        states_list = [self.memory[i][0] for i in batch]
        actions_list = [self.memory[i][1] for i in batch]
        rewards_list = [self.memory[i][2] for i in batch]
        next_states_list = [self.memory[i][3] for i in batch]
        dones_list = [self.memory[i][4] for i in batch]

        states = torch.tensor(np.array(states_list), dtype=torch.float32)
        actions = torch.tensor(np.array(actions_list), dtype=torch.long)
        rewards = torch.tensor(np.array(rewards_list), dtype=torch.float32)
        next_states = torch.tensor(np.array(next_states_list), dtype=torch.float32)
        dones = torch.tensor(np.array(dones_list), dtype=torch.bool)

        current_q_values, _ = self.q_network.forward(states)
        current_q = current_q_values.gather(1, actions.unsqueeze(1)).squeeze(1)

        with torch.no_grad():
            next_q_values, _ = self.target_network.forward(next_states)
            next_q = next_q_values.max(1)[0]
            target_q = rewards + (self.gamma * next_q * ~dones)

        loss = F.mse_loss(current_q, target_q)

        self.optimiser.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.q_network.parameters(), 1.0)
        self.optimiser.step()

        self.training_losses.append(loss.item())
        
        return loss.item()
    
    
    def set_eval_mode(self):
        self.q_network.eval()
        self.epsilon = 0.0  # No exploration during evaluation
    
    
    def reset(self):
        self.hidden_state = None
        self.target_hidden_state = None
        
        if self.learning_mode == 'online':
            self.experience_buffer.clear()
            self.opponent_history.clear()
            self.own_history.clear()
            self.reward_history.clear()
            self.state_history.clear()
            self.recent_opponent_actions.clear()
            self.update_count = 0
            self.last_state = None
            self.last_action = None
            self.last_reward = None
    
    def save(self, filepath):

        save_dict = {
            'q_network_state_dict': self.q_network.state_dict(),
            'target_network_state_dict': self.target_network.state_dict(),
            'optimiser_state_dict': self.optimiser.state_dict(),
            'decision_matrix': self.decision_matrix,
            'cooperation_rate': self.cooperation_rate,
            'training_losses': self.training_losses,
            'learning_mode': self.learning_mode
        }

        if self.learning_mode == 'online':
            save_dict.update({
                'opponent_defection_rate': getattr(self, 'opponent_defection_rate', 0.0),
                'opponent_cooperation_rate': getattr(self, 'opponent_cooperation_rate', 0.0),
                'update_count': getattr(self, 'update_count', 0)
            })
        
        torch.save(save_dict, filepath)
        logging.info(f"Q-Network Agent {self.agent_id} saved to {filepath}")
    
    def load(self, filepath: str):
        checkpoint = torch.load(filepath, map_location='cpu')
        self.q_network.load_state_dict(checkpoint['q_network_state_dict'])
        self.target_network.load_state_dict(checkpoint['target_network_state_dict'])
        self.optimiser.load_state_dict(checkpoint['optimiser_state_dict'])
        self.decision_matrix = checkpoint.get('decision_matrix', self.decision_matrix)
        self.cooperation_rate = checkpoint.get('cooperation_rate', 0.5)
        self.training_losses = checkpoint.get('training_losses', [])
        
        if 'learning_mode' in checkpoint:
            self.learning_mode = checkpoint['learning_mode']
        
        if 'opponent_defection_rate' in checkpoint:
            self.opponent_defection_rate = checkpoint['opponent_defection_rate']
            self.opponent_cooperation_rate = checkpoint['opponent_cooperation_rate']
            self.update_count = checkpoint['update_count']
        
        logging.info(f"Q-Network Agent {self.agent_id} loaded from {filepath}")
    
    def get_info(self):
        return {
            'id': self.agent_id,
            'type': 'q_network',
            'cooperation_rate': self.cooperation_rate,
            'decision_matrix': self.decision_matrix,
            'training_losses': self.training_losses
        }
    
    def get_initial_hidden_states(self):
        batch_size = 1
        device = next(self.q_network.parameters()).device
        
        hidden_state = self.q_network.get_initial_hidden_state(batch_size, device)

        h_np = hidden_state[0].squeeze(0).cpu().numpy()
        c_np = hidden_state[1].squeeze(0).cpu().numpy()
        
        return (h_np, c_np)
    
    
    def get_gradient_norms(self):
        q_norm = 0.0
        
        if self.q_network is not None:
            q_norm = torch.nn.utils.clip_grad_norm_(self.q_network.parameters(), float('inf'))
        
        return {
            'q_grad_norm': q_norm
        }
    
    def get_policy_entropy(self) -> float:
        if not hasattr(self, 'last_q_values') or self.last_q_values is None:
            return 0.0

        probs = F.softmax(self.last_q_values, dim=-1)
        
        # Compute entropy: -sum(p * log(p))
        entropy = -torch.sum(probs * torch.log(probs + 1e-8))
        
        return entropy.item()
