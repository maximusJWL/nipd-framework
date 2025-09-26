import numpy as np
import random
import json
import os

class SimpleQLearningAgent:
    def __init__(self, agent_id, input_dim = 4, learning_mode = 'static',
                 learning_rate = 0.1, discount_factor = 0.95, epsilon = 0.1,
                 batch_size = 32, update_frequency = 1, device = 'cpu'):
        self.agent_id = agent_id
        self.input_dim = input_dim
        self.learning_mode = learning_mode
        self.learning_rate = learning_rate
        self.discount_factor = discount_factor
        self.epsilon = epsilon
        self.batch_size = batch_size
        self.update_frequency = update_frequency
        self.device = device
        
        self.q_table = {}
        
        self.history = []
        self.last_state = None
        self.last_action = None

        self.cooperation_count = 0
        self.total_actions = 0
        
        self.decision_matrix = {
            'cooperate': {'cooperate': 0, 'defect': 0},
            'defect': {'cooperate': 0, 'defect': 0}
        }
        
        if learning_mode == 'online':
            from collections import deque
            self.opponent_history = deque(maxlen=10)
            self.own_history = deque(maxlen=10)
            self.reward_history = deque(maxlen=10)
            self.experience_buffer = deque(maxlen=batch_size * 4)
            self.update_count = 0
            self.opponent_defection_rate = 0.0
            self.opponent_cooperation_rate = 0.0
            self.recent_opponent_actions = deque(maxlen=5)
            self.last_reward = None
    
    def _discretize_state(self, obs: np.ndarray) -> str:
        own_prev = 'C' if obs[0] < 0.5 else 'D'

        neighbor_prev = 'C' if obs[1] < 0.5 else 'D'
        
        # Discretize cooperation rate into 3 levels
        if obs[2] < 0.33:
            coop_level = 'L'  # Low cooperation
        elif obs[2] < 0.67:
            coop_level = 'M'  # Medium cooperation
        else:
            coop_level = 'H'  # High cooperation
        
        # Discretize number of neighbors into 3 levels
        if obs[3] < 0.33:
            neighbor_level = 'L'  # Few neighbors
        elif obs[3] < 0.67:
            neighbor_level = 'M'  # Medium neighbors
        else:
            neighbor_level = 'H'  # Many neighbors
        
        state = f"{own_prev}_{neighbor_prev}_{coop_level}_{neighbor_level}"
        return state
    
    def get_action(self, obs: np.ndarray, deterministic: bool = False):
        state = self._discretize_state(obs)

        if state not in self.q_table:
            self.q_table[state] = {
                '0': random.uniform(-0.01, 0.01),  # 0=cooperate, small random value
                '1': random.uniform(-0.01, 0.01)   # 1=defect, small random value
            }

        if not deterministic and random.random() < self.epsilon:
            action = random.choice([0, 1])
        else:
            # Choose action with highest Q-value
            q_values = self.q_table[state]
            if q_values['0'] > q_values['1']:
                action = 0
            elif q_values['1'] > q_values['0']:
                action = 1
            else:
                # If equal, prefer cooperation
                action = 0

        self.last_state = state
        self.last_action = action

        if action == 0:
            self.cooperation_count += 1
        self.total_actions += 1

        if self.learning_mode == 'online':
            self.last_reward = None  # Will be set by update method
            
            # Update opponent modeling
            if len(obs) > 1:
                opponent_action = int(obs[1] > 0.5)
                self.opponent_history.append(opponent_action)
                self.own_history.append(action)
                
                if len(self.opponent_history) > 0:
                    self.opponent_defection_rate = sum(1 for a in self.opponent_history if a == 1) / len(self.opponent_history)
                    self.opponent_cooperation_rate = 1.0 - self.opponent_defection_rate
        
        if obs[0] < 0.5:
            if action == 0:
                self.decision_matrix['cooperate']['cooperate'] += 1
            else:
                self.decision_matrix['cooperate']['defect'] += 1
        else:
            if action == 0:
                self.decision_matrix['defect']['cooperate'] += 1
            else:
                self.decision_matrix['defect']['defect'] += 1
        
        return action, None, None
    
    def update(self, obs=None, action=None, reward=None, next_obs=None, done=None, 
               step=None, episode_moves=None, network=None, agent_id=None, **kwargs):
        # Extract what we need from the standardized interface
        if reward is None or next_obs is None:
            return
            
        if self.last_state is None or self.last_action is None:
            return

        if self.learning_mode == 'online':
            experience = (self.last_state, self.last_action, reward, next_obs)
            self.experience_buffer.append(experience)
            self.last_reward = reward
        
        next_state = self._discretize_state(next_obs)

        if next_state not in self.q_table:
            self.q_table[next_state] = {'0': 0.0, '1': 0.0}

        current_q = self.q_table[self.last_state][str(self.last_action)]
        max_next_q = max(self.q_table[next_state].values())
        
        new_q = current_q + self.learning_rate * (reward + self.discount_factor * max_next_q - current_q)
        self.q_table[self.last_state][str(self.last_action)] = new_q
        
        if self.learning_mode == 'online':
            self.update_count += 1
    
    def get_cooperation_rate(self) -> float:
        if self.total_actions == 0:
            return 0.0
        return self.cooperation_count / self.total_actions
    
    
    def reset(self):
        self.last_state = None
        self.last_action = None
        
        if self.learning_mode == 'online':
            self.experience_buffer.clear()
            self.opponent_history.clear()
            self.own_history.clear()
            self.reward_history.clear()
            self.update_count = 0
            self.last_reward = None
    
    def save(self, filepath: str):

        data = {
            'agent_id': self.agent_id,
            'input_dim': self.input_dim,
            'learning_rate': self.learning_rate,
            'discount_factor': self.discount_factor,
            'epsilon': self.epsilon,
            'q_table': self.q_table,
            'decision_matrix': self.decision_matrix,
            'learning_mode': self.learning_mode
        }
        
        if self.learning_mode == 'online':
            data.update({
                'opponent_defection_rate': getattr(self, 'opponent_defection_rate', 0.0),
                'opponent_cooperation_rate': getattr(self, 'opponent_cooperation_rate', 0.0),
                'update_count': getattr(self, 'update_count', 0)
            })
        
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        with open(filepath, 'w') as f:
            json.dump(data, f, indent=2)
    
    def load(self, filepath: str):
        with open(filepath, 'r') as f:
            data = json.load(f)
        
        self.agent_id = data['agent_id']
        self.input_dim = data['input_dim']
        self.learning_rate = data['learning_rate']
        self.discount_factor = data['discount_factor']
        self.epsilon = data['epsilon']
        self.q_table = data['q_table']
        self.decision_matrix = data['decision_matrix']
        
        if 'learning_mode' in data:
            self.learning_mode = data['learning_mode']
        
        if 'opponent_defection_rate' in data:
            self.opponent_defection_rate = data['opponent_defection_rate']
            self.opponent_cooperation_rate = data['opponent_cooperation_rate']
            self.update_count = data['update_count']
    
    
    def reset(self):
        """Reset agent state for new episode"""
        self.history = []
        self.last_state = None
        self.last_action = None



