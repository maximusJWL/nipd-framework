import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import logging

class LSTMNetwork(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super(LSTMNetwork, self).__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        
        self.lstm = nn.LSTM(input_dim, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, output_dim)
        self.activation = nn.Sigmoid()
        
    def forward(self, x, hidden_state=None):
        if hidden_state is None:
            batch_size = x.size(0)
            h0 = torch.zeros(1, batch_size, self.hidden_dim)
            c0 = torch.zeros(1, batch_size, self.hidden_dim)
            hidden_state = (h0, c0)
        
        lstm_out, new_hidden = self.lstm(x, hidden_state)
        last_output = lstm_out[:, -1, :]
        output = self.fc(last_output)
        
        return self.activation(output), new_hidden
    
    def get_action_probs(self, x, hidden_state=None):
        output, new_hidden = self.forward(x, hidden_state)
        cooperation_prob = output.squeeze()
        action_probs = torch.stack([cooperation_prob, 1 - cooperation_prob], dim=-1)
        return action_probs, new_hidden


class LOLAAgentV2:
    
    def __init__(self, agent_id, obs_dim=4, hidden_dim=64, lr_policy=0.1, lr_opponent=0.01, learning_mode='static'):
        self.agent_id = agent_id
        self.obs_dim = obs_dim
        self.hidden_dim = hidden_dim
        self.learning_mode = learning_mode
        
        # Policy network
        self.policy_net = LSTMNetwork(obs_dim, hidden_dim, 1)
        self.policy_optimiser = optim.Adam(self.policy_net.parameters(), lr=lr_policy)
        
        # Opponent modeling network
        self.opponent_net = LSTMNetwork(obs_dim, hidden_dim, 1)
        self.opponent_optimiser = optim.Adam(self.opponent_net.parameters(), lr=lr_opponent)
        
        self.policy_hidden = None
        self.opponent_hidden = None
        self.training_stats = {
            'policy_loss': [],
            'opponent_loss': [],
            'lola_correction': [],
            'cooperation_rate': []
        }
        
        logging.info(f"LOLA Agent V2 {agent_id} initialized with LSTM networks")
    
    def get_action(self, obs, deterministic=False):

        if not isinstance(obs, torch.Tensor):
            obs = torch.FloatTensor(obs).unsqueeze(0).unsqueeze(0)  # (1, 1, obs_dim)

        with torch.no_grad():
            action_probs, self.policy_hidden = self.policy_net.get_action_probs(obs, self.policy_hidden)
        
        if deterministic:
            action = torch.argmax(action_probs, dim=-1)
        else:
            dist = torch.distributions.Categorical(action_probs)
            action = dist.sample()
        
        return action.item(), action_probs, self.policy_hidden
    
    def predict_opponent_policy(self, obs):
        if not isinstance(obs, torch.Tensor):
            obs = torch.FloatTensor(obs).unsqueeze(0).unsqueeze(0) 
        with torch.no_grad():
            opponent_probs, self.opponent_hidden = self.opponent_net.get_action_probs(obs, self.opponent_hidden)
        
        return opponent_probs, self.opponent_hidden
    
    def update_opponent_model(self, obs, opponent_actions):
        if len(obs) == 0:
            return 0.0
        
        total_loss = 0.0

        for i, (ob, opp_actions) in enumerate(zip(obs, opponent_actions)):

            obs_tensor = torch.FloatTensor(ob).unsqueeze(0).unsqueeze(0)  # (1, 1, obs_dim)

            if isinstance(opp_actions, list) and len(opp_actions) > 0:

                avg_opponent_action = np.mean(opp_actions)
            else:
                avg_opponent_action = 0.0

            predicted_probs, _ = self.opponent_net.get_action_probs(obs_tensor, self.opponent_hidden)

            if predicted_probs.dim() == 2:
                predicted_coop_prob = predicted_probs[0, 0]
            else:
                predicted_coop_prob = predicted_probs[0]

            target_coop_prob = 1.0 - avg_opponent_action
            loss = nn.MSELoss()(predicted_coop_prob, torch.tensor(target_coop_prob, dtype=torch.float32))
            total_loss += loss

        avg_loss = total_loss / len(obs)

        self.opponent_optimiser.zero_grad()
        avg_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.opponent_net.parameters(), 1.0)
        self.opponent_optimiser.step()
        
        self.training_stats['opponent_loss'].append(avg_loss.item())
        return avg_loss.item()
    
    def compute_lola_gradient(self, obs, action, reward):

        if not isinstance(obs, torch.Tensor):
            obs = torch.FloatTensor(obs).unsqueeze(0).unsqueeze(0)
        action_tensor = torch.LongTensor([action])
        reward_tensor = torch.FloatTensor([reward])

        action_probs, _ = self.policy_net.get_action_probs(obs, None)

        if action_probs.dim() == 2:
            log_prob = torch.log(action_probs[0, action] + 1e-8)
        else:
            log_prob = torch.log(action_probs[action] + 1e-8)
        standard_gradient = -log_prob * reward_tensor
        

        try:

            if action_probs.dim() == 2:
                our_policy = action_probs[0, 0]
            else:
                our_policy = action_probs[0]

            opponent_probs, _ = self.predict_opponent_policy(obs)
            if opponent_probs.dim() == 2:
                opponent_policy = opponent_probs[0, 0]
            else:
                opponent_policy = opponent_probs[0]


            opponent_cooperation_incentive = our_policy * 2.0 - 1.0
            opponent_lr = 0.3
            opponent_policy_update = opponent_lr * opponent_cooperation_incentive
            updated_opponent_policy = torch.clamp(opponent_policy + opponent_policy_update, 0.0, 1.0)
            
            our_future_reward = (
                our_policy * updated_opponent_policy * 3.0 +
                our_policy * (1 - updated_opponent_policy) * 0.0 +
                (1 - our_policy) * updated_opponent_policy * 5.0 +
                (1 - our_policy) * (1 - updated_opponent_policy) * 1.0
            )

            future_reward_grad = torch.autograd.grad(
                our_future_reward, our_policy, create_graph=True, retain_graph=True
            )[0]
            
            lola_correction = torch.clamp((future_reward_grad * 10.0), -3.0, 3.0)
            
            self.training_stats['lola_correction'].append(lola_correction.item() if hasattr(lola_correction, 'item') else float(lola_correction))
            
            return standard_gradient + lola_correction
            
        except Exception as e:
            logging.warning(f"Agent {self.agent_id}: LOLA correction failed: {e}")
            return standard_gradient
    
    def update_policy(self, obs, actions, rewards):
        if len(obs) == 0:
            return 0.0
        
        # Apply LOLA corrections first
        for i, (ob, action, reward) in enumerate(zip(obs, actions, rewards)):
            self._apply_lola_correction(ob, action, reward)
        
        # Then apply standard policy gradient
        total_loss = 0.0
        for i, (ob, action, reward) in enumerate(zip(obs, actions, rewards)):
            if not isinstance(ob, torch.Tensor):
                ob = torch.FloatTensor(ob).unsqueeze(0).unsqueeze(0)
            
            action_probs, _ = self.policy_net.get_action_probs(ob, None)
            if action_probs.dim() == 2:
                log_prob = torch.log(action_probs[0, action] + 1e-8)
            else:
                log_prob = torch.log(action_probs[action] + 1e-8)
            
            standard_loss = -log_prob * reward
            total_loss += standard_loss

        policy_loss = total_loss / len(obs)
        
        self.policy_optimiser.zero_grad()
        policy_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), 1.0)
        self.policy_optimiser.step()
        
        self.training_stats['policy_loss'].append(policy_loss.item())

        cooperation_rate = np.mean([1 - a for a in actions])  # 0=cooperate, 1=defect
        self.training_stats['cooperation_rate'].append(cooperation_rate)
        
        return {
            'policy_loss': policy_loss.item(),
            'cooperation_rate': cooperation_rate,
            'lola_correction': np.mean(self.training_stats['lola_correction'][-len(obs):]) if len(self.training_stats['lola_correction']) >= len(obs) else 0.0
        }
    
    def _apply_lola_correction(self, obs, action, reward):
        try:
            if not isinstance(obs, torch.Tensor):
                obs = torch.FloatTensor(obs).unsqueeze(0).unsqueeze(0)
            obs.requires_grad_(True)
            
            action_probs, _ = self.policy_net.get_action_probs(obs, None)
            if action_probs.dim() == 2:
                our_policy = action_probs[0, 0]
            else:
                our_policy = action_probs[0]
            
            if not our_policy.requires_grad:
                our_policy = our_policy.detach().requires_grad_(True)
            
            with torch.no_grad():
                opponent_probs, _ = self.predict_opponent_policy(obs)
                if opponent_probs.dim() == 2:
                    opponent_policy = opponent_probs[0, 0]
                else:
                    opponent_policy = opponent_probs[0]
            
            opponent_cooperation_incentive = our_policy * 2.0 - 1.0
            opponent_lr = 0.3
            opponent_policy_update = opponent_lr * opponent_cooperation_incentive
            updated_opponent_policy = torch.clamp(opponent_policy + opponent_policy_update, 0.0, 1.0)
            
            our_future_reward = (
                our_policy * updated_opponent_policy * 3.0 +
                our_policy * (1 - updated_opponent_policy) * 0.0 +
                (1 - our_policy) * updated_opponent_policy * 5.0 +
                (1 - our_policy) * (1 - updated_opponent_policy) * 1.0
            )
            
            if our_future_reward.requires_grad and our_policy.requires_grad:
                future_reward_grad = torch.autograd.grad(
                    our_future_reward, our_policy, 
                    create_graph=True, retain_graph=True, allow_unused=True
                )[0]
                
                if future_reward_grad is not None:
                    lola_correction = torch.clamp((future_reward_grad * 10.0), -3.0, 3.0)
                    
                    self.policy_optimiser.zero_grad()
                    our_future_reward.backward(retain_graph=True)
                    torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), 1.0)
                    self.policy_optimiser.step()
                    
                    correction_val = lola_correction.item() if hasattr(lola_correction, 'item') else float(lola_correction)
                    self.training_stats['lola_correction'].append(correction_val)
                else:
                    self.training_stats['lola_correction'].append(0.0)
            else:
                self.training_stats['lola_correction'].append(0.0)
            
        except Exception as e:
            logging.warning(f"LOLA correction failed: {e}")
            self.training_stats['lola_correction'].append(0.0)
    
    def update(self, obs=None, action=None, reward=None, next_obs=None, done=None, 
               step=None, episode_moves=None, network=None, agent_id=None, **kwargs):
        if obs is None or action is None or reward is None:
            return    
        if len(obs) == 0:
            return
        if network is not None and agent_id is not None and episode_moves is not None:
            neighbors = np.where(network[agent_id] == 1)[0]
            opponent_actions = []
            for neighbor_id in neighbors:
                if neighbor_id != agent_id:
                    opponent_actions.append(episode_moves[step, neighbor_id])
            
            if len(opponent_actions) > 0:
                self.update_opponent_model([obs], [opponent_actions])

        return self.update_policy([obs], [action], [reward])
    
    def reset_hidden_states(self):

        self.policy_hidden = None
        self.opponent_hidden = None
    
    def save(self, filepath):

        torch.save({
            'policy_net': self.policy_net.state_dict(),
            'opponent_net': self.opponent_net.state_dict(),
            'policy_optimiser': self.policy_optimiser.state_dict(),
            'opponent_optimiser': self.opponent_optimiser.state_dict(),
            'training_stats': self.training_stats
        }, filepath)
    
    def load(self, filepath):

        checkpoint = torch.load(filepath, weights_only=False)
        self.policy_net.load_state_dict(checkpoint['policy_net'])
        self.opponent_net.load_state_dict(checkpoint['opponent_net'])
        self.policy_optimiser.load_state_dict(checkpoint['policy_optimizer'])
        self.opponent_optimiser.load_state_dict(checkpoint['opponent_optimizer'])
        self.training_stats = checkpoint['training_stats']
