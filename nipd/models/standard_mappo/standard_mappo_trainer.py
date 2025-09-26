import os
import logging
import numpy as np
import torch
from tqdm import tqdm

from nipd.network_tops import make_ring_net, make_sw_net, make_fc_net
from nipd.models.standard_mappo.standard_mappo_agent import StandardMAPPOAgent
from nipd.observation_utils import create_standard_observation, calculate_individual_rewards

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class StandardMAPPOTrainer:
    def __init__(self, config):
        self.config = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        if config['network_type'] == 'small_world':
            self.network = make_sw_net(config['num_agents'], config.get('rewire_prob', 0.1))
        elif config['network_type'] == 'ring':
            self.network = make_ring_net(config['num_agents'])
        elif config['network_type'] == 'full':
            self.network = make_fc_net(config['num_agents'])
        else:
            raise ValueError(f"Unknown network type: {config['network_type']}")

        self.agent = StandardMAPPOAgent(
            num_agents=config['num_agents'],
            local_obs_dim=config['local_obs_dim'],
            global_state_dim=config['global_state_dim'],
            learning_mode='static',
            lr_actor=config.get('lr_actor', 3e-4),
            lr_critic=config.get('lr_critic', 1e-3),
            gamma=config.get('gamma', 0.99),
            gae_lambda=config.get('gae_lambda', 0.95),
            clip_epsilon=config.get('clip_epsilon', 0.2),
            entropy_coef=config.get('entropy_coef', 0.01),
            value_coef=config.get('value_coef', 0.5),
            cooperation_bonus=config.get('cooperation_bonus', 0.0),
            max_grad_norm=config.get('max_grad_norm', 0.5),
            batch_size=config.get('batch_size', 32),
            device=str(self.device)
        )
        
        self.training_metrics = {
            'episode_rewards': [],
            'actor_losses': [],
            'critic_losses': [],
            'entropy_losses': [],
            'cooperation_rates': [],
            'episode_lengths': []
        }
        
        logger.info(f"Standard MAPPO Trainer initialized with {config['num_agents']} agents")
        logger.info(f"Network type: {config['network_type']}")
        logger.info(f"Device: {self.device}")


    def run_episode(self):
        episode_length = self.config.get('episode_length', 100)
        episode_moves = np.zeros((episode_length, self.config['num_agents']), dtype=int)
        episode_rewards = np.zeros((episode_length, self.config['num_agents']))

        hidden_states = None
        
        for step in range(episode_length):

            local_obs = []
            for agent_id in range(self.config['num_agents']):
                obs = create_standard_observation(agent_id, step, episode_moves, self.network, self.config['num_agents'])
                local_obs.append(obs)
            
            local_obs = np.array(local_obs)
            global_state = np.zeros(self.config['global_state_dim'])

            actions, log_probs, new_hidden_states = self.agent.get_action(
                local_obs, deterministic=False, hidden_state=hidden_states
            )

            episode_moves[step] = actions
            hidden_states = new_hidden_states

            rewards = calculate_individual_rewards(actions, self.network)
            episode_rewards[step] = rewards

            self.agent.store_experience(
                local_obs, global_state, actions, log_probs, rewards, hidden_states
            )

        total_rewards = np.sum(episode_rewards, axis=0)
        cooperation_rate = np.mean(episode_moves == 0)
        
        return {
            'total_rewards': total_rewards,
            'cooperation_rate': cooperation_rate,
            'episode_length': episode_length
        }

    def train_step(self):
        if self.agent.buffer.size >= self.config.get('batch_size', 32):
            actor_loss, critic_loss, entropy_loss = self.agent.update()
            return actor_loss, critic_loss, entropy_loss
        return 0.0, 0.0, 0.0

    def train(self, num_episodes):
        logger.info(f"Starting training for {num_episodes} episodes")
        
        for episode in tqdm(range(num_episodes), desc="Training MAPPO"):
            episode_stats = self.run_episode()

            actor_loss, critic_loss, entropy_loss = self.train_step()

            self.training_metrics['episode_rewards'].append(episode_stats['total_rewards'].mean())
            self.training_metrics['cooperation_rates'].append(episode_stats['cooperation_rate'])
            self.training_metrics['episode_lengths'].append(episode_stats['episode_length'])
            self.training_metrics['actor_losses'].append(actor_loss)
            self.training_metrics['critic_losses'].append(critic_loss)
            self.training_metrics['entropy_losses'].append(entropy_loss)

            if episode % 100 == 0:
                avg_reward = np.mean(self.training_metrics['episode_rewards'][-100:])
                avg_coop = np.mean(self.training_metrics['cooperation_rates'][-100:])
                logger.info(f"Episode {episode}: Avg Reward = {avg_reward:.3f}, Avg Cooperation = {avg_coop:.3f}")
        
        logger.info("Training completed!")

    def save_model(self, save_dir):

        os.makedirs(save_dir, exist_ok=True)
        model_path = os.path.join(save_dir, 'standard_mappo_model_final.pt')
        self.agent.save(model_path)
        
        metrics_path = os.path.join(save_dir, 'standard_mappo_training_metrics.npz')
        np.savez(metrics_path, **self.training_metrics)
        
        logger.info(f"Model saved to {model_path}")
        logger.info(f"Metrics saved to {metrics_path}")

if __name__ == "__main__":

    config = {
        'num_agents': 20,
        'network_type': 'small_world',
        'rewire_prob': 0.1,
        'local_obs_dim': 4,
        'global_state_dim': 2,
        'episode_length': 100,
        'num_episodes': 2000,
        'lr_actor': 3e-4,
        'lr_critic': 1e-3,
        'gamma': 0.99,
        'gae_lambda': 0.95,
        'clip_epsilon': 0.2,
        'entropy_coef': 0.01,
        'value_coef': 0.5,
        'cooperation_bonus': 0.0,
        'max_grad_norm': 0.5,
        'batch_size': 32
    }

    trainer = StandardMAPPOTrainer(config)
    trainer.train(config['num_episodes'])
    
    save_dir = "standard_mappo_models"
    trainer.save_model(save_dir)
    