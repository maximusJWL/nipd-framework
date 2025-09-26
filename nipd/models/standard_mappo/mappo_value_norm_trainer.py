import os
import sys
import logging
import numpy as np
import torch
from tqdm import tqdm


sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..'))

from nipd.network_tops import make_ring_net, make_sw_net, make_fc_net
from nipd.models.standard_mappo.standard_mappo_agent import StandardMAPPOAgent
from nipd.observation_utils import create_standard_observation, calculate_individual_rewards

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class MAPPOValueNormTrainer:

    def __init__(self, config):
        self.config = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        if config['network_type'] == 'small_world':
            self.network = make_sw_net(config['num_agents'], config.get('k_neighbours', 4), config.get('rewire_prob', 0.1))
        elif config['network_type'] == 'ring':
            self.network = make_ring_net(config['num_agents'], config.get('k_neighbours', 4))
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
            batch_size=config.get('batch_size', 16),
            device=str(self.device)
        )
        
        self.training_metrics = {
            'episode_rewards': [],
            'actor_losses': [],
            'critic_losses': [],
            'entropy_losses': [],
            'cooperation_rates': [],
            'episode_lengths': [],
            'value_norms': []
        }
        
        logger.info(f"MAPPO Value Norm Trainer initialized with {config['num_agents']} agents")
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
            
            actions, log_probs, new_hidden_states = self.agent.get_action(
                local_obs, deterministic=False, hidden_states=hidden_states
            )

            episode_moves[step] = actions
            hidden_states = new_hidden_states

            rewards = calculate_individual_rewards(actions, self.network, average_neighbor_rewards=True)
            episode_rewards[step] = rewards

            cooperation_rate = np.mean(actions == 0)
            
            action_counts = np.bincount(actions, minlength=2)
            mode_action = np.argmax(action_counts)
            mode_action_ratio = np.max(action_counts) / len(actions)
            
            obs_2_neighbor_coop_rate = local_obs[:, 2]
            obs_3_neighbor_count = local_obs[:, 3]

            reward_mean = np.mean(rewards)

            global_state = np.array([
                cooperation_rate,                    # 0 - overall cooperation rate
                mode_action,                         # 1 - most popular action (0 or 1)
                mode_action_ratio,                   # 2 - ratio of agents taking mode action
                np.mean(obs_2_neighbor_coop_rate),   # 3 - mean neighbor cooperation rate
                np.mean(obs_3_neighbor_count),       # 4 - mean normalised neighbor count
                reward_mean                          # 5 - mean reward
            ], dtype=np.float32)
            
            values, critic_hidden = self.agent.get_value(global_state, hidden_states[0] if hidden_states else None)
            
            dones = np.zeros(self.config['num_agents'], dtype=bool)

            actor_hidden_states = hidden_states if hidden_states else None
            
            self.agent.store_experience(
                local_obs, global_state, actions, rewards, values, log_probs, dones,
                actor_hidden_states, critic_hidden
            )
        

        avg_rewards_per_agent = np.mean(episode_rewards, axis=0)
        cooperation_rate = np.mean(episode_moves == 0)
        
        return {
            'total_rewards': avg_rewards_per_agent,
            'cooperation_rate': cooperation_rate,
            'episode_length': episode_length
        }

    def train_step(self):
        if self.agent.buffer.size >= self.config.get('batch_size', 16):
            metrics = self.agent.update()
            actor_loss = metrics.get('actor_loss', 0.0)
            critic_loss = metrics.get('critic_loss', 0.0)
            entropy_loss = metrics.get('entropy', 0.0)
            
            value_norm = 0.0
            if hasattr(self.agent, 'critic') and hasattr(self.agent.critic, 'parameters'):
                for param in self.agent.critic.parameters():
                    value_norm += param.data.norm(2).item() ** 2
                value_norm = value_norm ** 0.5
            
            return actor_loss, critic_loss, entropy_loss, value_norm
        return 0.0, 0.0, 0.0, 0.0

    def train(self, num_episodes):
        logger.info(f"Starting training for {num_episodes} episodes")
        
        for episode in tqdm(range(num_episodes), desc="Training MAPPO Value Norm"):

            episode_stats = self.run_episode()
            if episode % 10 == 0 and self.agent.buffer.size >= self.config.get('batch_size', 32):
                actor_loss, critic_loss, entropy_loss, value_norm = self.train_step()
                # Clear buffer after update
                if self.agent.buffer.size >= self.agent.buffer.max_size:
                    self.agent.buffer.clear()
            else:
                actor_loss, critic_loss, entropy_loss, value_norm = 0.0, 0.0, 0.0, 0.0

            self.training_metrics['episode_rewards'].append(episode_stats['total_rewards'].mean())
            self.training_metrics['cooperation_rates'].append(episode_stats['cooperation_rate'])
            self.training_metrics['episode_lengths'].append(episode_stats['episode_length'])
            self.training_metrics['actor_losses'].append(actor_loss)
            self.training_metrics['critic_losses'].append(critic_loss)
            self.training_metrics['entropy_losses'].append(entropy_loss)
            self.training_metrics['value_norms'].append(value_norm)

            if episode % 10 == 0:
                avg_reward = np.mean(self.training_metrics['episode_rewards'][-10:])
                avg_coop = np.mean(self.training_metrics['cooperation_rates'][-10:])
                logger.info(f"Episode {episode}: Avg Reward = {avg_reward:.3f}, Avg Cooperation = {avg_coop:.3f}, Value Norm = {value_norm:.3f}")
        
        logger.info("Training completed!")

    def save_model(self, save_dir):
        os.makedirs(save_dir, exist_ok=True)

        model_path = os.path.join(save_dir, 'value_norm_mappo_model_final.pt')
        self.agent.save(model_path)
        

        metrics_path = os.path.join(save_dir, 'value_norm_mappo_training_metrics.npz')
        np.savez(metrics_path, **self.training_metrics)
        
        logger.info(f"Model saved to {model_path}")
        logger.info(f"Metrics saved to {metrics_path}")
        
        self._generate_training_plots(save_dir)
    
    def _generate_training_plots(self, save_dir):
        try:
            import matplotlib.pyplot as plt

            fig, axes = plt.subplots(2, 3, figsize=(18, 12))
            fig.suptitle('MAPPO Value Norm Training Metrics', fontsize=16)
            
            episodes = range(len(self.training_metrics['episode_rewards']))
            
            axes[0, 0].plot(episodes, self.training_metrics['episode_rewards'])
            axes[0, 0].set_title('Episode Rewards')
            axes[0, 0].set_xlabel('Episode')
            axes[0, 0].set_ylabel('Average Reward')
            axes[0, 0].grid(True)

            axes[0, 1].plot(episodes, self.training_metrics['cooperation_rates'])
            axes[0, 1].set_title('Cooperation Rates')
            axes[0, 1].set_xlabel('Episode')
            axes[0, 1].set_ylabel('Cooperation Rate')
            axes[0, 1].set_ylim(0, 1)
            axes[0, 1].grid(True)

            axes[0, 2].plot(episodes, self.training_metrics['actor_losses'])
            axes[0, 2].set_title('Actor Losses')
            axes[0, 2].set_xlabel('Episode')
            axes[0, 2].set_ylabel('Actor Loss')
            axes[0, 2].grid(True)
            
            axes[1, 0].plot(episodes, self.training_metrics['critic_losses'])
            axes[1, 0].set_title('Critic Losses')
            axes[1, 0].set_xlabel('Episode')
            axes[1, 0].set_ylabel('Critic Loss')
            axes[1, 0].grid(True)

            axes[1, 1].plot(episodes, self.training_metrics['entropy_losses'])
            axes[1, 1].set_title('Entropy Losses')
            axes[1, 1].set_xlabel('Episode')
            axes[1, 1].set_ylabel('Entropy Loss')
            axes[1, 1].grid(True)

            axes[1, 2].plot(episodes, self.training_metrics['value_norms'])
            axes[1, 2].set_title('Value Network Norms')
            axes[1, 2].set_xlabel('Episode')
            axes[1, 2].set_ylabel('Value Norm')
            axes[1, 2].grid(True)
            
            plt.tight_layout()

            plot_path = os.path.join(save_dir, 'value_norm_mappo_comprehensive_training_curves.png')
            plt.savefig(plot_path, dpi=300, bbox_inches='tight')
            plt.close()
            
            logger.info(f"Training plots saved to {plot_path}")
            
        except Exception as e:
            logger.warning(f"Could not generate training plots: {e}")


if __name__ == "__main__":

    config = {
        'num_agents': 20,
        'network_type': 'small_world',
        'k_neighbours': 4,
        'rewire_prob': 0.1,
        'local_obs_dim': 4,
        'global_state_dim': 6,
        'episode_length': 10,
        'num_episodes': 200,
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

    trainer = MAPPOValueNormTrainer(config)
    trainer.train(config['num_episodes'])
    
    save_dir = "nipd/models/standard_mappo/mappo_models_value_norm"
    trainer.save_model(save_dir)
