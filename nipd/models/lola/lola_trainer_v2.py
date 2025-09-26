import numpy as np
import matplotlib.pyplot as plt
import logging
from tqdm import tqdm

from nipd.models.lola.lola_agent_v2 import LOLAAgentV2
from nipd.network_tops import make_sw_net

class LOLATrainerV2:
    def __init__(self, config):
        self.config = config
        self.num_agents = config['num_agents']
        self.episode_length = config.get('episode_length', 100)
        self.network_type = config.get('network_type', 'small_world')

        if self.network_type == 'small_world':
            self.network = make_sw_net(self.num_agents, k_neighbours=4, p_rewire=0.1)
        else:
            raise ValueError(f"Unsupported network type: {self.network_type}")

        self.agents = []
        for i in range(self.num_agents):
            agent = LOLAAgentV2(
                agent_id=i,
                obs_dim=config.get('obs_dim', 4),
                hidden_dim=config.get('hidden_dim', 32),
                lr_policy=config.get('lr_policy', 0.01),
                lr_opponent=config.get('lr_opponent', 0.01)
            )
            self.agents.append(agent)

        self.training_metrics = {
            'episode_rewards': [],
            'cooperation_rates': [],
            'policy_losses': [],
            'opponent_losses': [],
            'lola_corrections': []
        }
        
        logging.info(f"LOLA Trainer V2 initialized with {self.num_agents} agents")
        logging.info(f"Network type: {self.network_type}")
    
    def create_observation(self, agent_id, step, episode_moves):

        obs = np.zeros(4)

        if step > 0:
            obs[0] = episode_moves[step-1, agent_id]
        else:
            obs[0] = 0.0  # Start with cooperation

        neighbors = np.where(self.network[agent_id] == 1)[0]
        if len(neighbors) > 0:
            neighbor_actions = [episode_moves[step, n] for n in neighbors if step > 0]
            if len(neighbor_actions) > 0:
                obs[1] = np.mean(neighbor_actions)
            else:
                obs[1] = 0.5  # Neutral
        else:
            obs[1] = 0.5
        
        if len(neighbors) > 0 and step > 0:
            neighbor_coop_rate = np.mean([1 - episode_moves[step-1, n] for n in neighbors])
            obs[2] = neighbor_coop_rate
        else:
            obs[2] = 0.5  # Neutral
        
        obs[3] = len(neighbors) / (self.num_agents - 1)
        
        return obs
    
    def calculate_rewards(self, actions):
        payoff_matrix = np.array([[3, 0], [5, 1]])  # [cooperate, defect] x [cooperate, defect]
        rewards = np.zeros(self.num_agents)
        
        for agent_id in range(self.num_agents):
            neighbors = np.where(self.network[agent_id] == 1)[0]
            total_reward = 0.0
            
            for neighbor_id in neighbors:
                own_action = actions[agent_id]
                neighbor_action = actions[neighbor_id]
                payoff = payoff_matrix[own_action, neighbor_action]
                total_reward += payoff
            
            if len(neighbors) > 0:
                rewards[agent_id] = total_reward / len(neighbors)
            else:
                rewards[agent_id] = 0.0
        
        return rewards
    
    def run_episode(self):

        episode_moves = np.zeros((self.episode_length, self.num_agents), dtype=int)
        episode_rewards = np.zeros((self.episode_length, self.num_agents))

        episode_data = {agent_id: {'obs': [], 'actions': [], 'rewards': [], 'opponent_actions': []} 
                       for agent_id in range(self.num_agents)}
        
        for step in range(self.episode_length):
            actions = np.zeros(self.num_agents, dtype=int)
            for agent_id in range(self.num_agents):
                obs = self.create_observation(agent_id, step, episode_moves)
                action, _, _ = self.agents[agent_id].get_action(obs, deterministic=False)
                actions[agent_id] = action

            episode_moves[step] = actions

            rewards = self.calculate_rewards(actions)
            episode_rewards[step] = rewards

            for agent_id in range(self.num_agents):
                obs = self.create_observation(agent_id, step, episode_moves)
                episode_data[agent_id]['obs'].append(obs)
                episode_data[agent_id]['actions'].append(actions[agent_id])
                episode_data[agent_id]['rewards'].append(rewards[agent_id])

                neighbors = np.where(self.network[agent_id] == 1)[0]
                neighbor_actions = [actions[n] for n in neighbors] if len(neighbors) > 0 else [0]
                episode_data[agent_id]['opponent_actions'].append(neighbor_actions)

        episode_policy_losses = []
        episode_opponent_losses = []
        episode_lola_corrections = []
        
        for agent_id in range(self.num_agents):
            if len(episode_data[agent_id]['obs']) > 0:

                self.agents[agent_id].reset_hidden_states()

                results = self.agents[agent_id].update(
                    episode_data[agent_id]['obs'],
                    episode_data[agent_id]['actions'],
                    episode_data[agent_id]['rewards'],
                    episode_data[agent_id]['opponent_actions']
                )
                
                if results:
                    episode_policy_losses.append(results['policy_loss'])
                    episode_lola_corrections.append(results['lola_correction'])

                if self.agents[agent_id].training_stats['opponent_loss']:
                    episode_opponent_losses.append(self.agents[agent_id].training_stats['opponent_loss'][-1])

        total_rewards = np.sum(episode_rewards, axis=0)
        cooperation_rate = np.mean(episode_moves == 0)
        
        return {
            'total_rewards': total_rewards,
            'cooperation_rate': cooperation_rate,
            'episode_length': self.episode_length,
            'policy_loss': np.mean(episode_policy_losses) if episode_policy_losses else 0.0,
            'opponent_loss': np.mean(episode_opponent_losses) if episode_opponent_losses else 0.0,
            'lola_correction': np.mean(episode_lola_corrections) if episode_lola_corrections else 0.0
        }
    
    def train(self, num_episodes):

        logging.info(f"Starting training for {num_episodes} episodes")
        
        for episode in tqdm(range(num_episodes), desc="Training LOLA V2"):
            episode_stats = self.run_episode()

            self.training_metrics['episode_rewards'].append(np.mean(episode_stats['total_rewards']))
            self.training_metrics['cooperation_rates'].append(episode_stats['cooperation_rate'])
            self.training_metrics['policy_losses'].append(episode_stats['policy_loss'])
            self.training_metrics['opponent_losses'].append(episode_stats['opponent_loss'])
            self.training_metrics['lola_corrections'].append(episode_stats['lola_correction'])

            if episode % 5 == 0:
                logging.info(f"Episode {episode}: "
                           f"Cooperation Rate: {episode_stats['cooperation_rate']:.3f}, "
                           f"Avg Reward: {np.mean(episode_stats['total_rewards']):.3f}, "
                           f"Policy Loss: {episode_stats['policy_loss']:.6f}, "
                           f"LOLA Correction: {episode_stats['lola_correction']:.6f}")
            

        logging.info("Training completed")
        self.plot_training_metrics()
        self.save_models()
    
    def plot_training_metrics(self):
        import os
        import matplotlib
        matplotlib.use('Agg')  # Use non-interactive backend

        metrics_dir = "nipd/models/lola/lola_v2_models/training_metrics"
        os.makedirs(metrics_dir, exist_ok=True)
        
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        fig.suptitle('LOLA V2 Training Metrics')
        
        axes[0, 0].plot(self.training_metrics['episode_rewards'])
        axes[0, 0].set_title('Episode Rewards')
        axes[0, 0].set_xlabel('Episode')
        axes[0, 0].set_ylabel('Average Reward')

        axes[0, 1].plot(self.training_metrics['cooperation_rates'])
        axes[0, 1].set_title('Cooperation Rate')
        axes[0, 1].set_xlabel('Episode')
        axes[0, 1].set_ylabel('Cooperation Rate')
        axes[0, 1].set_ylim(0, 1)

        axes[0, 2].plot(self.training_metrics['policy_losses'])
        axes[0, 2].set_title('Policy Loss')
        axes[0, 2].set_xlabel('Episode')
        axes[0, 2].set_ylabel('Policy Loss')
        
        axes[1, 0].plot(self.training_metrics['opponent_losses'])
        axes[1, 0].set_title('Opponent Loss')
        axes[1, 0].set_xlabel('Episode')
        axes[1, 0].set_ylabel('Opponent Loss')

        axes[1, 1].plot(self.training_metrics['lola_corrections'])
        axes[1, 1].set_title('LOLA Correction Magnitude')
        axes[1, 1].set_xlabel('Episode')
        axes[1, 1].set_ylabel('LOLA Correction')
        
        plt.tight_layout()
        
        plot_path = os.path.join(metrics_dir, 'lola_v2_training_metrics.png')
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        logging.info(f"Training metrics plot saved to {plot_path}")
    
    def save_models(self):
        import os
        model_dir = "nipd/models/lola/lola_v2_models"
        os.makedirs(model_dir, exist_ok=True)
        
        for i, agent in enumerate(self.agents):
            model_path = os.path.join(model_dir, f"lola_v2_agent_{i}_final.pt")
            agent.save(model_path)
            logging.info(f"LOLA V2 Agent {i} saved to {model_path}")
        
        metrics_path = os.path.join(model_dir, "lola_v2_training_metrics.npz")
        np.savez(metrics_path, **self.training_metrics)
        logging.info(f"Training metrics saved to {metrics_path}")



if __name__ == "__main__":

    logging.basicConfig(level=logging.INFO)
    config = {
        'num_agents': 10,
        'episode_length': 100,
        'network_type': 'small_world',
        'obs_dim': 4,
        'hidden_dim': 64,
        'lr_policy': 0.01,
        'lr_opponent': 0.01,
        'num_episodes': 30
    }
    
    trainer = LOLATrainerV2(config)
    trainer.train(config['num_episodes'])
