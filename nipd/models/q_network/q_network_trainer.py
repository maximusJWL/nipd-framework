import numpy as np
import torch
import logging
import time
import os
import matplotlib.pyplot as plt
from collections import defaultdict
from tqdm import tqdm


from nipd.models.q_network.q_network_agent import QNetworkAgent
from nipd.network_environment import initialise_network
from nipd.observation_utils import create_standard_observation, calculate_individual_rewards


logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

class QNetworkTrainer:

    def __init__(self, config):
        self.config = config
        
        self.num_players = config['num_players']
        self.env_type = config['env_type']
        self.k_neighbours = config['k_neighbours']
        self.rewire_prob = config.get('rewire_prob', 0.1)
        self.reward_matrix = np.array(config['reward_matrix'])
        
        self.num_q_agents = config['num_q_agents']
        self.total_timesteps = config['total_timesteps']
        self.episode_length = config['episode_length']
        self.update_frequency = config.get('update_frequency', 4)
        self.target_update_frequency = config.get('target_update_frequency', 1000)
        
        self.lr_start = config.get('lr', 1e-3)
        self.lr_decay_rate = config.get('lr_decay_rate', 0.999)
        
        self.temperature_start = config.get('temperature_start', 2.0)
        self.temperature_end = config.get('temperature_end', 0.1)
        self.temperature_decay = config.get('temperature_decay', 0.995)
        
        self._setup_environment()
        
        self.agents = self._initialise_agents()
        
        self.training_metrics = defaultdict(list)

        self.detailed_metrics = {
            'q_table_updates': [],
            'temperature_values': [],
            'learning_rates': [],
            'cooperation_rates': [],
            'rewards': [],
            'episode_numbers': [],
            'agent_ids': [],
            'exploration_rates': [],
            'q_table_entropy': []
        }
        
        self.save_dir = config.get('save_dir', 'q_network_models')
        os.makedirs(self.save_dir, exist_ok=True)
        
        logging.info("Q-Network Trainer initialised successfully")
        logging.info(f"Environment: {self.num_players} players, {self.num_q_agents} Q-Network agents")
        logging.info(f"Total timesteps: {self.total_timesteps}, Episode length: {self.episode_length}")

        logging.info(f"Learning rate: {self.lr_start:.2e}")
        logging.info(f"Q-learning parameters - Gamma: {self.config.get('gamma', 0.99)}, Temperature start: {self.temperature_start}")
        logging.info(f"Training parameters - Update freq: {self.update_frequency}, Target update freq: {self.target_update_frequency}")
        
    def _anneal_learning_rates(self, timestep: int):
        for agent in self.agents:
            if hasattr(agent, 'optimizer'):
                new_lr = self.lr_start * (self.lr_decay_rate ** (timestep / 1000))
                for param_group in agent.optimizer.param_groups:
                    param_group['lr'] = new_lr
    
    def _setup_environment(self):
        player_types = ['q_network'] * self.num_players
        network, _ = initialise_network(
            self.env_type, 
            self.num_players, 
            player_types, 
            self.k_neighbours, 
            self.rewire_prob
        )
        self.network = network
        logging.info(f"Training environment setup complete")
        logging.info(f"Network type: {self.env_type}, Rewire prob: {self.rewire_prob}")
    
    def _initialise_agents(self):
        agents = []
        
        for i in range(self.num_q_agents):
            agent = QNetworkAgent(
                agent_id=i,
                input_dim=4,
                hidden_dim=64,
                lr=self.config.get('lr', 1e-3),
                gamma=self.config.get('gamma', 0.99),
                temperature=self.temperature_start
            )
            agents.append(agent)
        
        logging.info(f"Initialised {len(agents)} Q-Network agents")
        return agents
    
    def _log_detailed_metrics(self, timestep, episode, metrics, agent_id = None):

        self.detailed_metrics['q_table_updates'].append(metrics['q_loss'])

        if agent_id is not None and agent_id < len(self.agents):
            agent = self.agents[agent_id]
            if hasattr(agent, 'get_policy_entropy'):
                entropy = agent.get_policy_entropy()
                self.detailed_metrics['q_table_entropy'].append(entropy)
        
        self.detailed_metrics['exploration_rates'].append(metrics['exploration_rate'])

        if agent_id is not None and agent_id < len(self.agents):
            agent = self.agents[agent_id]
            if hasattr(agent, 'optimizer'):
                current_lr = agent.optimizer.param_groups[0]['lr']
                self.detailed_metrics['learning_rates'].append(current_lr)

        self.detailed_metrics['episode_numbers'].append(episode)
        self.detailed_metrics['rewards'].append(metrics['avg_reward'])

        self.detailed_metrics['cooperation_rates'].append(metrics['cooperation_rate'])

        if hasattr(self, 'temperature'):
            self.detailed_metrics['temperature_values'].append(self.temperature)
        else:
            if self.agents:
                self.detailed_metrics['temperature_values'].append(self.agents[0].temperature)

        if agent_id is not None:
            self.detailed_metrics['agent_ids'].append(agent_id)
    
    
    def train_episode(self):
        episode_rewards = np.zeros(self.num_players)
        episode_actions = np.zeros((self.episode_length, self.num_players), dtype=np.int64)
        episode_observations = np.zeros((self.episode_length, self.num_players, 4))
        episode_rewards_per_step = np.zeros((self.episode_length, self.num_players))
        
        hidden_states = [agent.get_initial_hidden_states() for agent in self.agents]

        for step in range(self.episode_length):
            actions = np.zeros(self.num_players, dtype=np.int64)

            for agent_id in range(self.num_players):
                if agent_id < len(self.agents):
                    obs = create_standard_observation(agent_id, step, episode_actions, self.network, self.num_players)
                    episode_observations[step, agent_id] = obs
                    
                    action, _, new_hidden = self.agents[agent_id].get_action(obs, deterministic=False, hidden_state=hidden_states[agent_id])
                    hidden_states[agent_id] = new_hidden
                    actions[agent_id] = action
                else:
                    actions[agent_id] = 0  #default to cooperate
            
            episode_actions[step] = actions
            
            rewards = calculate_individual_rewards(actions, self.network, self.reward_matrix, average_neighbor_rewards=False)
            episode_rewards_per_step[step] = rewards
            episode_rewards += rewards
            
            if step > 0:
                for agent_id in range(min(self.num_q_agents, self.num_players)):
                    current_obs = episode_observations[step - 1, agent_id]
                    next_obs = episode_observations[step, agent_id]
                    action = episode_actions[step - 1, agent_id]
                    reward = episode_rewards_per_step[step - 1, agent_id]
                    done = (step == self.episode_length - 1)
                    
                    self.agents[agent_id].store_experience(
                        current_obs, action, reward, next_obs, done
                    )
        
        total_neighbor_interactions = 0
        for i in range(self.num_players):
            neighbors = np.where(self.network[i] == 1)[0]
            total_neighbor_interactions += len(neighbors) * self.episode_length

        if total_neighbor_interactions > 0:
            avg_reward_per_neighbor = np.sum(episode_rewards) / total_neighbor_interactions
        else:
            avg_reward_per_neighbor = 0.0
            
        cooperation_rate = np.mean(episode_actions == 0)
        
        return {
            'episode_reward': avg_reward_per_neighbor,
            'episode_cooperation_rate': cooperation_rate,
            'episode_actions': episode_actions,
            'episode_observations': episode_observations
        }
    
    def train(self):
        logging.info("Starting Q-Network training...")
        logging.info(f"Total timesteps: {self.total_timesteps}")
        logging.info(f"Episode length: {self.episode_length}")
        
        start_time = time.time()
        timestep = 0
        episode = 0
        best_cooperation_rate = 0.0

        total_episodes = self.total_timesteps // self.episode_length
        with tqdm(total=total_episodes, desc="Q-Network Training Progress", ncols=100) as main_pbar:
            while timestep < self.total_timesteps:
                episode_metrics = self.train_episode()
                episode += 1
                timestep += self.episode_length
                
                episode_losses = []
                for agent in self.agents:

                    for _ in range(self.update_frequency):
                        loss = agent.train_step()
                        if loss is not None:
                            episode_losses.append(loss)

                    if episode % self.target_update_frequency == 0:
                        agent.target_network.load_state_dict(agent.q_network.state_dict())

                for agent in self.agents:
                    agent.temperature = max(self.temperature_end, agent.temperature * self.temperature_decay)

                self._anneal_learning_rates(timestep)

                main_pbar.set_postfix({
                    'Episode': f'{episode}/{total_episodes}',
                    'Timestep': f'{timestep}/{self.total_timesteps}',
                    'Reward': f'{episode_metrics.get("episode_reward", 0.0):.2f}',
                    'Coop': f'{episode_metrics.get("episode_cooperation_rate", 0.0):.2f}',
                    'Temperature': f'{self.agents[0].temperature:.3f}'
                })
                main_pbar.update(1)

                self.training_metrics['episode_reward'].append(episode_metrics['episode_reward'])
                self.training_metrics['episode_cooperation_rate'].append(episode_metrics['episode_cooperation_rate'])
                if episode_losses:
                    self.training_metrics['episode_loss'].append(np.mean(episode_losses))

                episode_metrics_with_loss = episode_metrics.copy()
                episode_metrics_with_loss['episode_loss'] = np.mean(episode_losses) if episode_losses else 0.0
                
                self._log_detailed_metrics(timestep, episode, episode_metrics_with_loss)
                if episode % 5 == 0:
                    elapsed_time = time.time() - start_time
                    coop_rate = episode_metrics['episode_cooperation_rate']
                    reward = episode_metrics['episode_reward']
                    loss = np.mean(episode_losses) if episode_losses else 0.0
                    
                    logging.info(f"Episode {episode}, Timestep {timestep}/{self.total_timesteps}")
                    logging.info(f"Avg Reward: {reward:.4f}")
                    logging.info(f"Cooperation Rate: {coop_rate:.4f}")
                    logging.info(f"Avg Loss: {loss:.4f}")
                    logging.info(f"Temperature: {self.agents[0].temperature:.4f}")
                    
                    logging.info(f"Time elapsed: {elapsed_time:.2f}s")
                    logging.info("-" * 50)
            
            current_coop_rate = episode_metrics['episode_cooperation_rate']
            if current_coop_rate > best_cooperation_rate:
                best_cooperation_rate = current_coop_rate
                best_model_path = os.path.join(self.save_dir, 'best_q_network_model.pt')
                self.save_models(best_model_path)
                logging.info(f"New best cooperation rate: {best_cooperation_rate:.4f}")
            if episode % 100 == 0:
                save_path = os.path.join(self.save_dir, f'q_network_model_episode_{episode}.pt')
                self.save_models(save_path)
                logging.info(f"Models saved at episode {episode}")
        final_save_path = os.path.join(self.save_dir, 'q_network_model_final.pt')
        self.save_models(final_save_path)
        
        total_time = time.time() - start_time
        logging.info(f"Training completed in {total_time:.2f} seconds")
        logging.info(f"Best cooperation rate achieved: {best_cooperation_rate:.4f}")
        self.save_training_metrics()
        
        return {
            'episode_rewards': self.training_metrics.get('episode_reward', []),
            'episode_cooperation_rates': self.training_metrics.get('episode_cooperation_rate', []),
            'final_cooperation_rate': self.training_metrics.get('episode_cooperation_rate', [0.0])[-1] if self.training_metrics.get('episode_cooperation_rate') else 0.0,
            'final_avg_reward': self.training_metrics.get('episode_reward', [0.0])[-1] if self.training_metrics.get('episode_reward') else 0.0
        }
    
    def evaluate(self, num_episodes = 100):
        for agent in self.agents:
            agent.set_eval_mode()
        
        eval_rewards = []
        eval_cooperation_rates = []
        eval_mutual_cooperation_rates = []
        move_history = []
        
        for episode in range(num_episodes):
            episode_rewards = np.zeros(self.num_players)
            episode_actions = np.zeros((self.episode_length, self.num_players), dtype=np.int64)
            episode_cooperations = 0
            episode_mutual_cooperations = 0
            
            hidden_states = [agent.get_initial_hidden_states() for agent in self.agents]
            
            for step in range(self.episode_length):
                actions = np.zeros(self.num_players, dtype=np.int64)

                for agent_id in range(min(self.num_q_agents, self.num_players)):
                    obs = create_standard_observation(agent_id, step, episode_actions, self.network, self.num_players)
                    action, _, new_hidden = self.agents[agent_id].get_action(obs, deterministic=True, hidden_state=hidden_states[agent_id])
                    hidden_states[agent_id] = new_hidden
                    actions[agent_id] = action
                
                episode_actions[step] = actions

                cooperations = np.sum(actions == 0)
                episode_cooperations += cooperations

                if cooperations == self.num_q_agents:
                    episode_mutual_cooperations += 1

                rewards = calculate_individual_rewards(actions, self.network, self.reward_matrix, average_neighbor_rewards=False)
                episode_rewards += rewards

            episode_reward = np.mean(episode_rewards)
            episode_coop_rate = episode_cooperations / (self.episode_length * self.num_q_agents)
            episode_mutual_coop_rate = episode_mutual_cooperations / self.episode_length
            
            eval_rewards.append(episode_reward)
            eval_cooperation_rates.append(episode_coop_rate)
            eval_mutual_cooperation_rates.append(episode_mutual_coop_rate)
            move_history.append(episode_actions.copy())

        for agent in self.agents:
            agent.q_network.train()
        
        return {
            'eval_reward_mean': np.mean(eval_rewards),
            'eval_reward_std': np.std(eval_rewards),
            'eval_cooperation_rate': np.mean(eval_cooperation_rates),
            'eval_mutual_cooperation_rate': np.mean(eval_mutual_cooperation_rates),
            'move_history': move_history
        }
    
    def save_models(self, directory: str):
        if not os.path.exists(directory):
            os.makedirs(directory, exist_ok=True)
        
        for i, agent in enumerate(self.agents):
            agent_path = os.path.join(directory, f'q_network_agent_{i}.pt')
            agent.save(agent_path)
        
        logging.info(f"Q-Network agents saved to {directory}")
    
    def load_models(self, directory: str):
        if not os.path.exists(directory):
            logging.warning(f"Directory {directory} does not exist")
            return
        
        for i, agent in enumerate(self.agents):
            agent_path = os.path.join(directory, f'q_network_agent_{i}_final.pt')
            if os.path.exists(agent_path):
                agent.load(agent_path)
                logging.info(f"Loaded Q-Network agent {i} from {agent_path}")
            else:
                logging.warning(f"Final model file not found for agent {i} in {directory}")
    
    def save_training_metrics(self):
        metrics_path = os.path.join(self.save_dir, 'q_network_training_metrics.npz')
        np.savez(metrics_path, **self.training_metrics)
        logging.info(f"Training metrics saved to {metrics_path}")
        
        detailed_metrics_path = os.path.join(self.save_dir, 'q_network_detailed_metrics.npz')
        np.savez(detailed_metrics_path, **self.detailed_metrics)
        logging.info(f"Detailed training metrics saved to {detailed_metrics_path}")
        
        import json
        json_metrics = {}
        for key, value in self.detailed_metrics.items():
            if isinstance(value, list) and len(value) > 0:
                if isinstance(value[0], (int, float)):
                    json_metrics[key] = value
                else:
                    json_metrics[key] = [str(v) for v in value]
            else:
                json_metrics[key] = value
        
        json_path = os.path.join(self.save_dir, 'q_network_detailed_metrics.json')
        with open(json_path, 'w') as f:
            json.dump(json_metrics, f, indent=2)
        logging.info(f"Detailed metrics JSON saved to {json_path}")
    
    def plot_training_curves(self, save_path = None):
        fig = plt.figure(figsize=(20, 10))
        
        ax1 = plt.subplot(2, 3, 1)
        ax1.plot(self.detailed_metrics['rewards'])
        ax1.set_title('Episode Rewards')
        ax1.set_xlabel('Training Episode')
        ax1.set_ylabel('Reward')
        ax1.grid(True, alpha=0.3)
        
        ax2 = plt.subplot(2, 3, 2)
        ax2.plot(self.detailed_metrics['cooperation_rates'])
        ax2.set_title('Cooperation Rates')
        ax2.set_xlabel('Training Episode')
        ax2.set_ylabel('Cooperation Rate')
        ax2.set_ylim(0, 1)
        ax2.grid(True, alpha=0.3)
        
        ax3 = plt.subplot(2, 3, 3)

        first_agent_temperatures = [self.detailed_metrics['temperature_values'][i] 
                                   for i in range(0, len(self.detailed_metrics['temperature_values']), self.num_q_agents)]
        ax3.plot(first_agent_temperatures)
        ax3.set_title('Temperature Values (First Agent)')
        ax3.set_xlabel('Training Episode')
        ax3.set_ylabel('Temperature')
        ax3.grid(True, alpha=0.3)
        

        ax4 = plt.subplot(2, 3, 4)

        first_agent_lrs = [self.detailed_metrics['learning_rates'][i] 
                          for i in range(0, len(self.detailed_metrics['learning_rates']), self.num_q_agents)]
        ax4.plot(first_agent_lrs)
        ax4.set_title('Learning Rates (First Agent)')
        ax4.set_xlabel('Training Episode')
        ax4.set_ylabel('Learning Rate')
        ax4.grid(True, alpha=0.3)

        ax5 = plt.subplot(2, 3, 5)
        ax5.hist(self.detailed_metrics['cooperation_rates'], bins=20, alpha=0.7)
        ax5.set_title('Cooperation Rate Distribution')
        ax5.set_xlabel('Cooperation Rate')
        ax5.set_ylabel('Frequency')
        ax5.grid(True, alpha=0.3)

        ax6 = plt.subplot(2, 3, 6)
        ax6.hist(self.detailed_metrics['rewards'], bins=20, alpha=0.7)
        ax6.set_title('Reward Distribution')
        ax6.set_xlabel('Reward')
        ax6.set_ylabel('Frequency')
        ax6.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logging.info(f"Training curves saved to {save_path}")
        else:
            plot_path = os.path.join(self.save_dir, 'q_network_training_curves.png')
            plt.savefig(plot_path, dpi=300, bbox_inches='tight')
            logging.info(f"Training curves saved to {plot_path}")
        
        plt.close()


if __name__ == "__main__":

    np.random.seed(42)
    torch.manual_seed(42)
    

    config = {

        'num_players': 20,
        'num_q_agents': 20,
        'env_type': 'smallworld',
        'k_neighbours': 4,
        'rewire_prob': 0.1,
        'reward_matrix': [
            [3.0, 0.0],
            [5.0, 1.0]
        ],

        'total_timesteps': 10000,
        'episode_length': 250,
        'update_frequency': 4,
        'target_update_frequency': 5,
        'lr_decay_rate': 0.99,
        'lr': 3e-3,
        'gamma': 0.999,
        
        'temperature_start': 2.0,
        'temperature_end': 0.1,
        'temperature_decay': 0.995,
        
        'save_dir': os.path.join(os.path.dirname(os.path.abspath(__file__)), 'q_network_models')
    }

    trainer = QNetworkTrainer(config)
    trainer.train()
 
    plot_path = os.path.join(config['save_dir'], 'q_network_training_curves.png')
    trainer.plot_training_curves(save_path=plot_path)
    
    logging.info("Q-Network training completed successfully!")
