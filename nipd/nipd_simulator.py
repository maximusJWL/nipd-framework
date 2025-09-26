"""
Flexible Agent Simulator for NIPD Framework

This script allows you to simulate different combinations of agents:
- Configure agent types and quantities
- Select network topology
- Run simulations and analyse results
- Visualise move patterns and scores

All configuration is hardcoded in the script because I dont like using CLI commands.
"""

import os
import logging
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch
from datetime import datetime
import random

from nipd.observation_utils import create_standard_observation, calculate_individual_rewards, calculate_system_shared_rewards
from nipd.models.decentralised_ppo.decentralised_ppo_agent import DecentralisedPPOAgent
from nipd.models.standard_mappo.standard_mappo_agent import StandardMAPPOAgent
from nipd.models.lola.lola_agent_v2 import LOLAAgentV2
from nipd.models.simple_q_learning.simple_q_agent import SimpleQLearningAgent
from nipd.models.q_network.q_network_agent import QNetworkAgent

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


# =============================================================================
# SIMULATION CONFIGURATION - MODIFY THESE SETTINGS AS NEEDED
# =============================================================================

# Agent Configuration - specify how many of each type you want
AGENT_CONFIG = {
    'decentralised_ppo': 2,
    'standard_mappo': 2,
    'cooperative_mappo': 2,
    'lola': 2,
    'q_learner': 2,
    'q_network': 2,
    # Online learning agents (initialised from pretrained models)
    'online_simple_q': 2,
    'online_q_network': 2,
    'online_decentralised_ppo': 2, 
    'online_lola': 2,
    'online_mappo': 2,    
    
    'titfortat': 0,
    'cooperator': 0,
    'defector': 0,
}

# Network Configuration
NETWORK_CONFIG = {
    'type': 'full',        # Options: 'small_world', 'ring', 'full'
    'k_neighbors': 4,             # Number of neighbors per agent, must be < (num_agents - 1)
    'rewire_prob': 1              # Rewiring probability for small world
}

# Simulation Parameters
SIMULATION_CONFIG = {
    'episode_length': 250,        # Number of timesteps per episode
    'num_episodes': 1,           # Number of episodes to run, allows for agents to adapt more to the given environment - last 250 episodes are used for eval
    'reward_matrix': [            # Prisoner's Dilemma reward matrix
        [3.0, 0.0],              # Cooperate vs [Cooperate, Defect]
        [5.0, 1.0]               # Defect vs [Cooperate, Defect]
    ],
    'use_system_rewards': False,      # True: use rewards pooled between neighbours, False: use private rewards
    'noise': {
        'enabled': True,              # Enable action noise in simulation
        'probability': 0.05,          # Probability of action flip per agent per timestep (0.0-1.0)
        'description': 'Random chance for agents to execute opposite action than intended'
    }
}

# =============================================================================
# END CONFIGURATION - DO NOT MODIFY BELOW THIS LINE
# =============================================================================

class AgentSimulator:
    """Main simulator class for running agent competitions"""
    def __init__(self, agent_config, network_config, sim_config):
        seed = 42
        random.seed(seed)
        torch.manual_seed(seed)
        np.random.seed(seed)

        self.agent_config = agent_config
        self.network_config = network_config
        self.sim_config = sim_config
        
        self.total_agents = sum(agent_config.values())
        self.agent_ids = self._assign_agent_ids()
        self.agent_type_lookup = self._create_agent_type_lookup()
        
        self.network = self._create_network()
        
        self.agents = self._initialise_agents()
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.results_dir = f"zz_simulation_results_{timestamp}"
        os.makedirs(self.results_dir, exist_ok=True)
        logger.info(f"Results will be saved to: {self.results_dir}")
        
        self.simulation_results = {
            'episode_scores': [],
            'episode_moves': [],
            'final_scores': {},
            'cooperation_rates': {},
            'move_history': [],
            'leaderboard': [] ,       # Store final rankings of agents
            'intended_moves': []    
        }
        
        logger.info(f"Simulator initialised with {self.total_agents} agents")
        logger.info(f"Network: {network_config['type']} with {network_config['k_neighbors']} neighbors")
    
    def _assign_agent_ids(self):
        agent_ids = {}
        current_id = 0
        
        for agent_type, count in self.agent_config.items():
            agent_ids[agent_type] = list(range(current_id, current_id + count))
            current_id += count
        
        return agent_ids
    
    def _create_agent_type_lookup(self):
        lookup = {}
        for agent_type, agent_ids in self.agent_ids.items():
            for agent_id in agent_ids:
                lookup[agent_id] = agent_type
        return lookup
    
    def _create_network(self) -> np.ndarray:
        try:
            from .network_tops import make_sw_net, make_ring_net, make_fc_net
        except ImportError:
            from network_tops import make_sw_net, make_ring_net, make_fc_net
        
        if self.network_config['type'] == 'small_world':
            network = make_sw_net(
                self.total_agents, 
                self.network_config['k_neighbors'], 
                self.network_config['rewire_prob']
            )
        elif self.network_config['type'] == 'ring':
            network = make_ring_net(self.total_agents, self.network_config['k_neighbors'])
        elif self.network_config['type'] == 'full':
            network = make_fc_net(self.total_agents)
        else:
            raise ValueError(f"Unknown network type: {self.network_config['type']}")
        
        actual_neighbors = [np.sum(network[i]) for i in range(self.total_agents)]
        logger.info(f"Main network: {self.network_config['type']} topology with {self.network_config['k_neighbors']} target neighbors")
        logger.info(f"Actual network: {np.mean(actual_neighbors):.1f} avg neighbors (range: {np.min(actual_neighbors)}-{np.max(actual_neighbors)})")
        
        return network
    
    def _initialise_agents(self):
        agents = {}
        
        for agent_type in ['decentralised_ppo', 'standard_mappo', 'cooperative_mappo', 'lola', 'q_learner', 'q_network']:
            if agent_type in self.agent_config and self.agent_config[agent_type] > 0:
                agents.update(self._load_trained_agents(agent_type))
        
        for agent_type in ['online_simple_q', 'online_q_network', 'online_decentralised_ppo', 'online_lola', 'online_mappo']:
            if agent_type in self.agent_config and self.agent_config[agent_type] > 0:
                agents.update(self._load_online_agents(agent_type))
        
        for agent_type in ['titfortat', 'cooperator', 'defector']:
            if agent_type in self.agent_config and self.agent_config[agent_type] > 0:
                agents.update(self._create_simple_agents(agent_type))
        
        return agents
    
    def _load_trained_agents(self, agent_type):
        agents = {}
        
        try:
            if agent_type == 'decentralised_ppo':
                models_dir = "nipd/models/decentralised_ppo/decentralised_ppo_models"
                available_models = [f for f in os.listdir(models_dir) if f.endswith('_final.pt')]
                
                for i, agent_id in enumerate(self.agent_ids[agent_type]):
                    model_path = os.path.join(models_dir, available_models[i % len(available_models)])
                    agent = DecentralisedPPOAgent(agent_id=i, obs_dim=4)
                    agent.load(model_path)
                    agents[agent_id] = agent
            
            elif agent_type == 'standard_mappo':
                model_path = "nipd/models/standard_mappo/mappo_models_value_norm/value_norm_mappo_model_final.pt"
                ckpt = torch.load(model_path, map_location='cpu', weights_only=False)
                global_state_dim = ckpt['critic_state_dict']['feature_net.0.weight'].shape[1]
                shared_agent = StandardMAPPOAgent(num_agents=self.total_agents, local_obs_dim=4, global_state_dim=global_state_dim)
                shared_agent.load(model_path)
                
                for agent_id in self.agent_ids[agent_type]:
                    agents[agent_id] = shared_agent
            
            elif agent_type == 'cooperative_mappo':
                model_path = "nipd/models/standard_mappo/cooperative_mappo_models/cooperative_mappo_model_final.pt"
                ckpt = torch.load(model_path, map_location='cpu', weights_only=False)
                global_state_dim = ckpt['critic_state_dict']['feature_net.0.weight'].shape[1]
                shared_agent = StandardMAPPOAgent(num_agents=self.total_agents, local_obs_dim=4, global_state_dim=global_state_dim)
                shared_agent.load(model_path)
                
                for agent_id in self.agent_ids[agent_type]:
                    agents[agent_id] = shared_agent
            
            elif agent_type == 'lola':

                models_dir = "nipd/models/lola/lola_v2_models"
                available_models_v2 = [f for f in os.listdir(models_dir) if f.endswith('_final.pt')]

                for idx, agent_id in enumerate(self.agent_ids[agent_type]):
                    agent = LOLAAgentV2(agent_id=agent_id, obs_dim=4, hidden_dim=64, lr_policy=0.00, lr_opponent=0.00, learning_mode='static')
                    model_path = os.path.join(models_dir, available_models_v2[idx % len(available_models_v2)])
                    agent.load(model_path)
                    agents[agent_id] = agent

            
            elif agent_type == 'q_learner':
                models_dir = "nipd/models/simple_q_learning/simple_q_models"
                available_models = [f for f in os.listdir(models_dir) if f.endswith('_final.json')]
                
                for i, agent_id in enumerate(self.agent_ids[agent_type]):
                    model_path = os.path.join(models_dir, available_models[i % len(available_models)])
                    q_agent = SimpleQLearningAgent(agent_id=i, input_dim=4, epsilon=0.0)
                    q_agent.load(model_path)
                    q_agent.epsilon = 0.0
                    agents[agent_id] = q_agent
            
            elif agent_type == 'q_network':
                models_dir = "nipd/models/q_network/q_network_models"
                model_path = os.path.join(models_dir, 'q_network_model_final.pt')
                
                for i, agent_id in enumerate(self.agent_ids[agent_type]):
                    agent_model_path = os.path.join(model_path, f'q_network_agent_{i % 20}.pt')
                    q_agent = QNetworkAgent(agent_id=i, input_dim=4, temperature=0.1)
                    q_agent.load(agent_model_path)
                    q_agent.set_eval_mode()
                    agents[agent_id] = q_agent
            
            return agents
        
        except Exception as e:
            raise RuntimeError(f"Failed to load agents for type {agent_type}: {e}")
    
    def _load_online_agents(self, agent_type):
        agents = {}
        
        try:
            if agent_type == 'online_simple_q':
                models_dir = "nipd/models/simple_q_learning/simple_q_models"
                available_models = [f for f in os.listdir(models_dir) if f.endswith('_final.json')]
                
                for i, agent_id in enumerate(self.agent_ids[agent_type]):
                    model_path = os.path.join(models_dir, available_models[i % len(available_models)])
                    agent = SimpleQLearningAgent(agent_id=agent_id, input_dim=4, learning_mode='online', learning_rate=0.001, epsilon=0.01)
                    agent.load(model_path)
                    agents[agent_id] = agent
            
            elif agent_type == 'online_q_network':
                models_dir = "nipd/models/q_network/q_network_models"
                model_path = os.path.join(models_dir, 'q_network_model_final.pt')

                for i, agent_id in enumerate(self.agent_ids[agent_type]):
                    agent_model_path = os.path.join(model_path, f'q_network_agent_{i % 20}.pt')
                    agent = QNetworkAgent(agent_id=agent_id, learning_mode='online', lr=0.001, temperature=1.0, device='cpu')
                    agent.load(agent_model_path)
                    agents[agent_id] = agent
            
            elif agent_type == 'online_decentralised_ppo':
                models_dir = "nipd/models/decentralised_ppo/decentralised_ppo_models"
                available_models = [f for f in os.listdir(models_dir) if f.endswith('_final.pt')]

                for i, agent_id in enumerate(self.agent_ids[agent_type]):
                    model_path = os.path.join(models_dir, available_models[i % len(available_models)])
                    agent = DecentralisedPPOAgent(agent_id=agent_id, obs_dim=4, learning_mode='online', lr_actor=0.001, lr_critic=0.003, clip_epsilon=0.2, gamma=0.99, gae_lambda=0.95, device='cpu')
                    agent.load(model_path)
                    agents[agent_id] = agent
            
            elif agent_type == 'online_lola':
                models_dir = "nipd/models/lola/lola_v2_models"
                available_models_v2 = [f for f in os.listdir(models_dir) if f.endswith('_final.pt')]

                for idx, agent_id in enumerate(self.agent_ids[agent_type]):
                    agent = LOLAAgentV2(agent_id=agent_id, obs_dim=4, hidden_dim=64, lr_policy=0.01, lr_opponent=0.01, learning_mode='online')
                    model_path = os.path.join(models_dir, available_models_v2[idx % len(available_models_v2)])
                    agent.load(model_path)
                    agents[agent_id] = agent
            
            elif agent_type == 'online_mappo':
                model_path = "nipd/models/standard_mappo/cooperative_mappo_models/cooperative_mappo_model_final.pt"
                checkpoint = torch.load(model_path, map_location='cpu', weights_only=False)
                global_state_dim = checkpoint['critic_state_dict']['feature_net.0.weight'].shape[1]
                
                for i, agent_id in enumerate(self.agent_ids[agent_type]):
                    agent = StandardMAPPOAgent(num_agents=self.total_agents, local_obs_dim=4, global_state_dim=global_state_dim, learning_mode='online', lr_actor=0.001, lr_critic=0.003, gamma=0.99, clip_epsilon=0.2, device='cpu')
                    agent.actor.load_state_dict(checkpoint['actor_state_dict'], strict=False)
                    agent.critic.load_state_dict(checkpoint['critic_state_dict'])
                    agents[agent_id] = agent
            
            return agents
        
        except Exception as e:
            raise RuntimeError(f"Failed to load online agents for type {agent_type}: {e}")
    
    def _create_simple_agents(self, agent_type):
        agents = {}

        for agent_id in self.agent_ids[agent_type]:
            if agent_type == 'titfortat':
                agents[agent_id] = TitForTatAgent(agent_id)
            elif agent_type == 'cooperator':
                agents[agent_id] = CooperatorAgent(agent_id)
            elif agent_type == 'defector':
                agents[agent_id] = DefectorAgent(agent_id)
        
        return agents
    
    def run_simulation(self):
        logger.info("Starting simulation...")
        
        for episode in range(self.sim_config['num_episodes']):
            logger.info(f"Running episode {episode + 1}/{self.sim_config['num_episodes']}")
            
            episode_result = self._run_episode()
            self.simulation_results['episode_scores'].append(episode_result['scores'])
            self.simulation_results['episode_moves'].append(episode_result['moves'])
            self.simulation_results['move_history'].append(episode_result['moves'])
            self.simulation_results['intended_moves'].append(episode_result['intended_moves'])
        
        self._calculate_final_statistics()
        self._create_leaderboard()
        self._calculate_decision_matrices()
        self._export_results_to_csv()
        self.create_visualisations()
    
    def _run_episode(self):
        episode_moves = np.zeros((self.sim_config['episode_length'], self.total_agents), dtype=np.int64)
        episode_scores = np.zeros((self.sim_config['episode_length'], self.total_agents))
        episode_intended_moves = np.zeros((self.sim_config['episode_length'], self.total_agents), dtype=np.int64)
        
        for agent in self.agents.values():
            if hasattr(agent, 'reset'):
                agent.reset()
        
        
        for step in range(self.sim_config['episode_length']):
            actions = np.zeros(self.total_agents, dtype=np.int64)
            
            mappo_agents = {}
            mappo_observations = []
            mappo_indices = []
            
            for agent_id in range(self.total_agents):
                if agent_id in self.agents:
                    obs = create_standard_observation(agent_id, step, episode_moves, self.network, self.total_agents)

                    if hasattr(self.agents[agent_id], 'get_action') and hasattr(self.agents[agent_id], 'num_agents'):
                        mappo_agents[agent_id] = self.agents[agent_id]
                        mappo_observations.append(obs)
                        mappo_indices.append(agent_id)
                    else:

                        result = self.agents[agent_id].get_action(obs)
                        if isinstance(result, tuple):
                            action, _, _ = result
                        else:
                            action = result
                        actions[agent_id] = action
                else:
                    actions[agent_id] = 0  # Default to cooperate

            if mappo_observations:
                mappo_obs_array = np.array(mappo_observations)

                first_mappo_agent = list(mappo_agents.values())[0]
                mappo_actions, _, _ = first_mappo_agent.get_action(mappo_obs_array, deterministic=True)

                for i, agent_id in enumerate(mappo_indices):
                    actions[agent_id] = mappo_actions[i]
            
            episode_intended_moves[step] = actions.copy()
            
            noisy_actions = self._apply_action_noise(actions)
            episode_moves[step] = noisy_actions 

            rewards = self._calculate_rewards(noisy_actions)
            episode_scores[step] = rewards
            
            self._update_online_agents(step, episode_moves, rewards)
        
        return {
            'moves': episode_moves,
            'scores': episode_scores,
            'intended_moves': episode_intended_moves
        }
    
    
    def _calculate_rewards(self, actions):
        if self.sim_config['use_system_rewards']:
            return calculate_system_shared_rewards(actions, self.network, self.sim_config['reward_matrix'])
        else:
            return calculate_individual_rewards(actions, self.network, self.sim_config['reward_matrix'], average_neighbor_rewards=True)


    def _apply_action_noise(self, actions):
        noise_prob = self.sim_config.get('noise', {}).get('probability', 0.0)
        
        if not self.sim_config.get('noise', {}).get('enabled', False) or noise_prob <= 0.0:
            return actions
        
        noise_mask = np.random.random(len(actions)) < noise_prob
        noisy_actions = actions.copy()
        noisy_actions[noise_mask] = 1 - noisy_actions[noise_mask]
        
        return noisy_actions
    
    
    def _update_online_agents(self, step, episode_moves, rewards):
        for agent_id in range(self.total_agents):
            obs = create_standard_observation(agent_id, step, episode_moves, self.network, self.total_agents)
            next_obs = create_standard_observation(agent_id, step + 1, episode_moves, self.network, self.total_agents) if step + 1 < episode_moves.shape[0] else obs
            action = episode_moves[step, agent_id]
            reward = rewards[agent_id]
            done = (step == episode_moves.shape[0] - 1)
            
            if self.agents[agent_id].learning_mode == 'online':
                self.agents[agent_id].update(
                    obs=obs,
                    action=action, 
                    reward=reward,
                    next_obs=next_obs,
                    done=done,
                    step=step,
                    episode_moves=episode_moves,
                    network=self.network,
                    agent_id=agent_id
                )
    
    def _calculate_final_statistics(self):
        all_scores = np.array(self.simulation_results['episode_scores'])  # (episodes, steps, agents)
        avg_scores = np.mean(all_scores, axis=(0, 1))  # Average across episodes and steps
        all_moves = np.array(self.simulation_results['episode_moves'])  # (episodes, steps, agents)
        cooperation_rates = np.mean(all_moves == 0, axis=(0, 1))  # Average cooperation across episodes and steps
        
        for agent_type, agent_ids in self.agent_ids.items():

            if not agent_ids:
                continue

            type_scores = [avg_scores[agent_id] for agent_id in agent_ids]
            type_coop_rates = [cooperation_rates[agent_id] for agent_id in agent_ids]
            
            self.simulation_results['final_scores'][agent_type] = {
                'mean': np.mean(type_scores),
                'std': np.std(type_scores),
                'individual': type_scores
            }
            
            self.simulation_results['cooperation_rates'][agent_type] = {
                'mean': np.mean(type_coop_rates),
                'std': np.std(type_coop_rates),
                'individual': type_coop_rates
            }

    def _create_leaderboard(self):
        all_scores = np.array(self.simulation_results['episode_scores'])  # (episodes, steps, agents)
        total_scores = np.sum(all_scores, axis=(0, 1))
        
        leaderboard_entries = []
        for agent_id in range(self.total_agents):
            agent_type = self.agent_type_lookup.get(agent_id, "unknown")
            entry = {
                'rank': 0,  # Will be set after sorting
                'agent_id': agent_id,
                'agent_type': agent_type,
                'total_score': total_scores[agent_id],
                'avg_score_per_round': total_scores[agent_id] / (self.sim_config['num_episodes'] * self.sim_config['episode_length'])
            }
            leaderboard_entries.append(entry)
        
        leaderboard_entries.sort(key=lambda x: x['total_score'], reverse=True)
        
        for rank, entry in enumerate(leaderboard_entries, 1):
            entry['rank'] = rank
        
        self.simulation_results['leaderboard'] = leaderboard_entries
        
        logger.info("FINAL LEADERBOARD")
        logger.info("=" * 60)
        for entry in leaderboard_entries:
            logger.info(f"#{entry['rank']:2d} | Agent {entry['agent_id']:2d} ({entry['agent_type']:15s}) | "
                       f"Total: {entry['total_score']:8.2f} | Avg/Round: {entry['avg_score_per_round']:6.3f}")
        logger.info("=" * 60)
    
    def create_visualisations(self):
        logger.info("Creating visualisations...")
        
        self._create_move_history_visualisation()

        self._create_agent_comparison_plot()

        self._create_score_per_round_visualisation()

        self._create_decision_matrix_visualisations()

        self._create_network_visualisation()
        
    
    def _create_move_history_visualisation(self):
        intended_moves = self.simulation_results['intended_moves'][0]
        episode_moves = self.simulation_results['episode_moves'][0]
        
        fig, ax = plt.subplots(1, 1, figsize=(16, 8))
        grid = intended_moves.T
        num_agents, num_timesteps = grid.shape
        
        rgba_grid = np.zeros((num_agents, num_timesteps, 4))
        
        for agent_id in range(num_agents):
            for timestep in range(num_timesteps):
                intended_action = intended_moves[timestep, agent_id]
                actual_action = episode_moves[timestep, agent_id]
                
                # If actions differ, noise occurred
                if intended_action != actual_action:
                    # Noisy action: green for cooperation, red for defection
                    rgba_grid[agent_id, timestep] = [0.0, 0.8, 0.0, 1.0] if actual_action == 0 else [0.8, 0.0, 0.0, 1.0]
                else:
                    # Normal action: white for cooperation, black for defection
                    rgba_grid[agent_id, timestep] = [1.0, 1.0, 1.0, 1.0] if intended_action == 0 else [0.0, 0.0, 0.0, 1.0]
        
        ax.imshow(rgba_grid, aspect='auto', interpolation='nearest')
        
        ax.set_xlabel('Timestep')
        ax.set_ylabel('Agent ID')
        
        ax.set_xticks(range(0, num_timesteps, max(1, num_timesteps // 10)))
        ax.set_xticklabels(range(0, num_timesteps, max(1, num_timesteps // 10)))
        
        ax.set_yticks(range(num_agents))
        
        agent_labels = []
        for agent_id in range(num_agents):
            agent_type = self.agent_type_lookup.get(agent_id, "unknown")
            agent_labels.append(f"{agent_type}_{agent_id}")
        
        ax.set_yticklabels(agent_labels)
        
        from matplotlib.patches import Patch
        legend_elements = [
            Patch(facecolor='white', edgecolor='black', label='Intended Cooperation (executed)'),
            Patch(facecolor='black', edgecolor='black', label='Intended Defection (executed)'),
            Patch(facecolor='green', edgecolor='black', label='Actual Cooperation (noise flipped intended defection)'),
            Patch(facecolor='red', edgecolor='black', label='Actual Defection (noise flipped intended cooperation)')
        ]
        ax.legend(handles=legend_elements, loc='upper right', bbox_to_anchor=(1.0, 1.0))
        
        ax.grid(True, which='major', color='gray', linewidth=0.5, alpha=0.3)
        ax.set_axisbelow(True)
        
        cooperation_rate = np.mean(grid == 0)

        total_noise_events = np.sum(intended_moves != episode_moves)
        total_actions = num_agents * num_timesteps
        noise_rate = total_noise_events / total_actions if total_actions > 0 else 0.0
        
        title = f'Move History (Intended vs Actual): {self.network_config["type"]} Network, {self.total_agents} Agents'
        ax.set_title(title)
        
        stats_text = f'Cooperation Rate: {cooperation_rate:.3f}\nNoise Rate: {noise_rate:.3f}'
        ax.text(0.02, 0.98, stats_text, 
               transform=ax.transAxes, fontsize=12, 
               verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.results_dir, 'simulation_move_history.png'), dpi=300, bbox_inches='tight')
        plt.close()
    
    def _create_agent_comparison_plot(self):
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(20, 12))
        
        agent_types = list(self.simulation_results['final_scores'].keys())
        mean_scores = [self.simulation_results['final_scores'][t]['mean'] for t in agent_types]
        std_scores = [self.simulation_results['final_scores'][t]['std'] for t in agent_types]
        mean_coop_rates = [self.simulation_results['cooperation_rates'][t]['mean'] for t in agent_types]
        std_coop_rates = [self.simulation_results['cooperation_rates'][t]['std'] for t in agent_types]
        
        x = np.arange(len(agent_types))
        bars1 = ax1.bar(x, mean_scores, yerr=std_scores, capsize=5, alpha=0.7, color='skyblue')
        ax1.set_xlabel('Agent Type')
        ax1.set_ylabel('Average Score')
        ax1.set_title('Average Scores by Agent Type')
        ax1.set_xticks(x)
        ax1.set_xticklabels(agent_types, rotation=45)
        ax1.grid(True, alpha=0.3)
        
        for bar, score in zip(bars1, mean_scores):
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height + 0.1,
                    f'{score:.2f}', ha='center', va='bottom')
        
        bars2 = ax2.bar(x, mean_coop_rates, yerr=std_coop_rates, capsize=5, alpha=0.7, color='lightcoral')
        ax2.set_xlabel('Agent Type')
        ax2.set_ylabel('Cooperation Rate')
        ax2.set_title('Cooperation Rates by Agent Type')
        ax2.set_xticks(x)
        ax2.set_xticklabels(agent_types, rotation=45)
        ax2.grid(True, alpha=0.3)
        
        for bar, rate in zip(bars2, mean_coop_rates):
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                    f'{rate:.3f}', ha='center', va='bottom')
        
        ax3.boxplot([self.simulation_results['final_scores'][t]['individual'] for t in agent_types], 
                   tick_labels=agent_types)
        ax3.set_xlabel('Agent Type')
        ax3.set_ylabel('Individual Scores')
        ax3.set_title('Score Distribution by Agent Type')
        ax3.tick_params(axis='x', rotation=45)
        ax3.grid(True, alpha=0.3)
        
        cooperation_data = [self.simulation_results['cooperation_rates'][t]['individual'] for t in agent_types]
        ax4.boxplot(cooperation_data, tick_labels=agent_types)
        ax4.set_xlabel('Agent Type')
        ax4.set_ylabel('Individual Cooperation Rates')
        ax4.set_title('Cooperation Rate Distribution by Agent Type')
        ax4.tick_params(axis='x', rotation=45)
        ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.results_dir, 'simulation_agent_comparison.png'), dpi=300, bbox_inches='tight')
        plt.close()

    def _create_score_per_round_visualisation(self):
        if not self.simulation_results['episode_scores']:
            logger.warning("No episode score data available for visualisation")
            return

        episode_scores = self.simulation_results['episode_scores'][0]  # Shape: (episode_length, num_agents)

        agent_type_colors = {
            'online_simple_q': '#1f77b4',      # Blue
            'online_q_network': '#ff7f0e',     # Orange
            'online_decentralised_ppo': '#2ca02c',  # Green
            'online_lola': '#d62728',         # Red
            'online_mappo': '#9467bd',        # Purple
            'decentralised_ppo': '#8c564b',   # Brown
            'standard_mappo': '#e377c2',      # Pink
            'cooperative_mappo': '#7f7f7f',   # Gray
            'lola': '#bcbd22',                # Olive
            'q_learner': '#17becf',           # Cyan
            'q_network': '#9467bd',           # Purple
            'titfortat': '#ff9896',           # Light red
            'cooperator': '#98df8a',          # Light green
            'defector': '#f7b6d2'             # Light pink
        }

        fig, axes = plt.subplots(2, 2, figsize=(20, 12))
        axes = axes.flatten()

        episode_length = episode_scores.shape[0]
        rounds = np.arange(episode_length)

        ax = axes[0]
        for agent_id in range(self.total_agents):
            agent_type = self.agent_type_lookup.get(agent_id, "unknown")
            color = agent_type_colors.get(agent_type, '#000000')
            scores = episode_scores[:, agent_id]
            ax.plot(rounds, scores, label=f'Agent {agent_id} ({agent_type})',
                   color=color, alpha=0.8, linewidth=1.5)

        ax.set_xlabel('Round')
        ax.set_ylabel('Score')
        ax.set_title('All Agents - Score per Round')
        ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        ax.grid(True, alpha=0.3)

        ax = axes[1]
        online_agents = []
        for agent_id in range(self.total_agents):
            agent_type = self.agent_type_lookup.get(agent_id, "unknown")
            if agent_type.startswith('online_'):
                online_agents.append(agent_id)

        if online_agents:
            for agent_id in online_agents:
                agent_type = self.agent_type_lookup.get(agent_id, "unknown")
                color = agent_type_colors.get(agent_type, '#000000')
                scores = episode_scores[:, agent_id]
                ax.plot(rounds, scores, label=f'Agent {agent_id} ({agent_type})',
                       color=color, alpha=0.8, linewidth=2)

            ax.set_xlabel('Round')
            ax.set_ylabel('Score')
            ax.set_title('Online Agents - Score per Round')
            ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
            ax.grid(True, alpha=0.3)

        ax = axes[2]
        traditional_agents = []
        for agent_id in range(self.total_agents):
            agent_type = self.agent_type_lookup.get(agent_id, "unknown")
            if not agent_type.startswith('online_'):
                traditional_agents.append(agent_id)

        if traditional_agents:
            for agent_id in traditional_agents:
                agent_type = self.agent_type_lookup.get(agent_id, "unknown")
                color = agent_type_colors.get(agent_type, '#000000')
                scores = episode_scores[:, agent_id]
                ax.plot(rounds, scores, label=f'Agent {agent_id} ({agent_type})',
                       color=color, alpha=0.8, linewidth=2)

            ax.set_xlabel('Round')
            ax.set_ylabel('Score')
            ax.set_title('Traditional Agents - Score per Round')
            ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
            ax.grid(True, alpha=0.3)

        ax = axes[3]
        agent_type_scores = {}

        for agent_id in range(self.total_agents):
            agent_type = self.agent_type_lookup.get(agent_id, "unknown")
            if agent_type not in agent_type_scores:
                agent_type_scores[agent_type] = []
            scores = episode_scores[:, agent_id]
            agent_type_scores[agent_type].append(scores)

        for agent_type, scores_list in agent_type_scores.items():
            if scores_list:
                avg_scores = np.mean(scores_list, axis=0)
                color = agent_type_colors.get(agent_type, '#000000')
                ax.plot(rounds, avg_scores, label=f'{agent_type} (avg)',
                       color=color, linewidth=2.5, alpha=0.9)

        ax.set_xlabel('Round')
        ax.set_ylabel('Average Score')
        ax.set_title('Average Score by Agent Type')
        ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        ax.grid(True, alpha=0.3)

        plt.suptitle('Agent Score Progression Per Round', fontsize=16, y=0.95)
        plt.tight_layout()
        plt.savefig(os.path.join(self.results_dir, 'score_per_round_detailed.png'), dpi=300, bbox_inches='tight')
        plt.close()


    def _create_decision_matrix_visualisations(self):
        self._create_individual_decision_matrices_plot()
        self._create_summary_decision_matrix_plot()
        self._save_decision_matrices_json()
        #analyse_and_plot_determinants(self) #uncomment to run plot of determinants vs score but is VERY SLOW - uses long simulation to extract actual conditional probabilities
    
    def plot_score_vs_determinant(self):

        import matplotlib.pyplot as plt
        import numpy as np

        agent_scores = []
        agent_determinants = []
        agent_types = []
        
        for agent_id in range(self.total_agents):
            total_score = sum(self.simulation_results['episode_rewards'][agent_id])
            agent_scores.append(total_score)

            det_value = self._calculate_agent_determinant(agent_id)
            agent_determinants.append(det_value)
            
            agent_type = self.agent_type_lookup.get(agent_id, "unknown")
            agent_types.append(agent_type)
        
        fig, ax = plt.subplots(figsize=(10, 6))
        
        unique_types = list(set(agent_types))
        colors = plt.cm.Set1(np.linspace(0, 1, len(unique_types)))
        
        for i, agent_type in enumerate(unique_types):
            type_indices = [j for j, t in enumerate(agent_types) if t == agent_type]
            type_scores = [agent_scores[j] for j in type_indices]
            type_determinants = [agent_determinants[j] for j in type_indices]
            
            ax.scatter(type_determinants, type_scores, 
                      c=[colors[i]], label=agent_type, alpha=0.7, s=50)
        
        ax.set_xlabel('Decision Matrix Determinant')
        ax.set_ylabel('Total Score')
        ax.set_title('Agent Performance vs Decision Matrix Determinant')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Save the plot
        plot_path = os.path.join(self.results_dir, 'score_vs_determinant.png')
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        logger.info(f"Score vs determinant plot saved to: {plot_path}")
    
    def _calculate_agent_determinant(self, agent_id):
        import numpy as np
        
        agent_entries = [entry for entry in self.decision_matrices if entry['agent_id'] == agent_id]
        
        if not agent_entries:
            return 0.0

        coop_prob_map = {}
        for entry in agent_entries:
            situation = (entry['agent_previous_move'], entry['neighbors_previous_move'])
            coop_prob_map[situation] = entry['cooperation_rate']
        
        p_CC = coop_prob_map.get(('cooperate', 'cooperate'), 0.0)
        p_CD = coop_prob_map.get(('cooperate', 'defect'), 0.0)
        p_DC = coop_prob_map.get(('defect', 'cooperate'), 0.0)
        p_DD = coop_prob_map.get(('defect', 'defect'), 0.0)
        
        R, S, T, P = 3.0, 0.0, 5.0, 1.0
        matrix = np.array([
            [p_CC - 1,    p_CD - 1,    R - P],
            [p_DC - p_DD, p_CC - p_CD, T - S],
            [p_CD - p_DD, p_CC - p_DC, R - P]
        ])
        determinant = np.linalg.det(matrix)
        
        return determinant
    
    def _plot_cooperation_heatmap(self, ax, matrix, title, fontsize=12):
        import seaborn as sns
        sns.heatmap(
            matrix,
            annot=True,
            fmt='.3f',
            cmap='RdYlBu_r',
            vmin=0,
            vmax=1,
            cbar=True,
            ax=ax,
            square=True,
            xticklabels=['C', 'D'],
            yticklabels=['C', 'D'],
            annot_kws={'size': 12, 'weight': 'bold'}
        )
        ax.set_title(f'{title}\nCooperation Probability', fontsize=fontsize, fontweight='bold')
        ax.set_xlabel('Neighbor\'s Previous Action (C=Cooperate, D=Defect)', fontsize=fontsize-2)
        ax.set_ylabel('My Previous Action (C=Cooperate, D=Defect)', fontsize=fontsize-2)
        ax.tick_params(axis='both', which='major', labelsize=fontsize-3)
    
    
    def _create_individual_decision_matrices_plot(self):
        import pandas as pd
        
        df = pd.DataFrame(self.decision_matrices)
        agent_ids = df['agent_id'].unique()
        n_agents = len(agent_ids)
        
        cols = min(4, n_agents)
        rows = int(np.ceil(n_agents / cols))
        
        fig, axes = plt.subplots(rows, cols, figsize=(6 * cols, 4 * rows))
        
        axes_flat = axes.flatten() if hasattr(axes, 'flatten') else [axes]
        
        for idx, agent_id in enumerate(agent_ids):
            agent_data = df[df['agent_id'] == agent_id]
            agent_type = agent_data['agent_type'].iloc[0]

            matrix_2x2 = np.zeros((2, 2))
            for _, row in agent_data.iterrows():
                own_prev = 0 if row['agent_previous_move'] == 'cooperate' else 1
                neigh_prev = 0 if row['neighbors_previous_move'] == 'cooperate' else 1
                matrix_2x2[own_prev, neigh_prev] = row['cooperation_rate']
            
            ax = axes_flat[idx] if n_agents > 1 else axes_flat[0]
            self._plot_cooperation_heatmap(ax, matrix_2x2, f'Agent {agent_id} ({agent_type.replace("_", " ").title()})')
        
        for idx in range(n_agents, len(axes_flat)):
            axes_flat[idx].set_visible(False)
        
        plt.suptitle('Individual Agent Decision Matrices (2x2 Strategy Matrices)', fontsize=16)
        plt.tight_layout()
        plt.savefig(os.path.join(self.results_dir, 'individual_agent_decision_matrices.png'), dpi=300, bbox_inches='tight')
        plt.close()
    
    def _create_summary_decision_matrix_plot(self):
        import seaborn as sns
        
        cooperation_matrix = np.zeros((2, 2))
        cases_matrix = np.zeros((2, 2))
        
        for row in self.summary_decision_matrix:
            own_prev = 0 if row['agent_previous_move'] == 'cooperate' else 1
            neigh_prev = 0 if row['neighbors_previous_move'] == 'cooperate' else 1
            cooperation_matrix[own_prev, neigh_prev] = row['cooperation_rate']
            cases_matrix[own_prev, neigh_prev] = row['total_cases']
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 8))
        
        self._plot_cooperation_heatmap(ax1, cooperation_matrix, 'Population Decision Matrix', fontsize=16)
        
        sns.heatmap(
            cases_matrix.astype(int),
            annot=True,
            fmt='d',
            cmap='viridis',
            cbar=True,
            ax=ax2,
            square=True,
            xticklabels=['C', 'D'],
            yticklabels=['C', 'D'],
            annot_kws={'size': 16, 'weight': 'bold'}
        )
        ax2.set_title('Population Decision Matrix\n(Total Cases)', fontsize=16, fontweight='bold')
        ax2.set_xlabel('Neighbors\' Previous Action (C=Cooperate, D=Defect)', fontsize=14)
        ax2.set_ylabel('My Previous Action (C=Cooperate, D=Defect)', fontsize=14)
        ax2.tick_params(axis='both', which='major', labelsize=12)
        
        det_value = self.decision_matrix_summary['value']
        fig.suptitle(f'Population Strategy Analysis\nDeterminant: {det_value:.4f}', fontsize=18, fontweight='bold')
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.results_dir, 'summary_decision_matrix.png'), dpi=300, bbox_inches='tight')
        plt.close()
    
    def _create_network_visualisation(self):
        import networkx as nx
            
        G = nx.from_numpy_array(self.network)
            
        plt.figure(figsize=(12, 10))
            
        pos = nx.spring_layout(G, k=1, iterations=50, seed=42)
            
        nx.draw_networkx_nodes(G, pos, 
                              node_color='lightblue', 
                              node_size=500, 
                              alpha=0.8)
            
        nx.draw_networkx_edges(G, pos, 
                              edge_color='gray', 
                              width=1.5, 
                              alpha=0.6)
            
        node_labels = {}
        for i in range(self.total_agents):
            agent_type = self.agent_type_lookup.get(i, "unknown")
            node_labels[i] = f"{agent_type}_{i}"
            
        nx.draw_networkx_labels(G, pos, node_labels, font_size=8, font_weight='bold')
            
        plt.title(f'Network Structure: {self.network_config["type"].title()} Network\n'
                     f'{self.total_agents} Agents, {G.number_of_edges()} Connections', 
                     fontsize=14, fontweight='bold')
            
        plt.axis('off')
        plt.tight_layout()
            
        plt.savefig(os.path.join(self.results_dir, 'network_structure.png'), dpi=300, bbox_inches='tight')
        plt.close()

    
    def _export_results_to_csv(self):
        import pandas as pd
        
        episode_data = []
        for episode_idx, episode_scores in enumerate(self.simulation_results['episode_scores']):
            intended_moves = self.simulation_results['intended_moves'][episode_idx]
            actual_moves = self.simulation_results['episode_moves'][episode_idx]
            
            for step_idx, step_scores in enumerate(episode_scores):
                for agent_idx, score in enumerate(step_scores):
                    intended_move = intended_moves[step_idx][agent_idx]
                    actual_move = actual_moves[step_idx][agent_idx]
                    is_noisy = intended_move != actual_move
                    
                    episode_data.append({
                        'episode': episode_idx,
                        'step': step_idx,
                        'agent_id': agent_idx,
                        'agent_type': self.agent_type_lookup.get(agent_idx, "unknown"),
                        'score': score,
                        'intended_move': intended_move,
                        'intended_action': 'cooperate' if intended_move == 0 else 'defect',
                        'actual_move': actual_move,
                        'actual_action': 'cooperate' if actual_move == 0 else 'defect',
                        'is_noisy': is_noisy
                    })
        
        episode_df = pd.DataFrame(episode_data)
        episode_df.to_csv(os.path.join(self.results_dir, 'episode_data.csv'), index=False)
        logger.info(f"Episode data exported to '{self.results_dir}/episode_data.csv'")

        final_stats = []
        
        all_scores = np.array(self.simulation_results['episode_scores'])  # (episodes, steps, agents)
        score_per_round = np.mean(all_scores, axis=(0, 1))  # Average score per round
        
        score_variance = np.var(all_scores, axis=(0, 1))  # Variance across episodes and steps
        
        all_moves = np.array(self.simulation_results['episode_moves'])  # (episodes, steps, agents)
        cooperation_rates = np.mean(all_moves == 0, axis=(0, 1))  # Average cooperation across episodes and steps
        

        for leaderboard_entry in self.simulation_results['leaderboard']:
            agent_id = leaderboard_entry['agent_id']
            agent_type = self.agent_type_lookup.get(agent_id, "unknown")
            final_stats.append({
                'agent_id': agent_id,
                'agent_type': agent_type,
                'score_per_round': score_per_round[agent_id],
                'score_variance': score_variance[agent_id],
                'cooperation_rate': cooperation_rates[agent_id]
            })
        
        final_stats_df = pd.DataFrame(final_stats)
        final_stats_df.to_csv(os.path.join(self.results_dir, 'final_statistics.csv'), index=False)
        logger.info(f"Final statistics exported to '{self.results_dir}/final_statistics.csv'")
        

        if hasattr(self, 'decision_matrices'):

            decision_data = {
                'individual_matrices': self.decision_matrices,
                'summary_matrix': self.summary_decision_matrix,
                'determinant_summary': self.decision_matrix_summary
            }
            

            import json
            decision_json_path = os.path.join(self.results_dir, 'decision_matrices.json')
            with open(decision_json_path, 'w') as f:
                json.dump(decision_data, f, indent=2, default=str)
            logger.info(f"Decision matrices exported to '{self.results_dir}/decision_matrices.json'")
        
        config_data = {
            'network_type': self.network_config['type'],
            'k_neighbors': self.network_config['k_neighbors'],
            'rewire_prob': self.network_config['rewire_prob'],
            'episode_length': self.sim_config['episode_length'],
            'num_episodes': self.sim_config['num_episodes'],
            'total_agents': self.total_agents,
            'network_matrix': self.network.tolist()
        }
        
        import json
        config_json_path = os.path.join(self.results_dir, 'simulation_config.json')
        with open(config_json_path, 'w') as f:
            json.dump(config_data, f, indent=2)
        logger.info(f"Simulation configuration exported to '{self.results_dir}/simulation_config.json'")
    
    def _calculate_decision_matrices(self):
        logger.info("Calculating decision matrices...")

        all_intended_moves = np.vstack(self.simulation_results['intended_moves'])  # Shape: (total_steps, num_agents)
        all_actual_moves = np.vstack(self.simulation_results['episode_moves'])

        self.decision_matrices = []
        
        for agent_id in range(self.total_agents):
            agent_type = self.agent_type_lookup.get(agent_id, "unknown")
            neighbors = np.where(self.network[agent_id] == 1)[0]
            
            decision_counts = {
                ('cooperate', 'cooperate'): {'cooperate': 0, 'defect': 0},
                ('cooperate', 'defect'): {'cooperate': 0, 'defect': 0},
                ('defect', 'cooperate'): {'cooperate': 0, 'defect': 0},
                ('defect', 'defect'): {'cooperate': 0, 'defect': 0}
            }
            

            for step in range(1, all_intended_moves.shape[0]):

                own_curr_intended_action = 'cooperate' if all_intended_moves[step, agent_id] == 0 else 'defect'
                

                own_prev_actual_action = 'cooperate' if all_actual_moves[step-1, agent_id] == 0 else 'defect'
                
                if len(neighbors) > 0:
                    neighbor_observed_actions = all_actual_moves[step-1, neighbors]
                    avg_neighbor_observed_action = np.mean(neighbor_observed_actions)
                    neighbor_prev_cooperated = avg_neighbor_observed_action <= 0.5
                else:
                    neighbor_prev_cooperated = True
                
                neighbor_prev_action = 'cooperate' if neighbor_prev_cooperated else 'defect'
                
                situation = (own_prev_actual_action, neighbor_prev_action)
                decision_counts[situation][own_curr_intended_action] += 1
                


            
            matrix_entries = []
            for (own_prev, neighbor_prev), counts in decision_counts.items():
                total_cases = counts['cooperate'] + counts['defect']
                
                if total_cases > 0:
                    cooperation_rate = counts['cooperate'] / total_cases
                else:
                    cooperation_rate = 0.0
                
                matrix_entries.append((own_prev, neighbor_prev, cooperation_rate, total_cases))
            

            matrix_dict = {}
            for own_prev, neighbor_prev, cooperation_rate, total_cases in matrix_entries:
                defect_rate = 1.0 - cooperation_rate
                matrix_dict[(own_prev, neighbor_prev)] = cooperation_rate
                
                self.decision_matrices.append({
                    'agent_id': agent_id,
                    'agent_type': agent_type,
                    'agent_previous_move': own_prev,
                    'neighbors_previous_move': neighbor_prev,
                    'cooperation_rate': cooperation_rate,
                    'defect_rate': defect_rate,
                    'total_cases': total_cases,
                    'cooperation_count': int(cooperation_rate * total_cases),
                    'defect_count': int(defect_rate * total_cases)
                })
        
        self._calculate_summary_decision_matrix()
    
    def _calculate_summary_decision_matrix(self):
        summary_matrix = {
            ('cooperate', 'cooperate'): {'cooperate': 0, 'defect': 0},
            ('cooperate', 'defect'): {'cooperate': 0, 'defect': 0},
            ('defect', 'cooperate'): {'cooperate': 0, 'defect': 0},
            ('defect', 'defect'): {'cooperate': 0, 'defect': 0}
        }
        

        for entry in self.decision_matrices:
            situation = (entry['agent_previous_move'], entry['neighbors_previous_move'])
            summary_matrix[situation]['cooperate'] += entry['cooperation_count']
            summary_matrix[situation]['defect'] += entry['defect_count']
        
        self.summary_decision_matrix = []
        coop_prob_map = {}
        
        for situation in [('cooperate', 'cooperate'), ('cooperate', 'defect'),
                         ('defect', 'cooperate'), ('defect', 'defect')]:
            own_prev, neighbor_prev = situation
            counts = summary_matrix[situation]
            total_cases = counts['cooperate'] + counts['defect']
            
            if total_cases > 0:
                cooperation_rate = counts['cooperate'] / total_cases
            else:
                cooperation_rate = 0.0
            
            coop_prob_map[situation] = cooperation_rate
            
            self.summary_decision_matrix.append({
                'agent_previous_move': own_prev,
                'neighbors_previous_move': neighbor_prev,
                'cooperation_rate': cooperation_rate,
                'total_cases': total_cases,
                'cooperation_count': counts['cooperate'],
                'defect_count': counts['defect']
            })
        
        # Calculate decision matrix summary with determinant
        self._calculate_decision_matrix_summary()
    
    def _calculate_decision_matrix_summary(self):
        """Calculate summary statistics for decision matrices including determinant"""
        import numpy as np
        
        # Extract probabilities for determinant calculation
        # Format: (p_CC, p_CD, p_DC, p_DD) where p_XY = P(cooperate | I did X, opponent did Y)
        coop_prob_map = {}
        for entry in self.summary_decision_matrix:
            situation = (entry['agent_previous_move'], entry['neighbors_previous_move'])
            coop_prob_map[situation] = entry['cooperation_rate']
        
        # Map to Press & Dyson format
        p_CC = coop_prob_map.get(('cooperate', 'cooperate'), 0.0)
        p_CD = coop_prob_map.get(('cooperate', 'defect'), 0.0)
        p_DC = coop_prob_map.get(('defect', 'cooperate'), 0.0)
        p_DD = coop_prob_map.get(('defect', 'defect'), 0.0)
        
        # Calculate determinant using Press & Dyson 2012 condition
        R, S, T, P = 3.0, 0.0, 5.0, 1.0  # Standard PD payoffs
        matrix = np.array([
            [p_CC - 1,    p_CD - 1,    R - P],
            [p_DC - p_DD, p_CC - p_CD, T - S],
            [p_CD - p_DD, p_CC - p_DC, R - P]
        ])
        determinant = np.linalg.det(matrix)
        
        self.decision_matrix_summary = {
            'probabilities': {
                'p_CC': p_CC,
                'p_CD': p_CD, 
                'p_DC': p_DC,
                'p_DD': p_DD
            },
            'determinant': determinant,
            'is_zero_determinant': abs(determinant) < 1e-6,
            'value': determinant
        }
    
    def _save_decision_matrices_json(self):
        import json
        output_data = {
            'individual_matrices': self.decision_matrices,
            'summary_matrix': self.summary_decision_matrix,
        }
        
        with open(os.path.join(self.results_dir, 'decision_matrices.json'), 'w') as f:
            json.dump(output_data, f, indent=2)

    
    def print_summary(self):
        logger.info("Simulation completed successfully!")
        logger.info(f"Network: {self.network_config['type']} with {self.network_config['k_neighbors']} neighbors")
        logger.info(f"Total Agents: {self.total_agents}")
        logger.info(f"Episodes: {self.sim_config['num_episodes']} x {self.sim_config['episode_length']} steps")
        logger.info(f"Results saved to: {self.results_dir}")
        

        if os.path.exists(self.results_dir):
            files = os.listdir(self.results_dir)
            logger.info(f"Files in results directory: {files}")
    

def calculate_zd_determinant(strategy):
    p_CC, p_CD, p_DC, p_DD = strategy
    R, S, T, P = (3, 0, 5, 1)

    matrix = np.array([
        [p_CC - 1,    p_CD - 1,    R - P],
        [p_DC - p_DD, p_CC - p_CD, T - S],
        [p_CD - p_DD, p_CC - p_DC, S - P]
    ])
    
    return np.linalg.det(matrix)


#============================================================================== VERY SLOW
def analyse_and_plot_determinants(simulator, num_samples_per_state=5000):
    #calculate and plot determinants for all agents in simulation against their scores

    agent_data = []
    
    for entry in simulator.simulation_results['leaderboard']:
        agent_id = entry['agent_id']
        agent_type = entry['agent_type']
        final_score = entry['avg_score_per_round']
        agent = simulator.agents[agent_id]

        if hasattr(agent, 'eval'):
            agent.eval()
        if hasattr(agent, 'training'):
            agent.training = False
        if hasattr(agent, 'train'):
            agent.train(False)

        reaction_counts = {
            'CC': {0: 0, 1: 0}, 'CD': {0: 0, 1: 0},
            'DC': {0: 0, 1: 0}, 'DD': {0: 0, 1: 0}
        }
        states_to_force = [
            {'name': 'CC', 'my_action': 0, 'opponent_action': 0},
            {'name': 'CD', 'my_action': 0, 'opponent_action': 1},
            {'name': 'DC', 'my_action': 1, 'opponent_action': 0},
            {'name': 'DD', 'my_action': 1, 'opponent_action': 1},
        ]

        for state_info in states_to_force:
            for _ in range(num_samples_per_state):
                if hasattr(agent, 'set_last_actions'):
                    agent.set_last_actions(state_info['my_action'], state_info['opponent_action'])
                    obs = None
                else:
                    dummy_episode = np.zeros((2, simulator.total_agents))
                    dummy_episode[0, agent_id] = state_info['my_action']
                    neighbors = np.where(simulator.network[agent_id] == 1)[0]
                    if len(neighbors) > 0:
                        dummy_episode[0, neighbors[0]] = state_info['opponent_action']
                    obs = create_standard_observation(agent_id, 1, dummy_episode, simulator.network, simulator.total_agents)
                    
                    # mappo edge case
                    if 'mappo' in agent_type.lower():
                        obs = np.array([
                            float(state_info['my_action']),
                            0.5,
                            0.5,
                            0.5
                        ])
                        
                        obs_2d = np.zeros((simulator.total_agents, 4))
                        obs_2d[agent_id] = obs
                        obs = obs_2d
                    elif hasattr(agent, 'actor') and hasattr(agent.actor, 'feature_net'):
                        if len(obs.shape) == 1 and obs.shape[0] == 4:
                            pass
                        else:
                            obs = np.array([
                                float(state_info['my_action']),
                                0.5,
                                0.5,
                                0.5
                            ])
                if hasattr(agent, 'get_action'):
                    try:
                        result = agent.get_action(obs, deterministic=True)
                        if isinstance(result, tuple):
                            reaction, _, _ = result
                        else:
                            reaction = result
                    except TypeError:
                        result = agent.get_action(obs)
                        if isinstance(result, tuple):
                            reaction, _, _ = result
                        else:
                            reaction = result
                else:
                    reaction = agent.get_action()
                if isinstance(reaction, np.ndarray):
                    if reaction.size == 1:
                        reaction = int(reaction.item())
                    else:
                        reaction = int(reaction[agent_id])
                elif hasattr(reaction, 'item'):
                    reaction = reaction.item()
                else:
                    reaction = int(reaction)
                
                reaction_counts[state_info['name']][reaction] += 1
        
        p_cc = reaction_counts['CC'][0] / sum(reaction_counts['CC'].values())
        p_cd = reaction_counts['CD'][0] / sum(reaction_counts['CD'].values())
        p_dc = reaction_counts['DC'][0] / sum(reaction_counts['DC'].values())
        p_dd = reaction_counts['DD'][0] / sum(reaction_counts['DD'].values())
        
        true_strategy = (p_cc, p_cd, p_dc, p_dd)
        true_determinant = calculate_zd_determinant(true_strategy)
        
        agent_data.append({
            'id': agent_id,
            'type': agent_type,
            'score': final_score,
            'determinant': true_determinant
        })
        logger.info(f"Agent {agent_id} ({agent_type}): Avg Score={final_score:.3f}, True Determinant={true_determinant:.4f}")

    plt.figure(figsize=(12, 8))

    agent_types = sorted(list(set([d['type'] for d in agent_data])))
    colors = plt.cm.get_cmap('tab10', len(agent_types))
    color_map = {agent_type: colors(i) for i, agent_type in enumerate(agent_types)}

    for agent_type in agent_types:
        type_data = [d for d in agent_data if d['type'] == agent_type]
        determinants = [d['determinant'] for d in type_data]
        scores = [d['score'] for d in type_data]
        plt.scatter(determinants, scores, 
                    color=color_map[agent_type], 
                    label=agent_type, 
                    alpha=0.8, s=100)

    plt.axvline(x=0.0, color='r', linestyle='--', label='Zero Determinant')
    plt.title('Final Agent Score vs. True ZD Determinant')
    plt.xlabel('True Determinant of Final Strategy (from Offline Analysis)')
    plt.ylabel('Average Score Per Round')
    plt.legend()
    plt.grid(True, which='both', linestyle='--', linewidth=0.5)
    
    plot_path = os.path.join(simulator.results_dir, 'score_vs_determinant_analysis.png')
    plt.savefig(plot_path, dpi=300)
    plt.close()
    logger.info(f"Score vs. Determinant plot saved to {plot_path}")

#==============================================================================


# =============================================================================
# BASE CLASSES
# =============================================================================

class BaseAgent:
   
    def __init__(self, agent_id):
        self.agent_id = agent_id
        self.history = []
        self.learning_mode = 'static'
    
    def reset(self):
        self.history = []


class TitForTatAgent(BaseAgent):
    def get_action(self, obs):
        if len(self.history) == 0:
            action = 0  #start with cooperation
        else:
            # obs[1] contains the average neighbour action
            avg_neighbor_action = obs[1]
            
            #if average > 0.5, most neighbors defected, so defect
            action = 1 if avg_neighbor_action > 0.5 else 0
        
        self.history.append(action)
        return action

class CooperatorAgent(BaseAgent):
    def get_action(self, obs):
        action = 0  # Always cooperate
        self.history.append(action)
        return action

class DefectorAgent(BaseAgent):
    def get_action(self, obs):
        action = 1  # Always defect
        self.history.append(action)
        return action



def main():
    logger.info("Starting NIPD Agent Simulator")
    
    simulator = AgentSimulator(AGENT_CONFIG, NETWORK_CONFIG, SIMULATION_CONFIG)
    simulator.run_simulation()
    simulator.print_summary()


if __name__ == "__main__":
    main()
