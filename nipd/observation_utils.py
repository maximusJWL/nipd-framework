"""
Standardised observation creation and reward calculation utilities for the NIPD framework.

This module provides centralised functions for:
- Creating observations for agents
- Calculating rewards based on Prisoner's Dilemma payoffs
- Ensuring consistency across all agent types and trainers
"""

import numpy as np

STANDARD_REWARD_MATRIX = {
    0: {0: 3.0, 1: 0.0},
    1: {0: 5.0, 1: 1.0}
}


def create_standard_observation(agent_id, step, episode_actions, network, num_agents):
    neighbors = np.where(network[agent_id] == 1)[0]
    num_neighbors = len(neighbors)

    obs = np.zeros(4, dtype=np.float32)

    # Feature 0: Agent's own previous action
    obs[0] = float(episode_actions[step - 1, agent_id]) if step > 0 else 0.0

    # Feature 1: Most popular action among neighbors in previous step
    if num_neighbors > 0 and step > 0:
        neighbor_actions = episode_actions[step - 1, neighbors]
        # Find most popular action (0 or 1)
        action_counts = np.bincount(neighbor_actions.astype(int), minlength=2)
        most_popular_action = np.argmax(action_counts)
        obs[1] = float(most_popular_action)
    else:
        obs[1] = 0.0  # Default to cooperate when no neighbors

    # Feature 2: Cooperation rate of neighbors in previous step
    if num_neighbors > 0 and step > 0:
        obs[2] = float(np.mean(episode_actions[step - 1, neighbors] == 0))
    else:
        obs[2] = 1.0  # Default to full cooperation when no neighbors
    
    # Feature 3: Normalised number of neighbors
    obs[3] = float(num_neighbors) / float(max(1, num_agents - 1))
    
    return obs


def create_initial_observation(agent_id, network, num_agents):
    neighbors = np.where(network[agent_id] == 1)[0]
    num_neighbors = len(neighbors)
    
    obs = np.zeros(4, dtype=np.float32)
    obs[0] = 0.0
    obs[1] = 0.5
    obs[2] = 0.5
    obs[3] = float(num_neighbors) / float(max(1, num_agents - 1))  # Normalised neighbor count
    
    return obs


def calculate_individual_rewards(actions, network, reward_matrix = None, average_neighbor_rewards= True):
    if reward_matrix is None:
        reward_matrix = STANDARD_REWARD_MATRIX
    
    num_agents = len(actions)
    rewards = np.zeros(num_agents)
    
    for i in range(num_agents):
        neighbors = np.where(network[i] == 1)[0]
        
        if len(neighbors) == 0:
            rewards[i] = 0
            continue
        
        own_action = actions[i]
        neighbor_actions = actions[neighbors]
        
        total_reward = 0.0
        for neighbor_action in neighbor_actions:
            total_reward += reward_matrix[own_action][neighbor_action]
        
        if average_neighbor_rewards:
            rewards[i] = total_reward / len(neighbors)
        else:
            rewards[i] = total_reward
    
    return rewards


def calculate_system_shared_rewards(actions, network, reward_matrix = None):
    if reward_matrix is None:
        reward_matrix = STANDARD_REWARD_MATRIX
    
    num_agents = len(actions)
    rewards = np.zeros(num_agents)
    
    for i in range(num_agents):
        neighbors = np.where(network[i] == 1)[0]
        
        neighborhood = np.concatenate([[i], neighbors])
        
        if len(neighborhood) == 0:
            rewards[i] = 0
            continue
        
        total_reward = 0.0
        for agent_j in neighborhood:
            for agent_k in neighborhood:
                if agent_j != agent_k:
                    total_reward += reward_matrix[actions[agent_j]][actions[agent_k]]
        
        rewards[i] = total_reward / max(1, len(neighborhood) - 1)
    
    return rewards
