#!/usr/bin/env python3
"""
Mixed Agents Example

Simulation with 2 of each agent type and noise.
"""

from nipd.nipd_simulator import AgentSimulator

def main():
    print("Running Mixed Agents Simulation")
    print("=" * 50)
    
    agent_config = {
        'decentralised_ppo': 2,
        'q_network': 2,
        'lola': 2,
        'q_learner': 2,
        'titfortat': 2,
        'standard_mappo': 2,
        'cooperative_mappo': 2,
        'online_simple_q': 2,
        'online_q_network': 2,
        'online_decentralised_ppo': 2,
        'online_mappo': 2,
        'online_lola': 2,
        'cooperator': 0,
        'defector': 0,
    }
    
    network_config = {
        'type': 'small_world',
        'k_neighbors': 4,
        'rewire_prob': 0.1
    }
    
    simulation_config = {
        'episode_length': 250,
        'num_episodes': 1,
        'reward_matrix': [
            [3.0, 0.0],  # Cooperate vs [Cooperate, Defect]
            [5.0, 1.0]   # Defect vs [Cooperate, Defect]
        ],
        'use_system_rewards': False,
        'noise': {
            'enabled': True,
            'probability': 0.05
        }
    }
    simulator = AgentSimulator(agent_config, network_config, simulation_config)
    simulator.run_simulation()

if __name__ == "__main__":
    main()
