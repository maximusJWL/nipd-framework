"""
Basic Tit-for-Tat Example

Simple simulation with Tit-for-Tat agents and noise.
"""

from nipd.nipd_simulator import AgentSimulator

def main():
    print("Running Basic Tit-for-Tat Simulation")
    print("=" * 50)

    agent_config = {
        'titfortat': 10,
    }
    
    network_config = {
        'type': 'small_world',
        'k_neighbors': 2,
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
            'probability': 0.1
        }
    }

    simulator = AgentSimulator(agent_config, network_config, simulation_config)
    simulator.run_simulation()

if __name__ == "__main__":
    main()
    
