# NIPD - Network Iterated Prisoner's Dilemma

A flexible framework for simulating multi-agent interactions in network-based Iterated Prisoner's Dilemma games.

## Features

- Multiple agent types: DPPO, MAPPO, LOLA, Q-Learning, Q-Network
- Various network topologies: fully connected, ring, small-world
- Online and offline versions of each agent
- Comprehensive visualisation and analysis tools
- Configurable reward matrices and noise parameters
- Exploitation simulation: Studies whether a focus agent can learn extortionate strategies through modified reward structures

## Installation

```bash
pip install -r requirements.txt
```

## Quick Start

```python
from nipd.nipd_simulator import AgentSimulator

# Configure agents
agent_config = {
    'decentralised_ppo': 5,
    'lola': 5,
    'q_learner': 5
}

# Configure network
network_config = {
    'type': 'small_world',
    'k_neighbors': 4,
    'rewire_prob': 0.1
}

# Configure simulation
simulation_config = {
    'episode_length': 250,
    'num_episodes': 1,
    'reward_matrix': [[3.0, 0.0], [5.0, 1.0]],
    'use_system_rewards': False,
    'noise': {'enabled': True, 'probability': 0.05}
}

# Run simulation
simulator = AgentSimulator(agent_config, network_config, simulation_config)
simulator.run_simulation()
```

Or from the command line:

```bash
python -m nipd.nipd_simulator
```

to run with existing config.

## Examples

See the `examples/` directory for sample configurations and usage patterns.

### Exploitation Simulation

The exploitation simulation studies whether LOLA agents can learn extortionate strategies by modifying their reward structure. The agent receives rewards based on the difference between its score and the opponent's average score, while the opponent receives standard rewards.

```python
# Run exploitation simulation
python -m nipd.models.exploitation.exploitation
```

This simulation:
- Modifies agent's rewards to be `my_score - opponent_avg_score`, opponent_avg_score is the averaged score of all connected neighbours in the last round
- Evaluates whether agent learns to exploit the opponent
- Provides statistical analysis of performance differences

## Agent Types

- **DPPO**: Decentralised Proximal Policy Optimisation
- **MAPPO**: Multi-Agent Proximal Policy Optimisation
- **LOLA**: Learning with Opponent-Learning Awareness
- **Q-Learning**: Traditional Q-learning with tabular representation
- **Q-Network**: Deep Q-Network with LSTM architecture

## Research Applications

### Exploitation and Zero-Determinant Strategies

The framework includes specialised simulations for studying exploitation in multi-agent systems:

- **Exploitation Simulation**: Tests whether agents can learn extortionate strategies through modified reward structures
- **Zero-Determinant (ZD) Analysis**: Studies the emergence of ZD strategies in competitive environments
- **Statistical Evaluation**: Comprehensive statistical analysis of agent performance differences

## Network Topologies

- **Fully Connected**: All agents interact with all others
- **Ring**: Agents interact with k neighbors in a ring structure
- **Small World**: Ring network with random rewiring

## License

See LICENSE file for details.
