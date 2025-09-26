"""
Network topology generation functions for NIPD
"""

import numpy as np
import random


def make_fc_net(size):
    """Create a fully connected network"""
    if not isinstance(size, int) or size <= 0:
        raise ValueError("Size must be a positive integer")
    
    network = np.ones((size, size), dtype=int)
    np.fill_diagonal(network, 0)  # Remove self-connections
    return network


def make_ring_net(size, k_neighbours):
    """Create a ring network with k neighbors"""
    if not isinstance(size, int) or size <= 0:
        raise ValueError("Size must be a positive integer")
    
    if k_neighbours <= 0 or k_neighbours >= size - 1:
        raise ValueError("k_neighbours must be between 1 and size-2")
    
    network = np.zeros((size, size), dtype=int)
    
    for i in range(size):
        for offset in range(1, ((k_neighbours // 2) + 1)):
            # Connect to right neighbors
            neighbour_right = (i + offset) % size
            network[i][neighbour_right] = 1
            network[neighbour_right][i] = 1
            
            # Connect to left neighbors
            neighbour_left = (i - offset) % size
            network[i][neighbour_left] = 1
            network[neighbour_left][i] = 1
    
    return network


def make_sw_net(size, k_neighbours, p_rewire):
    """Create a small-world network using Watts-Strogatz model"""
    if not isinstance(size, int) or size <= 0:
        raise ValueError("Size must be a positive integer")
    
    if k_neighbours <= 0 or k_neighbours >= size:
        raise ValueError("k_neighbours must be between 1 and size-1")
    
    if k_neighbours == (size - 1):
        return make_fc_net(size)
    
    if k_neighbours % 2 != 0:
        raise ValueError("k_neighbours must be even")
    
    if not (0.0 <= p_rewire <= 1.0):
        raise ValueError("Rewiring probability (p_rewire) must be between 0.0 and 1.0.")
    
    # Start with a ring network
    edges = set()
    for i in range(size):
        for offset in range(1, ((k_neighbours // 2) + 1)):
            neighbour_right = (i + offset) % size
            u, v = (i, neighbour_right) if i < neighbour_right else (neighbour_right, i)
            edges.add((u, v))
    
    # Rewire edges with probability p_rewire
    edges_to_rewire = list(edges)
    for u, v in edges_to_rewire:
        if random.random() < p_rewire:
            # Remove the edge
            edges.discard((u, v))
            
            # Find a new connection
            new_v = None
            attempts = 0
            while new_v is None and attempts < size:
                potential_new_v = random.randint(0, size - 1)
                if potential_new_v != u:
                    potential_edge = (u, potential_new_v) if u < potential_new_v else (potential_new_v, u)
                    if potential_edge not in edges:
                        new_v = potential_new_v
                attempts += 1
            
            if new_v is not None:
                final_edge = (u, new_v) if u < new_v else (new_v, u)
                edges.add(final_edge)
    
    # Convert edges to adjacency matrix
    network = np.zeros((size, size), dtype=int)
    for u, v in edges:
        network[u][v] = 1
        network[v][u] = 1
    
    return network