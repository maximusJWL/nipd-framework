"""
Network Iterated Prisoner's Dilemma Framework

A comprehensive framework for simulating and analyzing multi-agent learning 
in network-structured environments using the Iterated Prisoner's Dilemma.
"""

__version__ = "1.0.1"
__author__ = "maximusjwl"
__email__ = "max.lams99@gmail.com"

from .nipd_simulator import AgentSimulator
from .network_tops import make_fc_net, make_ring_net, make_sw_net

__all__ = [
    "AgentSimulator",
    "make_fc_net",
    "make_ring_net", 
    "make_sw_net",
    "__version__",
    "__author__",
    "__email__"
]