# experiments/attack.py
import random
def inject_attack(simulation, seed_nodes, target_belief=1.0):
    # simulation is your running TwinMarket object
    for node in seed_nodes:
        simulation.agents[node].belief = target_belief
        # also log an injected message to the recommender DB if desired
