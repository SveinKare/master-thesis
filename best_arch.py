"""Print the best architecture found in an evolve.py run: the individual with the highest
fitness over all generations (the top of the "best" curve in plot_evo.py).

  python best_arch.py results/evo_ppo_Ant-v5_<timestamp>.json
"""
import json
import sys

record = json.load(open(sys.argv[1]))
gen, ind = max(((g["generation"], i) for g in record["generations"] for i in g["individuals"]),
               key=lambda x: x[1]["fitness"])
print(f"generation {gen}, uid {ind['uid']}, fitness {ind['fitness']:.1f}")
print(f"actor:  [{ind['actor']}]")
print(f"critic: [{ind['critic']}]")
