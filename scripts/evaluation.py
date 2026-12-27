# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.6
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Evaluate GA-produced generations and networks

# %% [markdown]
# ## Setup

# %%
import json
from bicycle_network import plot
import bicycle_network.genetic_algorithm as ga
import geopandas as gpd

# %%
ROOT = "../results/"
PLOT_PATH = ROOT + "plots/"
DATA_PATH = ROOT + "network-data/"
INITIAL_POP_FILE = f"{DATA_PATH}start_population_medium_n200_261127.json"
GEN_FILE = f"{DATA_PATH}ga_result_n200_ite500_bdg150_demw08_dirw02.json"
GRID_FILE = f"{DATA_PATH}grid.geojson"
SEED_POINTS_FILE = f"{DATA_PATH}seed_points.geojson"

# %% [markdown]
# ### Load data

# %%
grid = gpd.read_file(GRID_FILE)
seed_points = gpd.read_file(SEED_POINTS_FILE)

# %%
with open(GEN_FILE, "r") as fp:
    data = json.load(fp)
result = ga.jsonable_to_ga_run(data)

# %%
iterations = result["iterations"]
budget = result["budget"]
elitism = result["elitism"]
n_elites = result["n_elites"]
tournament_size = result["tournament_size"]
mutation_probability = result["mutation_probability"]
demand_weight = result["demand_weight"]
directness_weight = result["directness_weight"]

print(f"Iterations: {iterations}")
print(f"Population size: {len(result["generations"][0])}")
print(f"Budget: {budget}")
print(f"Elitism: {elitism}")
print(f"Number of elites: {n_elites}")
print(f"Tournament size: {tournament_size}")
print(f"Mutation probability: {mutation_probability}")
print(f"Demand weight: {demand_weight}")
print(f"Directness weight: {directness_weight}")

# %%
if budget == 150:
    letter = "A"
elif budget == 250:
    letter = "B"
elif budget == 107:
    letter = "C"
else:
    letter = "X"

if demand_weight == 0.8 and directness_weight == 0.2:
    num = 1
elif demand_weight == 0.7 and directness_weight == 0.3:
    num = 2
elif demand_weight == 0.6 and directness_weight == 0.4:
    num = 3
elif demand_weight == 0.5 and directness_weight == 0.5:
    num = 4
elif demand_weight == 0.4 and directness_weight == 0.6:
    num = 5
else:
    num = 99

config = f"{letter}{num}"

# %% [markdown]
# ## Plots

# %% [markdown]
# ### Scatter plot
# Scatter plot with x-axis the total length of a network,
# y-axis the percentage of demand met

# %%
plot.scatter(
    result,
    "fitness",
    budget,
    save=True,
    title=config,
    output_path=PLOT_PATH,
)
plot.scatter(
    result,
    "demand_coverage",
    budget,
    save=True,
    title=config,
    output_path=PLOT_PATH,
)
plot.scatter(
    result,
    "directness",
    budget,
    save=True,
    title=config,
    output_path=PLOT_PATH,
)

# %%
plot.progress(result, budget, save=False, output_path=PLOT_PATH)

# %%
front_networks = plot.tradeoff(
    result,
    budget,
    save=True,
    title=config,
    output_path=PLOT_PATH,
)

# %%
sorted_fronts = sorted(
    front_networks,
    key=lambda nw: nw[1]["fitness"],
    reverse=True,
)
best_networks = dict(enumerate(item[1] for item in sorted_fronts))

# %%
top_20 = {i: best_networks[i] for i in range(20)}
plot.population(
    top_20,
    seed_points,
    grid,
    save=True,
    output_path=PLOT_PATH,
    filename="top20",
    gen=-99,
)

# %% [markdown]
# ## Save top 20 as JSON

# %%
dem_w_str = str(demand_weight).replace(".", "")
dir_w_str = str(directness_weight).replace(".", "")
filename = f"top_networks_demand_n200_ite{iterations}_bdg{budget}_demw{dem_w_str}_dirw{dir_w_str}"
with open(f"{DATA_PATH}{filename}.json", "w") as json_file:
    json.dump(ga.pop_to_jsonable(best_networks), json_file, indent=4)

# %%
plot.metric_progress(result, save=True, title=config)

# %%
best_gen, best_nw = sorted_fronts[0]  # (first generation seen, network dict)

plot.network(
    best_nw,
    seed_points,
    grid,
    save=True,
    original_gen=best_gen,
    title=config,
    output_path=PLOT_PATH,
    filename="best_network",
)

# %%
with open(INITIAL_POP_FILE, "r") as fp:
    start_pop = json.load(fp)

start_pop = {
    int(k): {**v, "paths": {int(pk): pv for pk, pv in v["paths"].items()}}
    for k, v in start_pop.items()
}

# %%
import numpy as np

SEED: int = 3581054352
RNG: np.random.Generator = np.random.default_rng(seed=SEED)

# %%
selected_networks = RNG.choice(list(start_pop), size=20, replace=False)

# %%
sampled_pop = {0: start_pop[0], 80: start_pop[80], 90: start_pop[90], 10: start_pop[10]}
plot.start_population(
    sampled_pop,
    seed_points,
    grid,
    save=True,
    output_path=PLOT_PATH,
)

# %%
