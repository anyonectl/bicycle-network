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
# # Genetic Algorithm
#
# Starting from a population of connected networks.

# %% [markdown]
# ## Setup

# %%
import json
import numpy as np
import geopandas as gpd
import bicycle_network.genetic_algorithm as ga

# %%
SEED: int = 3581054352
RNG: np.random.Generator = np.random.default_rng(seed=SEED)
ROOT = "../"
PLOT_PATH = ROOT + "results/plots/"
DATA_PATH = ROOT + "results/network-data/"
INITIAL_POP_FILE = f"{DATA_PATH}start_population_medium_n200_261127.json"
DEMAND_MATRIX_FILE = f"{DATA_PATH}demand_matrix.geojson"
GRID_FILE = f"{DATA_PATH}grid.geojson"
SEED_POINTS_FILE = f"{DATA_PATH}seed_points.geojson"

# %% [markdown]
# ### Load data

# %%
demand_matrix = gpd.read_file(DEMAND_MATRIX_FILE)
grid = gpd.read_file(GRID_FILE)
seed_points = gpd.read_file(SEED_POINTS_FILE)


# %% [markdown]
# #### Initial population

# %%
with open(INITIAL_POP_FILE, "r") as fp:
    data = json.load(fp)
start_pop = ga.convert_start_json_to_pop(data)

# %% [markdown]
# ## Run GA

# %%
n = len(start_pop)
iterations = 600
tournament_size = 5
elitism = True
n_elites = 2
mutation_probability = 0.3
demand_weight = 0.3
directness_weight = 0.7
max_edges = int(seed_points["neighbours"].apply(len).sum() // 2)
budget = max_edges // 3

print(f"Iterations: {iterations}")
print(f"Population size: {len(start_pop)}")
print(f"Budget: {budget}")
print(f"Demand weight: {demand_weight}")
print(f"Directness weight: {directness_weight}")
print(f"Elitism: {elitism}")
print(f"Number of elites: {n_elites}")
print(f"Tournament size: {tournament_size}")
print(f"Mutation probability: {mutation_probability}")
print(f"Max edges: {max_edges}")

# %%
result = ga.run(
    start_pop,
    iterations,
    budget,
    tournament_size,
    elitism,
    n_elites,
    mutation_probability,
    seed_points,
    grid,
    demand_matrix,
    demand_weight,
    directness_weight,
    SEED,
)

# %% [markdown]
# ## Save generations as JSON

# %%
dem_w_str = str(demand_weight).replace(".", "")
dir_w_str = str(directness_weight).replace(".", "")
mut_p_str = str(mutation_probability).replace(".", "")
filename = f"ga_result_n{n}_bdg{budget}_demw{dem_w_str}_dirw{dir_w_str}_ite{iterations}_tourn{tournament_size}_mp{mut_p_str}"
with open(f"{DATA_PATH}{filename}.json", "w") as json_file:
    json.dump(ga.ga_run_to_jsonable(result), json_file, indent=4)

# %%
from bicycle_network import plot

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
elif demand_weight == 0.3 and directness_weight == 0.7:
    num = 6
else:
    num = 99

config = f"{letter}{num}"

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
front_networks = plot.tradeoff(
    result,
    budget,
    save=True,
    title=config,
    output_path=PLOT_PATH,
)
sorted_fronts = sorted(
    front_networks,
    key=lambda nw: nw[1]["fitness"],
    reverse=True,
)
best_networks = dict(enumerate(item[1] for item in sorted_fronts))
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
plot.metric_progress(result, save=True, title=config)
best_gen, best_nw = sorted_fronts[0]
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
