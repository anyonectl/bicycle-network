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
iterations = 500
tournament_size = 10
elitism = True
n_elites = 2
mutation_probability = 0.3
demand_weight = 0.4
directness_weight = 0.6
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
filename = f"ga_result_n{n}_ite{iterations}_bdg{budget}_demw{dem_w_str}_dirw{dir_w_str}"
with open(f"{DATA_PATH}{filename}.json", "w") as json_file:
    json.dump(ga.ga_run_to_jsonable(result), json_file, indent=4)
