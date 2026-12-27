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
import geopandas as gpd
import bicycle_network.genetic_algorithm as ga

# plotting functions
from math import ceil
from matplotlib.collections import LineCollection
from mpl_toolkits.axes_grid1 import make_axes_locatable
from matplotlib.lines import Line2D
import numpy as np
import matplotlib as mpl
from matplotlib import pyplot as plt
from matplotlib import colormaps as mplcm
from matplotlib.colors import Normalize
from geopandas import GeoDataFrame as gdf
from geopandas import GeoSeries
from shapely import LineString
from datetime import datetime as dt
import networkx as nx

# %%
ROOT = "../results/"
PLOT_PATH = ROOT + "plots/"
DATA_PATH = ROOT + "network-data/"
INITIAL_POP_FILE = f"{DATA_PATH}start_population_medium_n200_261127.json"
DEMAND_MATRIX_FILE = f"{DATA_PATH}demand_matrix.geojson"
GRID_FILE = f"{DATA_PATH}grid.geojson"
SEED_POINTS_FILE = f"{DATA_PATH}seed_points.geojson"
RESULT_PATH = DATA_PATH + "ga_result_"
A1_FILE = f"{RESULT_PATH}n200_bdg150_demw08_dirw02_ite600_tourn5_mp03.json"
A2_FILE = f"{RESULT_PATH}n200_bdg150_demw07_dirw03_ite600_tourn5_mp03.json"
A3_FILE = f"{RESULT_PATH}n200_bdg150_demw06_dirw04_ite600_tourn5_mp03.json"
B1_FILE = f"{RESULT_PATH}n200_bdg250_demw08_dirw02_ite600_tourn5_mp03.json"
B2_FILE = f"{RESULT_PATH}n200_bdg250_demw07_dirw03_ite600_tourn5_mp03.json"
B3_FILE = f"{RESULT_PATH}n200_bdg250_demw06_dirw04_ite600_tourn5_mp03.json"
B4_FILE = f"{RESULT_PATH}n200_bdg250_demw05_dirw05_ite600_tourn5_mp03.json"
B5_FILE = f"{RESULT_PATH}n200_bdg250_demw04_dirw06_ite600_tourn5_mp03.json"
B6_FILE = f"{RESULT_PATH}n200_bdg250_demw03_dirw07_ite600_tourn5_mp03.json"

# %% [markdown]
# ### Load data

# %%
demand_matrix = gpd.read_file(DEMAND_MATRIX_FILE)
grid = gpd.read_file(GRID_FILE)
seed_points = gpd.read_file(SEED_POINTS_FILE)


# %%
def read(gen_file):
    with open(gen_file, "r") as fp:
        data = json.load(fp)
    return ga.jsonable_to_ga_run(data)


# %%
A1 = read(A1_FILE)
A2 = read(A2_FILE)
A3 = read(A3_FILE)
B1 = read(B1_FILE)
B2 = read(B2_FILE)
B3 = read(B3_FILE)
B4 = read(B4_FILE)
B5 = read(B5_FILE)
B6 = read(B6_FILE)

# %% [markdown]
# ## Plot functions

# %%
mpl.rcParams.update(
    {
        "font.family": "serif",
        "font.size": 10,
        "axes.linewidth": 0.6,
        "grid.linestyle": "-",
        "grid.alpha": 0.3,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
    }
)


def current_time() -> str:
    year = str(dt.now().year)[2:]
    month = dt.now().month
    date = dt.now().day
    hour = dt.now().hour
    min = dt.now().minute
    return f"{year}{month}{date}{hour}{min}"


def _save(fig, output_path, name, format="png"):
    if format == "png":
        fig.savefig(
            f"{output_path}{name}_{current_time()}.png", dpi=300, transparent=True
        )
    else:
        fig.savefig(f"{output_path}{name}_{current_time()}.{format}", transparent=True)


def _save_pop(fig, output_path, name, format="png"):
    if format == "png":
        fig.savefig(
            f"{output_path}{name}_{current_time()}.png",
            bbox_inches="tight",
            dpi=300,
            transparent=True,
        )
    else:
        fig.savefig(
            f"{output_path}{name}_{current_time()}.{format}",
            bbox_inches="tight",
            transparent=True,
        )


AXIS_LIMITS = {
    "tradeoff": {"x": (0, 1.0), "y": (0, 1.0)},
    "scatter": {"x": (0, 449), "y": (0, 1.0)},
    "metric_progress": {"x": (0, 600), "y": (0, 1.0)},
}


def _set_limits(ax, plot_key):
    lim = AXIS_LIMITS[plot_key]
    ax.set_xlim(lim["x"])
    ax.set_ylim(lim["y"])
    ax.margins(0)


def demand_per_hex(grid, seed_points, save=False, output_path="../results/plots/"):
    total_demand = seed_points["total_demand"]
    seed_points["total_demand_norm"] = (total_demand - total_demand.min()) / (
        total_demand.max() - total_demand.min()
    )

    fig, ax = plt.subplots(figsize=(6, 6))
    edges = GeoSeries([grid.boundary.union_all()], crs=grid.crs)
    edges.plot(ax=ax, color="lightgrey", zorder=1, lw=0.5)
    seed_points.plot(
        ax=ax,
        column="total_demand_norm",
        cmap="Blues",
        vmin=0,
        vmax=1,
        zorder=0,
        legend=True,
    )
    grid["centroid"].plot(ax=ax, color="black", zorder=2, markersize=1.5, alpha=0.8)
    ax.set_axis_off()
    # ax.set_title("Accumulated demand per seed point")
    plt.tight_layout()
    if save:
        name = "demand_per_hex"
        _save_pop(fig, f"{output_path}pdf/", name, format="pdf")
        _save_pop(fig, f"{output_path}svg/", name, format="svg")
        _save_pop(fig, f"{output_path}png/", name, format="png")
    plt.show()
    plt.close()


def top_pairs(
    grid, seed_points, demand_matrix, save=False, output_path="../results/plots/"
):
    n_top = int(round(0.005 * len(demand_matrix)))
    top = demand_matrix.nlargest(n_top, "demand_share")
    top_ids = set(top["u"]) | set(top["v"])
    top_seeds = seed_points[seed_points["id"].isin(top_ids)]
    d = top["demand_share"]
    min_w, max_w = 0.5, 7.0
    widths = min_w + (max_w - min_w) * (d - d.min()) / (d.max() - d.min())
    segments = [np.asarray(geom.coords) for geom in top.geometry]
    edges = GeoSeries([grid.boundary.union_all()], crs=grid.crs)

    fig, ax = plt.subplots(figsize=(6, 6))
    edges.plot(ax=ax, color="grey", zorder=0, lw=0.5)
    top_seeds["centroid"].plot(
        ax=ax, color="black", zorder=1, markersize=1.5, alpha=0.8
    )
    lc = LineCollection(
        segments,
        linewidths=widths.to_numpy(),
        colors="tab:blue",
        alpha=0.3,
        capstyle="round",
    )
    ax.add_collection(lc)
    ax.autoscale_view()
    ax.set_aspect("equal")
    ax.set_axis_off()
    # ax.set_title("Top 0.5 % seed point pairs by demand")
    plt.tight_layout()
    if save:
        name = "top_pairs"
        _save_pop(fig, f"{output_path}pdf/", name, format="pdf")
        _save_pop(fig, f"{output_path}svg/", name, format="svg")
        _save_pop(fig, f"{output_path}png/", name, format="png")
    plt.show()
    plt.close()


def plot_population_gdf(
    population: gdf,
    seed_points: gdf,
    grid: gdf,
    demand_type: str,
    save=False,
    output_path="../results/plots/",
    title="",
):
    n_pop = population["network_id"].nunique()
    n_cols = 4
    n_rows = ceil(n_pop / n_cols)

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 5 * n_rows))
    axes = axes.ravel()
    cmap = mplcm.get_cmap("tab10")

    for i in range(n_pop):
        ax = axes[i]
        network = population[population["network_id"].values == i]
        demand_coverage = network.at[0, "demand_coverage"]
        path_ids = network["path_id"].unique()
        colors = cmap(np.linspace(0, 1, len(path_ids)))
        grid.boundary.plot(ax=ax, color="grey", lw=1)
        seed_points["geometry"].plot(ax=ax, color="black", markersize=1)

        for path_id in path_ids:
            network[network["path_id"] == path_id].iloc[[0]].plot(
                ax=ax, lw=5, alpha=0.5, label=path_id, color=colors[path_id]
            )

        # ax.legend()
        ax.set_title(f"Network {i}, demand coverage: {demand_coverage:.2f} %")
        ax.set_axis_off()

    fig.suptitle("Generation 0", fontsize=16)
    plt.tight_layout()

    filename = "start_population"
    if save:
        plt.savefig(
            f"{output_path}{filename}_{demand_type}_{title}.png",
            dpi=300,
            bbox_inches="tight",
        )
    plt.show()


def start_population(
    pop,
    seed_points: gdf,
    grid: gdf,
    save=False,
    output_path="../results/plots/",
    filename="start_population",
):
    n_pop = len(pop)
    n_cols = 2
    n_rows = ceil(n_pop / n_cols)
    xmin, ymin, xmax, ymax = grid.total_bounds
    aspect = (xmax - xmin) / (ymax - ymin)
    pad = 0.02 * max(xmax - xmin, ymax - ymin)
    cell_h = 5
    cell_w = cell_h * aspect
    fig, axes = plt.subplots(
        n_rows, n_cols, figsize=(cell_w * n_cols, cell_h * n_rows + 0.5)
    )
    axes = np.array(axes).ravel() if n_pop > 1 else np.array([axes])
    cmap = plt.get_cmap("tab10")
    id_to_centroid = seed_points.set_index("id")["geometry"].to_dict()

    for i, (nw_id, nw) in enumerate(pop.items()):
        ax = axes[i]
        path_ids = list(nw["paths"].keys())
        colors = cmap(np.linspace(0, 1, len(path_ids)))
        grid.boundary.plot(ax=ax, color="lightgrey", lw=1, clip_on=False)
        seed_points["geometry"].plot(ax=ax, color="black", markersize=1)

        for j, (path_id, path) in enumerate(nw["paths"].items()):
            coords = [id_to_centroid[point_id] for point_id in path]
            if len(coords) < 2:  # TODO Need to fix this in the algorithm somehow...
                print(f"Skipping path {path_id}: {coords}")
                continue
            line = LineString(coords)
            xs, ys = line.xy
            ax.plot(xs, ys, color=colors[j], lw=5, alpha=0.5)

        ax.set_xlim(xmin, xmax)
        ax.set_ylim(ymin, ymax)
        ax.set_aspect("equal", adjustable="box")
        # ax.legend()
        # ax.set_title(f"Network {nw_id}, fitness: {fitness:.4f} %")
        ax.set_axis_off()

    for ax in axes[n_pop:]:
        ax.set_axis_off()

    # fig.suptitle("Sample networks from initial population", fontsize=16)
    plt.tight_layout()
    if save:
        name = f"{filename}"
        _save_pop(fig, f"{output_path}pdf/", name, format="pdf")
        _save_pop(fig, f"{output_path}svg/", name, format="svg")
        _save_pop(fig, f"{output_path}png/", name, format="png")
    plt.show()
    plt.close()


def _draw_network(ax, graph, seed_points: gdf, grid: gdf) -> None:
    """
    Draws one network on the given axis, one colour per connected component.
    """
    xmin, ymin, xmax, ymax = grid.total_bounds
    edges = GeoSeries([grid.boundary.union_all()], crs=grid.crs)
    edges.plot(ax=ax, color="lightgrey", zorder=1, lw=0.5)
    seed_points["geometry"].plot(ax=ax, color="black", markersize=1.5, alpha=0.8)
    id_to_centroid = seed_points.set_index("id")["geometry"].to_dict()
    components = list(nx.connected_components(graph))
    colors = mplcm["tab10"](np.linspace(0, 1, max(len(components), 1)))
    for color, component in zip(colors, components):
        segments = [
            [
                (id_to_centroid[u].x, id_to_centroid[u].y),
                (id_to_centroid[v].x, id_to_centroid[v].y),
            ]
            for u, v in graph.subgraph(component).edges
        ]
        if segments:
            ax.add_collection(
                LineCollection(
                    segments, colors=[color], linewidths=5, alpha=0.5, capstyle="round"
                )
            )
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)
    ax.set_aspect("equal", adjustable="box")
    ax.set_axis_off()


def network(
    nw,
    seed_points: gdf,
    grid: gdf,
    save=False,
    original_gen=None,
    title="",
    output_path="../results/plots/",
    filename="network",
):
    fig, ax = plt.subplots(1, 1, figsize=(8, 8))
    ax.set_box_aspect(1)
    _draw_network(ax, nw["graph"], seed_points, grid)
    ax.set_title(
        f"Network: {nw['fitness']:.4f} fitness, "
        f"{nw['graph'].number_of_edges()} edges"
    )

    # if title:
    #     ax.set_title(title)
    # else:
    ax.set_title(
        f"From gen {original_gen}, {nw['graph'].number_of_edges()} edges, {nw['fitness']:.4f} fitness\n"
        f"Demand {nw['demand_coverage']:.4f}, "
        f"Directness {nw['directness']:.4f}"
    )
    # if original_gen is None:
    #     ax.set_title(
    #         f"{nw['graph'].number_of_edges()} edges, {nw['fitness']:.3f} fitness\n"
    #         f"Demand {nw['demand_coverage']:.3f}, "
    #         f"Directness {nw['directness']:.3f}"
    #     )
    # else:
    #     ax.set_title(
    #         f"From gen {original_gen}, {nw['graph'].number_of_edges()} edges, {nw['fitness']:.3f} fitness\n"
    #         f"Demand {nw['demand_coverage']:.3f}, "
    #         f"Directness {nw['directness']:.3f}"
    #     )

    plt.tight_layout()
    if save:
        id = f"gen{original_gen}_edges{nw['graph'].number_of_edges()}_fitness{nw['fitness']:.4f}_demand{nw['demand_coverage']:.4f}_direct{nw['directness']:.4f}"
        name = f"{filename}_{id}"
        _save(fig, f"{output_path}pdf/", name, format="pdf")
        _save(fig, f"{output_path}svg/", name, format="svg")
        _save(fig, f"{output_path}png/", name, format="png")
    plt.show()
    plt.close()


def population(
    pop,
    seed_points: gdf,
    grid: gdf,
    save=False,
    output_path="../results/plots/",
    filename="pop",
    gen: int = 0,
):
    n_pop = len(pop)
    n_cols = 4
    n_rows = ceil(n_pop / n_cols)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 5 * n_rows))
    axes = np.atleast_1d(axes).ravel()
    for ax, (nw_id, nw) in zip(axes, pop.items()):
        _draw_network(ax, nw["graph"], seed_points, grid)
        ax.set_title(
            f"Network {nw_id}: {nw['fitness']:.4f} fitness, "
            f"{nw['graph'].number_of_edges()} edges"
        )
    for ax in axes[n_pop:]:
        ax.set_axis_off()
    fig.suptitle(f"Gen. {gen}", fontsize=16)
    plt.tight_layout()
    if save:
        name = f"{filename}_gen{gen}"
        _save(fig, f"{output_path}pdf/", name, format="pdf")
        _save(fig, f"{output_path}svg/", name, format="svg")
        _save(fig, f"{output_path}png/", name, format="png")
    plt.show()
    plt.close()


def scatter(
    result,
    measure="fitness",
    budget=None,
    save=False,
    title="",
    output_path="../results/plots/",
):
    gens = result["generations"]
    cmap = mplcm["viridis"]
    pop_ids = sorted(gens)
    norm = Normalize(vmin=pop_ids[0], vmax=pop_ids[-1])
    match measure:
        case "fitness":
            ylabel = "Fitness"
        case "demand_coverage":
            ylabel = "Demand coverage"
        case "directness":
            ylabel = "Directness"
        case _:
            raise NotImplementedError
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.set_box_aspect(1)
    for pop in pop_ids:
        networks = list(gens[pop].values())
        n_edges = [nw["graph"].number_of_edges() for nw in networks]
        y_axis = [nw[measure] for nw in networks]
        ax.scatter(
            x=n_edges,
            y=y_axis,
            color=cmap(norm(pop)),
            alpha=0.6,
            edgecolor="white",
            linewidth=0.5,
            zorder=2,
            clip_on=False,
        )

    if budget is not None:
        ax.axvline(
            budget,
            color="red",
            linestyle="--",
            linewidth=0.8,
            clip_on=False,
            label=f"Budget ({budget} edges)",
        )
        ax.legend(frameon=False, loc="best")

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    fig.colorbar(sm, ax=ax, fraction=0.046, pad=0.04).set_label("Generation")

    _set_limits(ax, "scatter")
    ax.set_xlabel("Number of edges")
    ax.set_ylabel(ylabel)
    ax.set_title(f"{title}: {ylabel} versus number of edges")
    ax.grid(False, alpha=0.2)
    ax.spines[["top", "right"]].set_visible(False)

    if save:
        name = f"scatter_{measure}"
        _save(fig, f"{output_path}pdf/", name, format="pdf")
        _save(fig, f"{output_path}svg/", name, format="svg")
        _save(fig, f"{output_path}png/", name, format="png")
    plt.show()
    plt.close(fig)


def tradeoff(
    result,
    budget,
    pareto=True,
    equal_fitness=True,
    save=False,
    title="",
    output_path="../results/plots/",
):
    gens = result["generations"]

    def _edge_key(nw):
        """
        Hashable identity of a network, its set of edges.
        """
        return frozenset(frozenset(e) for e in nw["graph"].edges)

    def _pareto_front(x, y):
        """
        A point is on the front only when its y beats every y seen so far.
        """
        x, y = np.asarray(x), np.asarray(y)
        order = np.lexsort((-y, -x))
        front, best_y = [], -np.inf
        for i in order:
            if y[i] > best_y:
                front.append(i)
                best_y = y[i]
        return front

    pop_ids = sorted(gens)

    # Build feasible/infeasible
    seen = set()
    feasible = []  # (generation, network)
    infeasible_x, infeasible_y = [], []
    for g in pop_ids:
        for nw in gens[g].values():
            key = _edge_key(nw)
            if key in seen:
                continue
            seen.add(key)
            if nw["graph"].number_of_edges() > budget:
                infeasible_x.append(nw["demand_coverage"])
                infeasible_y.append(nw["directness"])
            else:
                feasible.append((g, nw))

    fig, ax = plt.subplots(figsize=(8, 8))
    ax.set_box_aspect(1)
    cmap = mplcm["viridis"]
    norm = Normalize(vmin=pop_ids[0], vmax=pop_ids[-1])

    # All networks
    ax.scatter(
        infeasible_x,
        infeasible_y,
        color="lightgrey",
        alpha=0.6,
        edgecolor="white",
        linewidth=0.5,
        zorder=1,
        clip_on=False,
        label="Over budget",
    )
    x = [nw["demand_coverage"] for _, nw in feasible]
    y = [nw["directness"] for _, nw in feasible]
    first_gen = [g for g, _ in feasible]
    ax.scatter(
        x,
        y,
        c=first_gen,
        cmap=cmap,
        norm=norm,
        alpha=0.6,
        edgecolor="white",
        linewidth=0.5,
        zorder=2,
        clip_on=False,
    )

    front = _pareto_front(x, y)
    front.sort(key=lambda i: x[i])  # TODO: Fix sorting
    if pareto:
        fx = [x[i] for i in front]
        fy = [y[i] for i in front]
        ax.step(
            fx,
            fy,
            where="post",
            color="black",
            linestyle="--",
            linewidth=0.8,
            zorder=3,
            clip_on=False,
            label="Non-dominated solutions",
        )
        ax.scatter(
            fx,
            fy,
            c=[first_gen[i] for i in front],
            cmap=cmap,
            norm=norm,
            alpha=0.9,
            edgecolor="black",
            linewidth=1.0,
            zorder=4,
            clip_on=False,
        )

    demand_weight = result["demand_weight"]
    directness_weight = result["directness_weight"]
    if equal_fitness:
        # Iso-fitness line through the best feasible network
        score = demand_weight * np.array(x) + directness_weight * np.array(y)
        b = int(np.argmax(score))
        slope = -demand_weight / directness_weight if directness_weight else np.inf
        ax.axline(
            (x[b], y[b]),
            slope=slope,
            color="C3",
            lw=0.8,
            ls=":",
            zorder=3,
            clip_on=False,
            label=f"Equal fitness ({score[b]:.4f})",
        )
        ax.scatter(
            x[b],
            y[b],
            color="C3",
            edgecolor="black",
            linewidth=1.0,
            zorder=5,
            clip_on=False,
        )

    _set_limits(ax, "tradeoff")
    ax.legend(frameon=False, loc="best")
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    fig.colorbar(sm, ax=ax, fraction=0.046, pad=0.04).set_label(
        "Generation (first seen)"
    )
    ax.set_xlabel("Demand coverage")
    ax.set_ylabel("Directness")
    ax.set_title(
        f"{title}: Tradeoff between objectives"
        if title
        else "Tradeoff between objectives"
    )
    ax.grid(False, alpha=0.2)
    ax.spines[["top", "right"]].set_visible(False)
    if save:
        _save(fig, f"{output_path}pdf/", "tradeoff", format="pdf")
        _save(fig, f"{output_path}svg/", "tradeoff", format="svg")
        _save(fig, f"{output_path}png/", "tradeoff", format="png")
    plt.show()
    plt.close(fig)

    # Return front networks
    return [feasible[i] for i in front]


def progress(result, budget=None, save=False, output_path="../results/plots/"):
    gens = result["generations"]
    pop_ids = sorted(gens)
    panels = [
        ("fitness", lambda nw: nw["fitness"], "Fitness"),
        ("demand_coverage", lambda nw: nw["demand_coverage"], "Demand coverage"),
        ("directness", lambda nw: nw["directness"], "Directness"),
        ("edges", lambda nw: nw["graph"].number_of_edges(), "Number of edges"),
    ]

    fig, axes = plt.subplots(4, 1, figsize=(6, 6), sharex=True)
    for ax, (_, getter, label) in zip(axes.ravel(), panels):
        vals = [np.array([getter(nw) for nw in gens[i].values()]) for i in pop_ids]
        min = np.array([v.min() for v in vals])
        max = np.array([v.max() for v in vals])
        q1 = np.array([np.percentile(v, 25) for v in vals])
        med = np.array([np.median(v) for v in vals])
        q3 = np.array([np.percentile(v, 75) for v in vals])

        ax.fill_between(pop_ids, min, max, color="C0", alpha=0.12, label="Min-max")
        ax.fill_between(pop_ids, q1, q3, color="C0", alpha=0.3, label="IQR")
        ax.plot(pop_ids, med, color="C0", lw=1.5, label="Median")
        ax.plot(pop_ids, max, color="C1", lw=1.2, label="Max")
        if label == "Number of edges" and budget is not None:
            ax.axhline(budget, color="red", ls="--", lw=0.8, label="Budget")
        ax.set_ylabel(label)
        ax.grid(True, alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)

    axes[0].legend(frameon=False, loc="upper center", ncol=2)
    for ax in axes[1:]:
        ax.set_xlabel("Generation")
    fig.suptitle("Distribution of values across GA generations")

    if save:
        _save(fig, f"{output_path}pdf/", "progress", format="pdf")
        _save(fig, f"{output_path}svg/", "progress", format="svg")
        _save(fig, f"{output_path}png/", "progress", format="png")
    plt.show()
    plt.close(fig)


def metric_progress(
    result,
    budget=None,
    save=False,
    title="",
    output_path="../results/plots/",
):

    gens = result["generations"]
    budget = result["budget"] if budget is None else budget
    pop_ids = sorted(gens)

    n_edges = lambda nw: nw["graph"].number_of_edges()
    feasible = [
        [nw for nw in gens[i].values() if n_edges(nw) <= budget] for i in pop_ids
    ]

    # label, getter, colour, whether to draw IQR
    measures = [
        ("Fitness", lambda nw: nw["fitness"], "C0", False),
        ("Demand coverage", lambda nw: nw["demand_coverage"], "C1", False),
        ("Directness", lambda nw: nw["directness"], "C2", True),
        (
            "Demand coverage per edge × 100",
            lambda nw: 100 * nw["demand_coverage"] / max(n_edges(nw), 1),
            "C4",
            False,
        ),
    ]

    fig, ax = plt.subplots(figsize=(8, 8))
    ax.set_box_aspect(1)
    for label, getter, colour, show_iqr in measures:
        values = [[getter(nw) for nw in nws] for nws in feasible]
        med = np.array([np.median(v) if v else np.nan for v in values])
        ax.plot(pop_ids, med, color=colour, ls="-", lw=3.0, clip_on=False)
        if show_iqr:
            q75 = np.array([np.percentile(v, 75) if v else np.nan for v in values])
            q25 = np.array([np.percentile(v, 25) if v else np.nan for v in values])
            ax.plot(pop_ids, q75, color=colour, ls="--", lw=1.0, clip_on=False)
            ax.plot(pop_ids, q25, color=colour, ls=":", lw=1.0, clip_on=False)

        # ax.fill_between(
        #     pop_ids, med, best, color=colour, alpha=0.2, lw=0, clip_on=False
        # )
        # ax.plot(pop_ids, best, color=colour, ls=":", lw=1.2, clip_on=False)

    _set_limits(ax, "metric_progress")
    ax.set_xlabel("Generation")
    ax.set_title(title)
    ax.grid(False, alpha=0.2)
    ax.spines[["top", "right"]].set_visible(False)

    # Legend: colour = measure, line style = median/quartiles
    handles = [Line2D([0], [0], color=c, lw=2.4, label=l) for l, _, c, _ in measures]
    handles += [
        Line2D([0], [0], color="0.3", ls="-", lw=1.8, label="Median"),
        Line2D(
            [0], [0], color="0.3", ls="--", lw=1.0, label="75th percentile (directness)"
        ),
        Line2D(
            [0], [0], color="0.3", ls=":", lw=1.0, label="25th percentile (directness)"
        ),
    ]
    ax.legend(handles=handles, frameon=False, loc="best")

    if save:
        _save(fig, f"{output_path}pdf/", "metric_progress", format="pdf")
        _save(fig, f"{output_path}svg/", "metric_progress", format="svg")
        _save(fig, f"{output_path}png/", "metric_progress", format="png")
    plt.show()
    plt.close(fig)


# %% [markdown]
# ## Plot stuff

# %%
# %%
configs = {
    "a1": A1,
    "a2": A2,
    "a3": A3,
    "b1": B1,
    "b2": B2,
    "b3": B3,
    "b4": B4,
    "b5": B5,
    "b6": B6,
}


# %%
def get_metric(metric, config):
    return configs[config][metric]


# %%
for config in configs:
    budget = get_metric("budget", config)
    front_networks = tradeoff(  # TODO plot prefix
        config,
        budget,
        save=False,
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
    population(  # TODO plot prefix
        top_20,
        seed_points,
        grid,
        save=False,
        output_path=PLOT_PATH,
        filename=f"top20_{config}",
    )
    dem_w_str = str(get_metric("demand_weight", config)).replace(".", "")
    dir_w_str = str(get_metric("demand_weight", config)).replace(".", "")
    filename = f"top20_{config}"
    with open(f"{DATA_PATH}{filename}.json", "w") as json_file:
        json.dump(ga.pop_to_jsonable(best_networks), json_file, indent=4)
    best_gen, best_nw = sorted_fronts[0]  # (first generation seen, network dict)
    network(  # TODO plot prefix
        best_nw,
        seed_points,
        grid,
        save=False,
        original_gen=best_gen,
        title=config,
        output_path=PLOT_PATH,
        filename="best_network",
    )
