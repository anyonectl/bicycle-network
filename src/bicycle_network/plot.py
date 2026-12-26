from math import ceil
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
import numpy as np
from matplotlib import pyplot as plt
from matplotlib import colormaps as mplcm
from matplotlib.colors import Normalize
from geopandas import GeoDataFrame as gdf
from shapely import LineString
from datetime import datetime as dt
import networkx as nx


def current_time() -> str:
    year = str(dt.now().year)[2:]
    month = dt.now().month
    date = dt.now().day
    hour = dt.now().hour
    min = dt.now().minute
    return f"{year}{month}{date}{hour}{min}"


def _save(fig, output_path, name):
    fig.savefig(
        f"{output_path}{name}_{current_time()}.png", dpi=300, bbox_inches="tight"
    )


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
    n_cols = 4
    n_rows = ceil(n_pop / n_cols)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 5 * n_rows))
    axes = np.array(axes).ravel() if n_pop > 1 else np.array([axes])
    cmap = mplcm.get_cmap("tab10")
    id_to_centroid = seed_points.set_index("id")["geometry"].to_dict()
    xmin, ymin, xmax, ymax = grid.total_bounds

    for i, (nw_id, nw) in enumerate(pop.items()):
        ax = axes[i]
        fitness = nw["fitness"]
        path_ids = list(nw["paths"].keys())
        colors = cmap(np.linspace(0, 1, len(path_ids)))
        grid.boundary.plot(ax=ax, color="grey", lw=1)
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
        ax.set_title(f"Network {nw_id}, fitness: {fitness:.4f} %")
        ax.set_axis_off()

    for ax in axes[n_pop:]:
        ax.set_axis_off()

    fig.suptitle("Start population", fontsize=16)
    plt.tight_layout()
    if save:
        plt.savefig(
            f"{output_path}{filename}_{current_time()}.png",
            dpi=300,
            bbox_inches="tight",
        )
    plt.show()
    plt.close()


def _draw_network(ax, graph, seed_points: gdf, grid: gdf) -> None:
    """
    Draws one network on the given axis, one colour per connected component.
    """
    xmin, ymin, xmax, ymax = grid.total_bounds
    grid.boundary.plot(ax=ax, color="grey", lw=1)
    seed_points["geometry"].plot(ax=ax, color="black", markersize=1)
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
                LineCollection(segments, colors=[color], linewidths=5, alpha=0.5)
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
    output_path="../results/plots/",
    filename="network",
):
    fig, ax = plt.subplots(1, 1, figsize=(8, 8))
    _draw_network(ax, nw["graph"], seed_points, grid)
    ax.set_title(
        f"Network: {nw['fitness']:.4f} fitness, "
        f"{nw['graph'].number_of_edges()} edges"
    )

    if original_gen is None:
        ax.set_title(
            f"{nw['graph'].number_of_edges()} edges, {nw['fitness']:.3f} fitness\n"
            f"Demand {nw['demand_coverage']:.3f}, "
            f"Directness {nw['directness']:.3f}"
        )
    else:
        ax.set_title(
            f"From gen {original_gen}, {nw['graph'].number_of_edges()} edges, {nw['fitness']:.3f} fitness\n"
            f"Demand {nw['demand_coverage']:.3f}, "
            f"Directness {nw['directness']:.3f}"
        )

    plt.tight_layout()
    if save:
        plt.savefig(
            f"{output_path}{filename}_{current_time()}.png",
            dpi=300,
            bbox_inches="tight",
        )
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
        gen_str = f"gen{gen}"
        plt.savefig(
            f"{output_path}{filename}_{gen_str}_{current_time()}.png",
            dpi=300,
            bbox_inches="tight",
        )
    plt.show()
    plt.close()


def scatter(
    result,
    measure="fitness",
    budget=None,
    save=False,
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
    fig, ax = plt.subplots(figsize=(8, 7))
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
        )

    if budget is not None:
        ax.axvline(
            budget,
            color="red",
            linestyle="--",
            linewidth=0.8,
            label=f"Budget ({budget} edges)",
        )
        ax.legend(frameon=False, loc="best")

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    fig.colorbar(sm, ax=ax, pad=0.02).set_label("Generation")

    ax.set_xlim(0, 450)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Number of edges")
    ax.set_ylabel(ylabel)
    ax.set_title("Network performance by generation")
    ax.grid(True, alpha=0.2)
    ax.spines[["top", "right"]].set_visible(False)
    ax.text(
        0.98,
        0.02,
        f"Demand weight: {result["demand_weight"]}\nDirectness weight: {result["directness_weight"]}",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=plt.rcParams["legend.fontsize"],
    )
    fig.tight_layout()

    if save:
        fig.savefig(
            f"{output_path}scatter_{measure}_{current_time()}.png",
            dpi=300,
            bbox_inches="tight",
        )
    plt.show()
    plt.close(fig)


def tradeoff(
    result,
    budget,
    pareto=True,
    equal_fitness=True,
    save=False,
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

    fig, ax = plt.subplots(figsize=(8, 7))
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
            label="Pareto front",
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
            label=f"Equal fitness ({score[b]:.3f})",
        )
        ax.scatter(
            x[b],
            y[b],
            color="C3",
            edgecolor="black",
            linewidth=1.0,
            zorder=5,
        )

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend(frameon=False, loc="best")
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    fig.colorbar(sm, ax=ax, pad=0.02).set_label("Generation (first seen)")
    ax.set_xlabel("Demand coverage")
    ax.set_ylabel("Directness")
    ax.set_title("Tradeoff between objectives")
    ax.grid(True, alpha=0.2)
    ax.spines[["top", "right"]].set_visible(False)
    ax.text(
        0.98,
        0.02,
        f"Demand weight: {demand_weight}\nDirectness weight: {directness_weight}",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=plt.rcParams["legend.fontsize"],
    )
    fig.tight_layout()
    if save:
        _save(fig, output_path, "tradeoff")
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

    fig, axes = plt.subplots(4, 1, figsize=(8, 12), sharex=True)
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
    fig.tight_layout()

    if save:
        _save(fig, output_path, "progress")
    plt.show()
    plt.close(fig)


def metric_progress(
    result,
    budget=None,
    x_max=500,
    save=False,
    output_path="../results/plots/",
):
    """
    The best line for directness only considers networks with more edges than half the budget.
    """
    gens = result["generations"]
    budget = result["budget"] if budget is None else budget
    pop_ids = sorted(gens)

    n_edges = lambda nw: nw["graph"].number_of_edges()
    feasible = [
        [nw for nw in gens[i].values() if n_edges(nw) <= budget] for i in pop_ids
    ]

    # label, getter, colour, best line filter
    measures = [
        ("Fitness", lambda nw: nw["fitness"], "C0", None),
        ("Demand coverage", lambda nw: nw["demand_coverage"], "C1", None),
        (
            "Directness (best: > ½ budget edges)",
            lambda nw: nw["directness"],
            "C2",
            lambda nw: n_edges(nw) > budget / 2,
        ),
        (
            "Demand coverage per edge × 100",
            lambda nw: 100 * nw["demand_coverage"] / max(n_edges(nw), 1),
            "C4",
            None,
        ),
    ]

    fig, ax = plt.subplots(figsize=(6.5, 6.5))
    for label, getter, colour, best_filter in measures:
        best, med = [], []
        for nws in feasible:
            if not nws:  # no feasible network -> gap
                best.append(np.nan)
                med.append(np.nan)
                continue
            med.append(np.median([getter(nw) for nw in nws]))
            best_pool = (
                nws if best_filter is None else [nw for nw in nws if best_filter(nw)]
            )
            best.append(max(getter(nw) for nw in best_pool) if best_pool else np.nan)
        best, med = np.array(best), np.array(med)

        ax.fill_between(pop_ids, med, best, color=colour, alpha=0.2, lw=0)
        ax.plot(pop_ids, best, color=colour, ls=":", lw=1.2)
        ax.plot(pop_ids, med, color=colour, ls="-", lw=1.4)

    ax.set_xlim(0, x_max)
    ax.set_ylim(bottom=0)
    ax.set_box_aspect(1)
    ax.set_xlabel("Generation")
    ax.set_ylabel("Value")
    ax.set_title("GA progress for metrics (only networks within budget)")
    ax.grid(True, alpha=0.2)
    ax.spines[["top", "right"]].set_visible(False)

    # Legend: colour = measure, line style = best / median
    handles = [Line2D([0], [0], color=c, lw=2.4, label=l) for l, _, c, _ in measures]
    handles += [
        Line2D([0], [0], color="0.3", ls=":", lw=1.2, label="Best"),
        Line2D([0], [0], color="0.3", ls="-", lw=1.4, label="Median"),
    ]
    ax.legend(handles=handles, frameon=False, loc="best")
    fig.tight_layout()

    if save:
        _save(fig, output_path, "metric_progress")
    plt.show()
    plt.close(fig)
