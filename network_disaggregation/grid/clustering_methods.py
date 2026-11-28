"""Topology-constrained feature clustering and admittance communities.

Ward operates on a Gram matrix accumulated from hourly features. This retains
all temporal observations without holding the complete multi-year matrix in RAM.
"""

# Method and data references
# - ward1963: Ward (1963), minimum-variance hierarchical grouping; Ward on the feature
#   Gram matrix.
# - clauset2004: Clauset, Newman and Moore (2004), greedy modularity (CNM) for the
#   admittance-weighted variant.
# - vonluxburg2007: von Luxburg (2007), normalised Laplacian and spectral clustering.
# - dorfler2010: Doerfler and Bullo (2010), network reduction and effective resistance;
#   DC effective reactance as electrical distance.
# - dorfler2013: Doerfler and Bullo (2013), Kron reduction of graphs; background of the
#   effective-reactance distance.
# - sanchez-garcia2014: Sanchez-Garcia et al. (2014), hierarchical spectral clustering
#   of power grids (related method).
# - frysztacki2022a: Frysztacki et al. (2022), benchmark of clustering methods for
#   RES-dominated planning models.
# Related work (not implemented here):
# - cotilla-sanchez2013: Cotilla-Sanchez et al. (2013), multi-attribute partitioning by
#   electrical distance.
# - baquedano-aguilar2023: Baquedano-Aguilar et al. (2023), reduced-order static grid
#   models by spectral clustering.
# - stromer2021: Stroemer (2021), graph clustering algorithms in European power grids.

from __future__ import annotations

import networkx as nx
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import splu
from sklearn.cluster import AgglomerativeClustering


def centered_gram(gram: np.ndarray) -> np.ndarray:
    """Remove the common feature mean without changing pairwise distances."""
    matrix = np.asarray(gram, dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("Gram matrix must be square")
    if not np.isfinite(matrix).all():
        raise ValueError("Gram matrix contains non-finite values")
    matrix = (matrix + matrix.T) / 2
    return matrix - matrix.mean(axis=0)[None, :] - matrix.mean(axis=1)[:, None] + matrix.mean()


def normalized_gram(gram: np.ndarray) -> np.ndarray:
    """Scale a feature block to unit mean variance for hybrid weighting."""
    matrix = centered_gram(gram)
    scale = float(np.trace(matrix)) / max(1, len(matrix))
    if scale < -1e-10:
        raise ValueError("Negative feature variance")
    return matrix / scale if scale > 1e-14 else np.zeros_like(matrix)


def gram_embedding(gram: np.ndarray) -> np.ndarray:
    """Recover Euclidean coordinates, dropping only numerical zero modes."""
    matrix = centered_gram(gram)
    values, vectors = np.linalg.eigh(matrix)
    tolerance = max(1.0, float(np.max(np.abs(values), initial=0))) * 1e-9
    if np.min(values, initial=0) < -tolerance:
        raise ValueError("Ward requires a positive-semidefinite feature Gram matrix")
    keep = values > tolerance
    if not keep.any():
        return np.zeros((len(matrix), 1))
    return vectors[:, keep] * np.sqrt(values[keep])[None, :]


def ward_labels(gram: np.ndarray, connectivity: sparse.spmatrix, n_clusters: int) -> np.ndarray:
    """Minimise within-cluster variance with merges restricted to AC neighbours."""
    n = len(gram)
    if not 1 <= n_clusters <= n:
        raise ValueError("Invalid Ward cluster count")
    graph = sparse.csr_matrix(connectivity)
    if graph.shape != (n, n):
        raise ValueError("Connectivity and features must have the same nodes")
    if connected_components(graph, directed=False, return_labels=False) != 1:
        raise ValueError("Ward must be run separately on connected components")
    if n_clusters == n:
        return np.arange(n)
    return AgglomerativeClustering(
        n_clusters=n_clusters,
        linkage="ward",
        connectivity=graph,
    ).fit_predict(gram_embedding(gram))


def hybrid_gram(res_gram: np.ndarray, electrical_gram: np.ndarray, electrical_weight: float) -> np.ndarray:
    """Combine equally normalised RES and electrical feature geometries."""
    if not np.isfinite(electrical_weight) or not 0 <= electrical_weight <= 1:
        raise ValueError("hybrid_electrical_weight must be in [0, 1]")
    if np.shape(res_gram) != np.shape(electrical_gram):
        raise ValueError("Hybrid feature blocks have different nodes")
    return (1 - electrical_weight) * normalized_gram(res_gram) + electrical_weight * normalized_gram(electrical_gram)


def feature_affinity(gram: np.ndarray, connectivity: sparse.spmatrix, *, tau_scale: float = 1.0) -> sparse.csr_matrix:
    """Exponential squared-feature-distance kernel on physical AC edges only.

    Effective reactance is already a squared Euclidean distance in the
    electrical Gram geometry; it must not be squared again. A positive floor
    keeps the topology connected when the exponential would underflow.
    """
    if not np.isfinite(tau_scale) or tau_scale <= 0:
        raise ValueError("spectral_tau_scale must be finite and positive")
    matrix = normalized_gram(gram)
    n = len(matrix)
    graph = sparse.csr_matrix(connectivity, dtype=float)
    if graph.shape != (n, n):
        raise ValueError("Connectivity and features must have the same nodes")
    if not np.isfinite(graph.data).all() or np.any(graph.data < 0):
        raise ValueError("Connectivity must be finite and nonnegative")
    graph = graph.maximum(graph.T)
    graph.setdiag(0)
    graph.eliminate_zeros()
    if n == 0 or connected_components(graph, directed=False, return_labels=False) != 1:
        raise ValueError("Feature spectral clustering must be run separately on connected components")
    edges = sparse.triu(graph, k=1).tocoo()
    diagonal = np.diag(matrix)
    distances = diagonal[edges.row] + diagonal[edges.col] - 2 * matrix[edges.row, edges.col]
    if np.any(distances < -1e-9):
        raise ValueError("Feature Gram matrix yields negative squared distances")
    distances = np.maximum(distances, 0.0)
    positive = distances[distances > 1e-12]
    scale = float(np.median(positive)) if len(positive) else 1.0
    with np.errstate(over="ignore", under="ignore"):
        weights = np.exp(-np.minimum((distances / scale) / tau_scale, -np.log(1e-12)))
    return sparse.coo_matrix(
        (np.r_[weights, weights], (np.r_[edges.row, edges.col], np.r_[edges.col, edges.row])), shape=(n, n)
    ).tocsr()


def connected_spectral_partition(labels: np.ndarray, affinity: sparse.spmatrix, n_clusters: int) -> np.ndarray:
    """Repair spectral labels while preserving the exact allocated node budget.

    Split disconnected pieces, then merge adjacent pieces with the smallest
    change of normalized cut. This is a deterministic feasibility repair, not
    a globally optimal connected normalized-cut solver.
    """
    labels = np.asarray(labels)
    graph = sparse.csr_matrix(affinity)
    n = graph.shape[0]
    if labels.shape != (n,) or len(np.unique(labels)) != n_clusters:
        raise ValueError("Spectral labels must contain the allocated number of clusters")
    if connected_components(graph, directed=False, return_labels=False) != 1:
        raise ValueError("Spectral partition repair requires a connected affinity graph")
    pieces = []
    for label in np.unique(labels):
        positions = np.flatnonzero(labels == label)
        count, local = connected_components(graph[positions][:, positions], directed=False)
        pieces.extend(positions[local == component] for component in range(count))
    pieces.sort(key=lambda members: int(members[0]))
    if len(pieces) == n_clusters:
        result = np.empty(n, dtype=int)
        for label, members in enumerate(pieces):
            result[members] = label
        return result

    membership = np.empty(n, dtype=int)
    degree = np.asarray(graph.sum(axis=1)).ravel()
    quotient = nx.Graph()
    for label, members in enumerate(pieces):
        membership[members] = label
        quotient.add_node(label, members=members.tolist(), volume=float(degree[members].sum()))
    edges = sparse.triu(graph, k=1).tocoo()
    for i, j, weight in zip(edges.row, edges.col, edges.data):
        a, b = int(membership[i]), int(membership[j])
        if a != b:
            quotient.add_edge(a, b, weight=float(weight) + quotient.get_edge_data(a, b, {}).get("weight", 0.0))
    for a in quotient:
        quotient.nodes[a]["cut"] = sum(edge["weight"] for edge in quotient[a].values())

    def merge_cost(edge):
        a, b = sorted(edge)
        left, right = quotient.nodes[a], quotient.nodes[b]
        cut = left["cut"] + right["cut"] - 2 * quotient[a][b]["weight"]
        delta = cut / (left["volume"] + right["volume"])
        delta -= left["cut"] / left["volume"] + right["cut"] / right["volume"]
        return delta, a, b

    while len(quotient) > n_clusters:
        _, a, b = min(map(merge_cost, quotient.edges))
        left, right = quotient.nodes[a], quotient.nodes[b]
        left["cut"] += right["cut"] - 2 * quotient[a][b]["weight"]
        left["volume"] += right["volume"]
        left["members"].extend(right["members"])
        for neighbor, edge in list(quotient[b].items()):
            if neighbor != a:
                weight = edge["weight"] + quotient.get_edge_data(a, neighbor, {}).get("weight", 0.0)
                quotient.add_edge(a, neighbor, weight=weight)
        quotient.remove_node(b)
    result = np.empty(n, dtype=int)
    for label, a in enumerate(sorted(quotient)):
        result[quotient.nodes[a]["members"]] = label
    return result


def electrical_feature_gram(
    all_bus_ids: list[str],
    lines: pd.DataFrame,
    selected_bus_ids: list[str],
) -> np.ndarray:
    """Effective-reactance geometry including paths outside the selected group.

    A grounded sparse Laplacian is solved in blocks. Centering its selected
    inverse block gives the same pair distances as the full pseudoinverse.
    """
    ids = pd.Index(all_bus_ids).astype(str)
    selected = pd.Index(selected_bus_ids).astype(str)
    if not len(ids) or not len(selected) or not ids.is_unique or not selected.is_unique or not selected.isin(ids).all():
        raise ValueError("Electrical feature IDs must be unique and present in the network")
    edges = lines.loc[lines.bus0.astype(str).isin(ids) & lines.bus1.astype(str).isin(ids)].copy()
    x = pd.to_numeric(edges["x"], errors="coerce").abs().to_numpy()
    circuits = pd.to_numeric(edges.get("circuits", pd.Series(1.0, index=edges.index)), errors="coerce").to_numpy()
    if np.any(~np.isfinite(x) | (x <= 0) | ~np.isfinite(circuits) | (circuits <= 0)):
        raise ValueError("Effective reactance requires finite positive reactances and circuit counts")
    u, v = ids.get_indexer(edges.bus0.astype(str)), ids.get_indexer(edges.bus1.astype(str))
    # Xiong exports the impedance of the whole parallel bundle.
    weights = 1.0 / x
    adjacency = sparse.coo_matrix(
        (np.r_[weights, weights], (np.r_[u, v], np.r_[v, u])), shape=(len(ids), len(ids))
    ).tocsr()
    _, components = connected_components(adjacency, directed=False)
    selected_positions = ids.get_indexer(selected)
    if len(np.unique(components[selected_positions])) != 1:
        raise ValueError("Electrical feature group crosses disconnected AC components")
    positions = np.flatnonzero(components == components[selected_positions[0]])
    local_ids = ids[positions]
    local_selection = local_ids.get_indexer(selected)
    adjacency = adjacency[positions][:, positions]
    laplacian = sparse.diags(np.asarray(adjacency.sum(axis=1)).ravel()) - adjacency
    result = np.zeros((len(selected), len(selected)))
    if len(positions) <= 1:
        return result
    solver = splu(laplacian[:-1, :-1].tocsc())
    active = np.flatnonzero(local_selection < len(positions) - 1)
    for start in range(0, len(active), 64):
        columns = active[start : start + 64]
        rhs = np.zeros((len(positions) - 1, len(columns)))
        rhs[local_selection[columns], np.arange(len(columns))] = 1
        solutions = solver.solve(rhs)
        result[np.ix_(active, columns)] = solutions[local_selection[active]]
    return centered_gram(result)


def cnm_admittance_labels(bus_ids: list[str], lines: pd.DataFrame, n_clusters: int) -> np.ndarray:
    ids = list(map(str, bus_ids))
    if len(set(ids)) != len(ids) or not 1 <= n_clusters <= len(ids):
        raise ValueError("Invalid CNM nodes or cluster count")
    graph = nx.Graph()
    graph.add_nodes_from(ids)
    for row in lines.itertuples(index=False):
        u, v = str(row.bus0), str(row.bus1)
        if u not in graph or v not in graph or u == v:
            continue
        impedance = np.hypot(float(row.r), float(row.x))
        circuits = float(getattr(row, "circuits", 1))
        if not np.isfinite(impedance) or impedance <= 0 or not np.isfinite(circuits) or circuits <= 0:
            raise ValueError("CNM requires finite, nonzero impedance and positive circuits")
        weight = 1.0 / impedance
        graph.add_edge(u, v, weight=weight + graph.get_edge_data(u, v, {}).get("weight", 0.0))
    if not nx.is_connected(graph):
        raise ValueError("CNM must be run separately on connected components")
    if n_clusters == len(ids):
        return np.arange(len(ids))
    communities = nx.community.greedy_modularity_communities(
        graph,
        weight="weight",
        resolution=1,
        cutoff=n_clusters,
        best_n=n_clusters,
    )
    if any(not nx.is_connected(graph.subgraph(group)) for group in communities):
        raise ValueError("CNM produced a disconnected community")
    mapping = {bus: i for i, group in enumerate(sorted(communities, key=lambda group: min(group))) for bus in group}
    return np.array([mapping[bus] for bus in ids], dtype=int)
