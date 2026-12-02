"""
Phase 3: Leak-Free Patient Similarity Graph Construction (Transductive & Inductive).
Supports symmetrized kNN, mutual kNN, epsilon-radius, and Gaussian kernel graphs,
plus structural and training-only homophily/assortativity diagnostics.
"""

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.sparse.csgraph import connected_components
from scipy.sparse import csr_matrix


def compute_pairwise_distances(X_a, X_b, metric="euclidean"):
    """Compute pairwise distances between X_a and X_b."""
    if metric == "euclidean":
        return cdist(X_a, X_b, metric="euclidean")
    elif metric == "cosine":
        # Cosine distance in [0, 2]
        d = cdist(X_a, X_b, metric="cosine")
        return np.nan_to_num(d, nan=1.0)
    else:
        raise ValueError(f"Unsupported metric: {metric}")


def build_patient_graph(
    X_scaled,
    train_idx,
    graph_type="knn_sym",
    k=5,
    metric="euclidean",
    epsilon_quantile=0.15,
):
    """
    Construct adjacency matrix A (N x N) from scaled features X_scaled.
    Crucially, any bandwidth (sigma) or radius threshold (epsilon) is estimated
    STRICTLY from training node pairs (train_idx) to prevent data leakage.

    Parameters
    ----------
    X_scaled : np.ndarray of shape (N, F)
        Node features (already scaled using training set statistics only).
    train_idx : np.ndarray
        Indices of training nodes used to fit distance thresholds/bandwidths.
    graph_type : str
        One of {'knn_sym', 'mutual_knn', 'epsilon_radius', 'gaussian_kernel'}.
    k : int
        Number of nearest neighbors for kNN / mutual_knn / gaussian_kernel.
    metric : str
        'euclidean' or 'cosine'.
    epsilon_quantile : float
        Quantile of training pairwise distances for 'epsilon_radius'.

    Returns
    -------
    adj : np.ndarray of shape (N, N), float32
        Symmetric adjacency matrix (without self-loops; GNN layers add self-loops as needed).
    meta : dict
        Hyperparameters and training-derived thresholds (sigma, epsilon).
    """
    N = X_scaled.shape[0]
    dist_full = compute_pairwise_distances(X_scaled, X_scaled, metric=metric)
    np.fill_diagonal(dist_full, np.inf)

    # Extract strictly upper-triangular training-to-training distances
    dist_train = dist_full[np.ix_(train_idx, train_idx)]
    iu = np.triu_indices(len(train_idx), k=1)
    train_pair_dists = dist_train[iu]
    train_pair_dists = train_pair_dists[np.isfinite(train_pair_dists)]

    sigma = float(np.median(train_pair_dists)) if len(train_pair_dists) > 0 else 1.0
    if sigma <= 1e-8:
        sigma = 1.0
    eps_thresh = float(np.quantile(train_pair_dists, epsilon_quantile)) if len(train_pair_dists) > 0 else 1.0

    adj = np.zeros((N, N), dtype=np.float32)
    k_eff = min(k, N - 1)

    if graph_type in ("knn_sym", "mutual_knn"):
        # Directed kNN matrix
        knn_dir = np.zeros((N, N), dtype=np.float32)
        nn_indices = np.argsort(dist_full, axis=1)[:, :k_eff]
        rows = np.repeat(np.arange(N), k_eff)
        cols = nn_indices.flatten()
        knn_dir[rows, cols] = 1.0

        if graph_type == "knn_sym":
            adj = np.maximum(knn_dir, knn_dir.T)
        else:  # mutual_knn
            adj = np.minimum(knn_dir, knn_dir.T)

    elif graph_type == "epsilon_radius":
        adj = (dist_full <= eps_thresh).astype(np.float32)
        np.fill_diagonal(adj, 0.0)

    elif graph_type == "gaussian_kernel":
        knn_dir = np.zeros((N, N), dtype=np.float32)
        nn_indices = np.argsort(dist_full, axis=1)[:, :k_eff]
        rows = np.repeat(np.arange(N), k_eff)
        cols = nn_indices.flatten()
        knn_dir[rows, cols] = 1.0
        mask = np.maximum(knn_dir, knn_dir.T)
        weights = np.exp(-(dist_full ** 2) / (2.0 * (sigma ** 2))).astype(np.float32)
        np.fill_diagonal(weights, 0.0)
        adj = mask * weights

    else:
        raise ValueError(f"Unknown graph_type: {graph_type}")

    np.fill_diagonal(adj, 0.0)
    return adj, {"sigma": sigma, "epsilon_threshold": eps_thresh, "k": k_eff, "metric": metric, "graph_type": graph_type}


def compute_graph_diagnostics(adj, y, train_idx):
    """
    Compute structural statistics on the full graph and label homophily/assortativity
    STRICTLY on training nodes (train_idx) to avoid any test-label inspection.
    """
    N = adj.shape[0]
    bin_adj = (adj > 0).astype(np.float32)
    degrees = bin_adj.sum(axis=1)

    n_components, _ = connected_components(csr_matrix(bin_adj), directed=False)
    n_isolated = int(np.sum(degrees == 0))

    # Training-only subgraph for homophily & assortativity
    train_idx = np.asarray(train_idx)
    y_train = y[train_idx]
    adj_train = bin_adj[np.ix_(train_idx, train_idx)]
    iu = np.triu_indices(len(train_idx), k=1)
    edge_mask = adj_train[iu] > 0
    n_train_edges = int(np.sum(edge_mask))

    # Expected null edge homophily under training class proportions
    p1 = float(np.mean(y_train == 1))
    p0 = 1.0 - p1
    null_homophily = p1 ** 2 + p0 ** 2

    if n_train_edges > 0:
        u_labels = y_train[iu[0][edge_mask]]
        v_labels = y_train[iu[1][edge_mask]]
        edge_homophily = float(np.mean(u_labels == v_labels))

        # Newman's label assortativity on undirected training edges
        # Represent undirected edges as both (u,v) and (v,u)
        s = np.concatenate([u_labels, v_labels]).astype(float)
        t = np.concatenate([v_labels, u_labels]).astype(float)
        if np.std(s) > 1e-8 and np.std(t) > 1e-8:
            assortativity = float(np.corrcoef(s, t)[0, 1])
        else:
            assortativity = 0.0
    else:
        edge_homophily = np.nan
        assortativity = 0.0

    # Node homophily on training nodes
    node_homs = []
    for idx_i, u in enumerate(train_idx):
        nbrs = np.where(adj_train[idx_i] > 0)[0]
        if len(nbrs) > 0:
            node_homs.append(float(np.mean(y_train[nbrs] == y_train[idx_i])))
    node_homophily = float(np.mean(node_homs)) if len(node_homs) > 0 else np.nan

    # Excess homophily above random class-imbalance baseline
    excess_homophily = (edge_homophily - null_homophily) if not np.isnan(edge_homophily) else np.nan

    return {
        "n_nodes": int(N),
        "n_edges_undirected": int(bin_adj.sum() // 2),
        "n_train_edges": n_train_edges,
        "deg_mean": float(np.mean(degrees)),
        "deg_std": float(np.std(degrees)),
        "deg_min": float(np.min(degrees)),
        "deg_median": float(np.median(degrees)),
        "deg_max": float(np.max(degrees)),
        "n_connected_components": int(n_components),
        "n_isolated_nodes": n_isolated,
        "isolated_fraction": float(n_isolated / N),
        "train_edge_homophily": edge_homophily,
        "train_null_homophily": float(null_homophily),
        "train_excess_homophily": excess_homophily,
        "train_node_homophily": node_homophily,
        "train_label_assortativity": assortativity,
    }
