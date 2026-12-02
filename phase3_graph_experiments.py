"""
Phase 2 & Phase 3: Feature Scenarios (A-D) and Leak-Free Graph Construction Benchmark.
Evaluates all graph families (symmetrized kNN, mutual kNN, epsilon-radius, Gaussian kernel)
across k in {3,5,7,10,15}, metrics in {euclidean, cosine}, and epsilon quantiles in {0.10, 0.15, 0.20}
under both Transductive and Inductive protocols across 5x10 Repeated Stratified CV folds.
"""

import os
os.environ["MPLCONFIGDIR"] = "/tmp/mpl_cache"
os.makedirs("/tmp/mpl_cache", exist_ok=True)

import warnings
import numpy as np
import pandas as pd
import yaml
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.preprocessing import StandardScaler

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from src.graph_builder import build_patient_graph, compute_graph_diagnostics

warnings.filterwarnings("ignore")

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 8.5,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})


def run_phase3_graph_benchmark(config_path="configs/benchmark_config.yaml"):
    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)

    df = pd.read_csv(cfg["project"]["data_path"])
    y = df["renal"].values
    scenarios = cfg["scenarios"]
    results_dir = cfg["project"]["results_dir"]
    figures_dir = cfg["project"]["figures_dir"]
    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(figures_dir, exist_ok=True)

    rskf = RepeatedStratifiedKFold(
        n_splits=cfg["project"]["n_folds"],
        n_repeats=cfg["project"]["n_repeats"],
        random_state=cfg["project"]["seed"],
    )

    k_values = cfg["graph_construction"]["k_values"]
    metrics = cfg["graph_construction"]["metrics"]
    eps_quantiles = cfg["graph_construction"]["epsilon_quantiles"]

    # Build list of all 36 graph configurations
    graph_configs = []
    for gtype in ["knn_sym", "mutual_knn", "gaussian_kernel"]:
        for metric in metrics:
            for k in k_values:
                graph_configs.append({
                    "graph_id": f"{gtype}_{metric}_k{k}",
                    "graph_type": gtype,
                    "metric": metric,
                    "param_name": f"k={k}",
                    "k": k,
                    "epsilon_quantile": 0.15,
                })
    for metric in metrics:
        for q in eps_quantiles:
            graph_configs.append({
                "graph_id": f"epsilon_radius_{metric}_q{int(q*100)}",
                "graph_type": "epsilon_radius",
                "metric": metric,
                "param_name": f"q={q:.2f}",
                "k": 5,
                "epsilon_quantile": q,
            })

    records = []
    splits = list(rskf.split(df, y))

    for scen_key, scen_info in scenarios.items():
        feat_cols = scen_info["features"]
        X_raw = df[feat_cols].values

        for fold_idx, (train_idx, test_idx) in enumerate(splits):
            # Fit StandardScaler strictly on training fold
            scaler = StandardScaler().fit(X_raw[train_idx])
            X_all_scaled = scaler.transform(X_raw)
            X_train_scaled = X_all_scaled[train_idx]
            y_train = y[train_idx]

            for gcfg in graph_configs:
                # 1. Transductive graph: all 100 nodes present (labels of test nodes masked)
                adj_trans, meta_trans = build_patient_graph(
                    X_all_scaled,
                    train_idx=train_idx,
                    graph_type=gcfg["graph_type"],
                    k=gcfg["k"],
                    metric=gcfg["metric"],
                    epsilon_quantile=gcfg["epsilon_quantile"],
                )
                diag_trans = compute_graph_diagnostics(adj_trans, y, train_idx=train_idx)
                diag_trans.update({
                    "scenario": scen_key,
                    "n_features": len(feat_cols),
                    "protocol": "transductive",
                    "fold": fold_idx,
                    "graph_id": gcfg["graph_id"],
                    "graph_type": gcfg["graph_type"],
                    "metric": gcfg["metric"],
                    "param": gcfg["param_name"],
                    "k": gcfg["k"],
                    "epsilon_quantile": gcfg["epsilon_quantile"],
                    "sigma_train": meta_trans["sigma"],
                    "eps_thresh_train": meta_trans["epsilon_threshold"],
                })
                records.append(diag_trans)

                # 2. Inductive training graph: built strictly on the 90 training nodes
                adj_ind, meta_ind = build_patient_graph(
                    X_train_scaled,
                    train_idx=np.arange(len(train_idx)),
                    graph_type=gcfg["graph_type"],
                    k=gcfg["k"],
                    metric=gcfg["metric"],
                    epsilon_quantile=gcfg["epsilon_quantile"],
                )
                diag_ind = compute_graph_diagnostics(adj_ind, y_train, train_idx=np.arange(len(train_idx)))
                diag_ind.update({
                    "scenario": scen_key,
                    "n_features": len(feat_cols),
                    "protocol": "inductive",
                    "fold": fold_idx,
                    "graph_id": gcfg["graph_id"],
                    "graph_type": gcfg["graph_type"],
                    "metric": gcfg["metric"],
                    "param": gcfg["param_name"],
                    "k": gcfg["k"],
                    "epsilon_quantile": gcfg["epsilon_quantile"],
                    "sigma_train": meta_ind["sigma"],
                    "eps_thresh_train": meta_ind["epsilon_threshold"],
                })
                records.append(diag_ind)

    raw_df = pd.DataFrame(records)
    raw_df.to_csv(os.path.join(results_dir, "phase3_graph_stats_raw.csv"), index=False)

    # Aggregate mean and std across the 50 CV folds
    agg_cols = [
        "n_edges_undirected", "deg_mean", "deg_std", "deg_min", "deg_max",
        "n_connected_components", "n_isolated_nodes", "isolated_fraction",
        "train_edge_homophily", "train_null_homophily", "train_excess_homophily",
        "train_node_homophily", "train_label_assortativity"
    ]
    summary_df = (
        raw_df.groupby(["scenario", "protocol", "graph_id", "graph_type", "metric", "param", "k", "epsilon_quantile"], as_index=False)[agg_cols]
        .agg(["mean", "std"])
    )
    summary_df.columns = [
        f"{c[0]}_{c[1]}" if c[1] else c[0] for c in summary_df.columns.to_flat_index()
    ]
    summary_df.to_csv(os.path.join(results_dir, "phase3_graph_stats_summary.csv"), index=False)

    # Generate Figure 4: Graph Construction Homophily, Assortativity, and Connectivity across Scenarios A-D
    trans_sum = summary_df[summary_df["protocol"] == "transductive"].copy()
    scen_labels = {
        "A_all_features": "A: All Features (9D)",
        "B_breath_only": "B: Breath Only (3D)",
        "C_breath_vitals": "C: Breath + Vitals (7D)",
        "D_serum_only": "D: Serum Creat+Urea (2D)",
    }
    trans_sum["Scenario_Label"] = trans_sum["scenario"].map(scen_labels)

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5))

    # Panel (a): Training Edge Homophily vs k for kNN_sym across Scenarios A-D (Euclidean vs Cosine)
    ax = axes[0, 0]
    sub_knn = trans_sum[trans_sum["graph_type"] == "knn_sym"]
    palette_scen = {
        "A: All Features (9D)": "#1f77b4",
        "B: Breath Only (3D)": "#ff7f0e",
        "C: Breath + Vitals (7D)": "#2ca02c",
        "D: Serum Creat+Urea (2D)": "#d62728",
    }
    for (s_lbl, met), grp in sub_knn.groupby(["Scenario_Label", "metric"]):
        ls = "-" if met == "euclidean" else "--"
        mk = "o" if met == "euclidean" else "s"
        grp_sorted = grp.sort_values("k")
        ax.errorbar(
            grp_sorted["k"],
            grp_sorted["train_edge_homophily_mean"],
            yerr=grp_sorted["train_edge_homophily_std"],
            label=f"{s_lbl} ({met[:3]})",
            color=palette_scen[s_lbl],
            linestyle=ls,
            marker=mk,
            markersize=5,
            capsize=2,
            linewidth=1.5,
            alpha=0.88,
        )
    ax.axhline(0.7888, color="black", linestyle=":", linewidth=1.2, label="Random Null Homophily (0.789)")
    ax.set_xlabel("Number of Neighbors k")
    ax.set_ylabel("Training Edge Homophily")
    ax.set_title("(a) Symmetrized kNN: Training Edge Homophily vs. k", fontweight="bold")
    ax.set_xticks(k_values)
    ax.legend(fontsize=7.2, ncol=2, loc="lower left")
    ax.grid(True, linestyle="--", alpha=0.4)

    # Panel (b): Label Assortativity across Graph Types (k=5 and q=0.15, Euclidean)
    ax = axes[0, 1]
    sub_rep = trans_sum[
        (trans_sum["metric"] == "euclidean") &
        (((trans_sum["graph_type"].isin(["knn_sym", "mutual_knn", "gaussian_kernel"])) & (trans_sum["k"] == 5)) |
         ((trans_sum["graph_type"] == "epsilon_radius") & (np.isclose(trans_sum["epsilon_quantile"], 0.15))))
    ].copy()
    gtype_names = {
        "knn_sym": "Sym kNN (k=5)",
        "mutual_knn": "Mutual kNN (k=5)",
        "gaussian_kernel": "Gaussian (k=5)",
        "epsilon_radius": "Eps-Radius (q=0.15)",
    }
    sub_rep["Graph_Family"] = sub_rep["graph_type"].map(gtype_names)
    sns.barplot(
        data=sub_rep, x="Graph_Family", y="train_label_assortativity_mean",
        hue="Scenario_Label", palette=palette_scen, ax=ax, edgecolor="black"
    )
    ax.axhline(0.0, color="black", linestyle="--", linewidth=1.0)
    ax.set_xlabel("Graph Construction Family (Euclidean)")
    ax.set_ylabel("Training Label Assortativity (r)")
    ax.set_title("(b) Training Label Assortativity by Scenario & Graph Family", fontweight="bold")
    ax.legend(fontsize=7.8, loc="upper right")
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    # Panel (c): Isolated Nodes Fraction across Graph Families & k (Scenario A)
    ax = axes[1, 0]
    sub_iso = trans_sum[(trans_sum["scenario"] == "A_all_features") & (trans_sum["graph_type"].isin(["knn_sym", "mutual_knn"]))]
    for (gt, met), grp in sub_iso.groupby(["graph_type", "metric"]):
        grp_s = grp.sort_values("k")
        ax.plot(
            grp_s["k"], grp_s["isolated_fraction_mean"] * 100.0,
            marker="o" if met == "euclidean" else "s",
            linestyle="-" if gt == "mutual_knn" else "--",
            linewidth=1.6,
            label=f"{gt} ({met})"
        )
    # Also plot epsilon_radius points
    sub_eps = trans_sum[(trans_sum["scenario"] == "A_all_features") & (trans_sum["graph_type"] == "epsilon_radius")]
    for met, grp in sub_eps.groupby("metric"):
        for _, r in grp.iterrows():
            ax.scatter(
                [r["epsilon_quantile"] * 50], [r["isolated_fraction_mean"] * 100.0],
                marker="^", s=65, label=f"eps_radius ({met}, {r['param']})"
            )
    ax.set_xlabel("Neighborhood Parameter k (or 50*q for Epsilon-Radius)")
    ax.set_ylabel("Isolated Nodes (%)")
    ax.set_title("(c) Connectivity & Isolated Node Rate (Scenario A)", fontweight="bold")
    ax.legend(fontsize=7.2, ncol=2)
    ax.grid(True, linestyle="--", alpha=0.4)

    # Panel (d): Transductive vs Inductive Training Edge Homophily Comparison (k=5, Euclidean)
    ax = axes[1, 1]
    sub_prot = summary_df[
        (summary_df["graph_type"] == "knn_sym") &
        (summary_df["metric"] == "euclidean") &
        (summary_df["k"] == 5)
    ].copy()
    sub_prot["Scenario_Label"] = sub_prot["scenario"].map(scen_labels)
    sns.barplot(
        data=sub_prot, x="Scenario_Label", y="train_edge_homophily_mean",
        hue="protocol", palette={"transductive": "#4c72b0", "inductive": "#dd8452"},
        ax=ax, edgecolor="black"
    )
    ax.axhline(0.7888, color="black", linestyle=":", linewidth=1.2, label="Random Null (0.789)")
    ax.set_ylim(0.70, 0.96)
    ax.set_xlabel("Feature Scenario")
    ax.set_ylabel("Training Edge Homophily (Mean across 50 Folds)")
    ax.set_title("(d) Transductive vs. Inductive Homophily (Sym kNN, k=5)", fontweight="bold")
    ax.tick_params(axis="x", rotation=12)
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    plt.tight_layout()
    fig.savefig(os.path.join(figures_dir, "fig4_graph_homophily_topology.pdf"))
    fig.savefig(os.path.join(figures_dir, "fig4_graph_homophily_topology.png"), dpi=300)
    plt.close(fig)

    print("Phase 3 Graph Construction Benchmark completed successfully.")
    return summary_df


if __name__ == "__main__":
    run_phase3_graph_benchmark()
