"""
Phase 6: Comprehensive Deep-Dive Analyses (a through i):
  (a) Depth sweep K=1..8 & oversmoothing (Dirichlet energy, pairwise cosine similarity)
  (b) Label scarcity: training fraction 10%..80%, GNNs vs. classical baselines
  (c) Graph hyperparameter sensitivity (k, metric, edge type) & homophily-gain correlation
  (d) Sensor robustness: Gaussian noise & random feature dropout at test time
  (e) Calibration curves and reliability diagrams (Brier score & ECE)
  (f) Explainability: SHAP & permutation importance vs. GNN Integrated Gradients & GATv2 attention
  (g) Failure analysis: misclassified patients, boundary proximity, and local node homophily
  (h) Embedding visualization (t-SNE) for MLP vs. GNN (K=1,2,4) in static PDF/PNG + interactive HTML
  (i) Runtime and parameter-efficiency Pareto comparison
"""

import os
os.environ["MPLCONFIGDIR"] = "/tmp/mpl_cache"
os.makedirs("/tmp/mpl_cache", exist_ok=True)

import json
import warnings
import numpy as np
import pandas as pd
import yaml
from scipy import stats
from joblib import Parallel, delayed
from sklearn.model_selection import StratifiedKFold, RepeatedStratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, balanced_accuracy_score, accuracy_score, brier_score_loss
from sklearn.inspection import permutation_importance
from sklearn.manifold import TSNE
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
import shap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from src.graph_builder import build_patient_graph, compute_graph_diagnostics
from src.models_gnn import SharedGNNClassifier, compute_oversmoothing_metrics
from src.models_classical import run_label_propagation, train_predict_authors_ann
from src.stats_eval import compute_ece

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


# =============================================================================
# (a) Depth Sweep K=1..8 & Oversmoothing
# =============================================================================
def run_analysis_6a_depth(df, y, results_dir, figures_dir, seed=42):
    print("Running Phase 6(a): Depth sweep K=1..8 & oversmoothing...")
    feat_cols = [c for c in df.columns if c != "renal"]
    X_raw = df[feat_cols].values
    skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=seed)
    splits = list(skf.split(X_raw, y))

    depths = [1, 2, 3, 4, 5, 6, 7, 8]
    models = ["MLP_NoEdges", "GCN", "GraphSAGE", "GATv2"]
    records = []

    for residual in [False, True]:
        for K in depths:
            for mtype in models:
                for fold_idx, (tr_idx, te_idx) in enumerate(splits):
                    sc = StandardScaler().fit(X_raw[tr_idx])
                    X_sc = sc.transform(X_raw)
                    adj, _ = build_patient_graph(X_sc, train_idx=tr_idx, graph_type="knn_sym", k=5, metric="euclidean")

                    gnn = SharedGNNClassifier(
                        model_type=mtype, in_dim=X_raw.shape[1], hidden_dim=16,
                        num_layers=K, dropout=0.1, lr=0.008, weight_decay=5e-4,
                        residual=residual, epochs=100, seed=seed + fold_idx
                    )
                    gnn.fit(X_sc, adj, y, train_idx=tr_idx)
                    probs, embeds, _ = gnn.get_embeddings_and_attentions(X_sc, adj)
                    H_K = embeds[-1]
                    os_metrics = compute_oversmoothing_metrics(H_K, adj)

                    auc = roc_auc_score(y[te_idx], probs[te_idx])
                    bacc = balanced_accuracy_score(y[te_idx], (probs[te_idx] >= 0.5).astype(int))
                    acc = accuracy_score(y[te_idx], (probs[te_idx] >= 0.5).astype(int))

                    records.append({
                        "model": mtype,
                        "residual": residual,
                        "depth_K": K,
                        "fold": fold_idx,
                        "auroc": float(auc),
                        "balanced_accuracy": float(bacc),
                        "accuracy": float(acc),
                        "mean_pairwise_cosine_sim": os_metrics["mean_pairwise_cosine_sim"],
                        "dirichlet_energy_ratio": os_metrics["dirichlet_energy_ratio"],
                        "dirichlet_energy_raw": os_metrics["dirichlet_energy_raw"],
                    })

    df_6a = pd.DataFrame(records)
    df_6a.to_csv(os.path.join(results_dir, "phase6a_depth_oversmoothing.csv"), index=False)

    # Plot Figure 7: 3-panel Depth vs AUROC, Cosine Similarity, and Dirichlet Energy
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    palette = {"MLP_NoEdges": "#ff7f0e", "GCN": "#d62728", "GraphSAGE": "#1f77b4", "GATv2": "#2ca02c"}

    agg = df_6a.groupby(["model", "residual", "depth_K"], as_index=False).agg({
        "auroc": ["mean", "std"],
        "mean_pairwise_cosine_sim": ["mean", "std"],
        "dirichlet_energy_ratio": ["mean", "std"],
    })
    agg.columns = [f"{c[0]}_{c[1]}" if c[1] else c[0] for c in agg.columns.to_flat_index()]

    for mtype in models:
        for res in [False, True]:
            sub = agg[(agg["model"] == mtype) & (agg["residual"] == res)].sort_values("depth_K")
            ls = "-" if not res else "--"
            mk = "o" if not res else "s"
            lbl = f"{mtype} ({'Res' if res else 'No-Res'})"
            axes[0].plot(sub["depth_K"], sub["auroc_mean"], linestyle=ls, marker=mk, color=palette[mtype], label=lbl, linewidth=1.6)
            axes[1].plot(sub["depth_K"], sub["mean_pairwise_cosine_sim_mean"], linestyle=ls, marker=mk, color=palette[mtype], label=lbl, linewidth=1.6)
            axes[2].plot(sub["depth_K"], sub["dirichlet_energy_ratio_mean"], linestyle=ls, marker=mk, color=palette[mtype], label=lbl, linewidth=1.6)

    axes[0].set_title("(a) Test AUROC vs. Message-Passing Depth K", fontweight="bold")
    axes[0].set_xlabel("Depth K (Number of Layers)")
    axes[0].set_ylabel("Test AUROC (10-Fold Mean)")
    axes[0].set_xticks(depths)
    axes[0].grid(True, linestyle="--", alpha=0.4)

    axes[1].set_title("(b) Node Embedding Pairwise Cosine Similarity", fontweight="bold")
    axes[1].set_xlabel("Depth K (Number of Layers)")
    axes[1].set_ylabel("Mean Pairwise Cosine Similarity")
    axes[1].set_xticks(depths)
    axes[1].grid(True, linestyle="--", alpha=0.4)

    axes[2].set_title("(c) Normalized Dirichlet Energy Tr(H^T L H)/||H||^2", fontweight="bold")
    axes[2].set_xlabel("Depth K (Number of Layers)")
    axes[2].set_ylabel("Normalized Dirichlet Energy")
    axes[2].set_xticks(depths)
    axes[2].legend(fontsize=7.2, ncol=2, loc="upper right")
    axes[2].grid(True, linestyle="--", alpha=0.4)

    plt.tight_layout()
    fig.savefig(os.path.join(figures_dir, "fig7_depth_oversmoothing.pdf"))
    fig.savefig(os.path.join(figures_dir, "fig7_depth_oversmoothing.png"), dpi=300)
    plt.close(fig)
    return df_6a


# =============================================================================
# (b) Label Scarcity: Training Fraction 10%..80%
# =============================================================================
def run_analysis_6b_scarcity(df, y, results_dir, figures_dir, seed=42):
    print("Running Phase 6(b): Label scarcity sweep (10%..80% training labels)...")
    feat_cols = [c for c in df.columns if c != "renal"]
    X_raw = df[feat_cols].values
    fractions = [0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80]
    n_trials = 20
    records = []

    pos_all = np.where(y == 1)[0]
    neg_all = np.where(y == 0)[0]

    for frac in fractions:
        for trial in range(n_trials):
            rng = np.random.RandomState(seed + trial * 100 + int(frac * 100))
            n_tr = int(round(frac * len(y)))
            # Stratified sample guaranteeing at least 1 negative and 2 positives in train and test
            n_neg_tr = max(1, min(len(neg_all) - 2, int(round(frac * len(neg_all)))))
            n_pos_tr = max(2, n_tr - n_neg_tr)

            p_perm = rng.permutation(pos_all)
            n_perm = rng.permutation(neg_all)
            tr_idx = np.concatenate([p_perm[:n_pos_tr], n_perm[:n_neg_tr]])
            te_idx = np.concatenate([p_perm[n_pos_tr:], n_perm[n_neg_tr:]])

            sc = StandardScaler().fit(X_raw[tr_idx])
            X_sc = sc.transform(X_raw)
            X_tr, y_tr = X_sc[tr_idx], y[tr_idx]
            X_te, y_te = X_sc[te_idx], y[te_idx]

            adj, _ = build_patient_graph(X_sc, train_idx=tr_idx, graph_type="knn_sym", k=5, metric="euclidean")

            # Classical baselines
            lr_m = LogisticRegression(C=1.0, class_weight="balanced", random_state=seed).fit(X_tr, y_tr)
            svm_m = SVC(C=1.0, probability=True, class_weight="balanced", random_state=seed).fit(X_tr, y_tr)
            rf_m = RandomForestClassifier(n_estimators=50, max_depth=3, random_state=seed).fit(X_tr, y_tr)
            gb_m = GradientBoostingClassifier(n_estimators=40, max_depth=2, random_state=seed).fit(X_tr, y_tr)
            lp_probs = run_label_propagation(X_sc, tr_idx, te_idx, y_tr, k=5, alpha=0.5)

            classical_preds = {
                "LogisticRegression": lr_m.predict_proba(X_te)[:, 1],
                "SVM_RBF": svm_m.predict_proba(X_te)[:, 1],
                "RandomForest": rf_m.predict_proba(X_te)[:, 1],
                "GradientBoosting": gb_m.predict_proba(X_te)[:, 1],
                "LabelPropagation": lp_probs,
            }
            for m_name, p_te in classical_preds.items():
                records.append({
                    "train_fraction": frac,
                    "n_train": len(tr_idx),
                    "trial": trial,
                    "model": m_name,
                    "auroc": float(roc_auc_score(y_te, p_te)),
                    "balanced_accuracy": float(balanced_accuracy_score(y_te, (p_te >= 0.5).astype(int))),
                })

            # GNNs & Edge-free MLP
            for gtype in ["MLP_NoEdges", "GCN", "GraphSAGE", "GATv2", "GIN"]:
                gnn = SharedGNNClassifier(
                    model_type=gtype, in_dim=X_raw.shape[1], hidden_dim=16,
                    num_layers=2, dropout=0.1, lr=0.008, weight_decay=5e-4,
                    residual=True, epochs=100, seed=seed + trial
                )
                gnn.fit(X_sc, adj, y, train_idx=tr_idx)
                p_te = gnn.predict_proba(X_sc, adj)[te_idx]
                records.append({
                    "train_fraction": frac,
                    "n_train": len(tr_idx),
                    "trial": trial,
                    "model": gtype,
                    "auroc": float(roc_auc_score(y_te, p_te)),
                    "balanced_accuracy": float(balanced_accuracy_score(y_te, (p_te >= 0.5).astype(int))),
                })

    df_6b = pd.DataFrame(records)
    df_6b.to_csv(os.path.join(results_dir, "phase6b_label_scarcity.csv"), index=False)

    # Plot Figure 8: Label Scarcity Curve
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.0))
    agg = df_6b.groupby(["model", "train_fraction"], as_index=False).agg({
        "auroc": ["mean", "std"],
        "balanced_accuracy": ["mean", "std"],
    })
    agg.columns = [f"{c[0]}_{c[1]}" if c[1] else c[0] for c in agg.columns.to_flat_index()]

    style_map = {
        "GradientBoosting": ("#1f77b4", "-", "o"),
        "RandomForest": ("#aec7e8", "--", "s"),
        "LogisticRegression": ("#2ca02c", "-", "^"),
        "SVM_RBF": ("#98df8a", "--", "v"),
        "LabelPropagation": ("#9467bd", ":", "D"),
        "MLP_NoEdges": ("#ff7f0e", "-", "P"),
        "GCN": ("#d62728", "-", "*"),
        "GraphSAGE": ("#ff9896", "--", "X"),
        "GATv2": ("#8c564b", "-.", "d"),
        "GIN": ("#e377c2", ":", "h"),
    }
    for m_name, (col, ls, mk) in style_map.items():
        sub = agg[agg["model"] == m_name].sort_values("train_fraction")
        ax1.plot(sub["train_fraction"] * 100, sub["auroc_mean"], color=col, linestyle=ls, marker=mk, linewidth=1.7, label=m_name)
        ax2.plot(sub["train_fraction"] * 100, sub["balanced_accuracy_mean"], color=col, linestyle=ls, marker=mk, linewidth=1.7, label=m_name)

    ax1.set_title("(a) Test AUROC vs. Labeled Training Set Fraction", fontweight="bold")
    ax1.set_xlabel("Labeled Training Fraction (%)")
    ax1.set_ylabel("Test AUROC (Mean over 20 Stratified Trials)")
    ax1.set_xticks([f * 100 for f in fractions])
    ax1.grid(True, linestyle="--", alpha=0.4)

    ax2.set_title("(b) Test Balanced Accuracy vs. Labeled Training Set Fraction", fontweight="bold")
    ax2.set_xlabel("Labeled Training Fraction (%)")
    ax2.set_ylabel("Test Balanced Accuracy")
    ax2.set_xticks([f * 100 for f in fractions])
    ax2.legend(fontsize=7.8, ncol=2, loc="lower right")
    ax2.grid(True, linestyle="--", alpha=0.4)

    plt.tight_layout()
    fig.savefig(os.path.join(figures_dir, "fig8_label_scarcity.pdf"))
    fig.savefig(os.path.join(figures_dir, "fig8_label_scarcity.png"), dpi=300)
    plt.close(fig)
    return df_6b


# =============================================================================
# (c) Graph Hyperparameter Sensitivity & Homophily-Gain Correlation
# =============================================================================
def run_analysis_6c_graph_sensitivity(df, y, scenarios, results_dir, figures_dir, seed=42):
    print("Running Phase 6(c): Graph hyperparameter sensitivity & homophily correlation...")
    skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=seed)
    splits = list(skf.split(df, y))

    graph_Variants = []
    for gtype in ["knn_sym", "mutual_knn", "gaussian_kernel"]:
        for metric in ["euclidean", "cosine"]:
            for k in [3, 5, 7, 10, 15]:
                graph_Variants.append((f"{gtype}_{metric}_k{k}", gtype, metric, k, 0.15))
    for metric in ["euclidean", "cosine"]:
        for q in [0.10, 0.15, 0.20]:
            graph_Variants.append((f"epsilon_radius_{metric}_q{int(q*100)}", "epsilon_radius", metric, 5, q))

    records = []
    for scen_key, scen_info in scenarios.items():
        X_raw = df[scen_info["features"]].values
        F = X_raw.shape[1]

        # First evaluate MLP_NoEdges baseline per fold for this scenario
        mlp_fold_aucs = {}
        scaled_folds = {}
        for fold_idx, (tr_idx, te_idx) in enumerate(splits):
            sc = StandardScaler().fit(X_raw[tr_idx])
            X_sc = sc.transform(X_raw)
            scaled_folds[fold_idx] = (X_sc, tr_idx, te_idx)
            adj_zero = np.zeros(( len(y), len(y) ), dtype=np.float32)
            mlp = SharedGNNClassifier(
                model_type="MLP_NoEdges", in_dim=F, hidden_dim=16, num_layers=2,
                dropout=0.1, lr=0.008, weight_decay=5e-4, residual=True, epochs=100, seed=seed + fold_idx
            )
            mlp.fit(X_sc, adj_zero, y, train_idx=tr_idx)
            p_mlp = mlp.predict_proba(X_sc, adj_zero)[te_idx]
            mlp_fold_aucs[fold_idx] = float(roc_auc_score(y[te_idx], p_mlp))

        for gid, gtype, metric, k_val, q_val in graph_Variants:
            for mtype in ["GCN", "GraphSAGE", "GATv2"]:
                aucs, gains, homs, assorts = [], [], [], []
                for fold_idx, (tr_idx, te_idx) in enumerate(splits):
                    X_sc, _, _ = scaled_folds[fold_idx]
                    adj, _ = build_patient_graph(
                        X_sc, train_idx=tr_idx, graph_type=gtype, k=k_val, metric=metric, epsilon_quantile=q_val
                    )
                    diag = compute_graph_diagnostics(adj, y, train_idx=tr_idx)
                    gnn = SharedGNNClassifier(
                        model_type=mtype, in_dim=F, hidden_dim=16, num_layers=2,
                        dropout=0.1, lr=0.008, weight_decay=5e-4, residual=True, epochs=100, seed=seed + fold_idx
                    )
                    gnn.fit(X_sc, adj, y, train_idx=tr_idx)
                    p_gnn = gnn.predict_proba(X_sc, adj)[te_idx]
                    auc_g = float(roc_auc_score(y[te_idx], p_gnn))
                    aucs.append(auc_g)
                    gains.append(auc_g - mlp_fold_aucs[fold_idx])
                    homs.append(diag["train_edge_homophily"])
                    assorts.append(diag["train_label_assortativity"])

                records.append({
                    "scenario": scen_key,
                    "graph_id": gid,
                    "graph_type": gtype,
                    "metric": metric,
                    "k": k_val,
                    "epsilon_quantile": q_val,
                    "model": mtype,
                    "auroc_mean": float(np.mean(aucs)),
                    "auroc_std": float(np.std(aucs)),
                    "mlp_auroc_mean": float(np.mean(list(mlp_fold_aucs.values()))),
                    "gnn_over_mlp_gain": float(np.mean(gains)),
                    "train_edge_homophily_mean": float(np.nanmean(homs)),
                    "train_label_assortativity_mean": float(np.nanmean(assorts)),
                })

    df_6c = pd.DataFrame(records)
    df_6c.to_csv(os.path.join(results_dir, "phase6c_graph_sensitivity_homophily.csv"), index=False)

    # Plot Figure 9: Graph Sensitivity & Homophily vs. GNN-over-MLP Gain
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2))

    # Panel A: GCN AUROC vs k across Scenarios & Metrics (knn_sym)
    sub_knn = df_6c[(df_6c["graph_type"] == "knn_sym") & (df_6c["model"] == "GCN")]
    scen_colors = {
        "A_all_features": "#1f77b4",
        "B_breath_only": "#ff7f0e",
        "C_breath_vitals": "#2ca02c",
        "D_serum_only": "#d62728",
    }
    for (sc_k, met), grp in sub_knn.groupby(["scenario", "metric"]):
        grp_s = grp.sort_values("k")
        ax1.plot(
            grp_s["k"], grp_s["auroc_mean"],
            color=scen_colors[sc_k],
            linestyle="-" if met == "euclidean" else "--",
            marker="o" if met == "euclidean" else "s",
            linewidth=1.6,
            label=f"{sc_k[:6]} ({met[:3]})"
        )
    ax1.set_title("(a) GCN Test AUROC vs. Neighborhood Size k (Sym-kNN)", fontweight="bold")
    ax1.set_xlabel("Number of Neighbors k")
    ax1.set_ylabel("Test AUROC (10-Fold Mean)")
    ax1.set_xticks([3, 5, 7, 10, 15])
    ax1.legend(fontsize=7.5, ncol=2, loc="lower right")
    ax1.grid(True, linestyle="--", alpha=0.4)

    # Panel B: Scatter & Regression of GNN-over-MLP Gain vs. Training Label Assortativity / Homophily
    valid = df_6c.dropna(subset=["train_edge_homophily_mean", "gnn_over_mlp_gain"])
    r_hom, p_hom = stats.pearsonr(valid["train_edge_homophily_mean"], valid["gnn_over_mlp_gain"])
    rho_hom, sp_p = stats.spearmanr(valid["train_edge_homophily_mean"], valid["gnn_over_mlp_gain"])

    for mtype, mk in [("GCN", "o"), ("GraphSAGE", "s"), ("GATv2", "^")]:
        sub_m = valid[valid["model"] == mtype]
        ax2.scatter(
            sub_m["train_edge_homophily_mean"], sub_m["gnn_over_mlp_gain"],
            c=[scen_colors[s] for s in sub_m["scenario"]],
            marker=mk, s=42, alpha=0.78, edgecolors="black", linewidth=0.4, label=mtype
        )
    sns.regplot(
        data=valid, x="train_edge_homophily_mean", y="gnn_over_mlp_gain",
        scatter=False, ax=ax2, color="black", line_kws={"linestyle": "--", "linewidth": 1.5}
    )
    ax2.axhline(0.0, color="gray", linestyle=":", linewidth=1.2, label="Zero Gain (GNN = MLP)")
    ax2.set_title(
        f"(b) GNN-over-MLP Gain vs. Training Homophily\nPearson r = {r_hom:.3f} (p = {p_hom:.2e}), Spearman ρ = {rho_hom:.3f}",
        fontweight="bold", fontsize=9.8
    )
    ax2.set_xlabel("Training Edge Homophily (Strictly Training Nodes)")
    ax2.set_ylabel("ΔAUROC = AUROC(GNN) − AUROC(Edge-Free MLP)")
    ax2.legend(fontsize=8, loc="lower left")
    ax2.grid(True, linestyle="--", alpha=0.4)

    plt.tight_layout()
    fig.savefig(os.path.join(figures_dir, "fig9_graph_sensitivity_homophily.pdf"))
    fig.savefig(os.path.join(figures_dir, "fig9_graph_sensitivity_homophily.png"), dpi=300)
    plt.close(fig)
    return df_6c


# =============================================================================
# (d) Robustness to Gaussian Sensor Noise and Random Feature Dropout at Test Time
# =============================================================================
def run_analysis_6d_robustness(df, y, results_dir, figures_dir, seed=42):
    print("Running Phase 6(d): Sensor noise and random feature dropout robustness...", flush=True)
    feat_cols = [c for c in df.columns if c != "renal"]
    X_raw = df[feat_cols].values
    F = X_raw.shape[1]
    skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=seed)
    splits = list(skf.split(X_raw, y))

    noise_levels = [0.0, 0.10, 0.25, 0.50, 0.75, 1.00]
    dropout_rates = [0.0, 0.10, 0.20, 0.30, 0.40, 0.50]

    records = []
    for fold_idx, (tr_idx, te_idx) in enumerate(splits):
        sc = StandardScaler().fit(X_raw[tr_idx])
        X_sc = sc.transform(X_raw)
        X_tr, y_tr = X_sc[tr_idx], y[tr_idx]
        y_te = y[te_idx]

        # Fit clean models on training data
        lr_m = LogisticRegression(C=1.0, class_weight="balanced", random_state=seed).fit(X_tr, y_tr)
        svm_m = SVC(C=1.0, probability=True, class_weight="balanced", random_state=seed).fit(X_tr, y_tr)
        rf_m = RandomForestClassifier(n_estimators=40, max_depth=3, random_state=seed).fit(X_tr, y_tr)
        gb_m = GradientBoostingClassifier(n_estimators=40, max_depth=2, random_state=seed).fit(X_tr, y_tr)

        adj_clean, _ = build_patient_graph(X_sc, train_idx=tr_idx, graph_type="knn_sym", k=5, metric="euclidean")
        gnn_models = {}
        for gtype in ["MLP_NoEdges", "GCN", "GraphSAGE", "GATv2"]:
            gm = SharedGNNClassifier(
                model_type=gtype, in_dim=F, hidden_dim=16, num_layers=2,
                dropout=0.1, lr=0.008, weight_decay=5e-4, residual=True, epochs=100, seed=seed + fold_idx
            )
            gm.fit(X_sc, adj_clean, y, train_idx=tr_idx)
            gnn_models[gtype] = gm

        # 1. Additive Gaussian Sensor Noise on Test Features
        for sigma in noise_levels:
            rng_n = np.random.RandomState(seed + fold_idx * 31 + int(sigma * 100))
            X_pert = X_sc.copy()
            if sigma > 0:
                X_pert[te_idx] += rng_n.normal(0.0, sigma, size=X_pert[te_idx].shape)
            adj_pert, _ = build_patient_graph(X_pert, train_idx=tr_idx, graph_type="knn_sym", k=5, metric="euclidean")

            for m_name, est in [("LogisticRegression", lr_m), ("SVM_RBF", svm_m), ("RandomForest", rf_m), ("GradientBoosting", gb_m)]:
                p_te = est.predict_proba(X_pert[te_idx])[:, 1]
                records.append({
                    "perturbation_type": "gaussian_noise",
                    "level": sigma,
                    "fold": fold_idx,
                    "model": m_name,
                    "auroc": float(roc_auc_score(y_te, p_te)),
                    "balanced_accuracy": float(balanced_accuracy_score(y_te, (p_te >= 0.5).astype(int))),
                })
            for gtype, gm in gnn_models.items():
                p_te = gm.predict_proba(X_pert, adj_pert)[te_idx]
                records.append({
                    "perturbation_type": "gaussian_noise",
                    "level": sigma,
                    "fold": fold_idx,
                    "model": gtype,
                    "auroc": float(roc_auc_score(y_te, p_te)),
                    "balanced_accuracy": float(balanced_accuracy_score(y_te, (p_te >= 0.5).astype(int))),
                })

        # 2. Random Sensor Feature Dropout (Missingness Imputed with Training Mean = 0 in Z-space)
        for p_drop in dropout_rates:
            rng_d = np.random.RandomState(seed + fold_idx * 53 + int(p_drop * 100))
            X_pert = X_sc.copy()
            if p_drop > 0:
                mask_d = rng_d.rand(*X_pert[te_idx].shape) < p_drop
                X_pert[te_idx] = np.where(mask_d, 0.0, X_pert[te_idx])
            adj_pert, _ = build_patient_graph(X_pert, train_idx=tr_idx, graph_type="knn_sym", k=5, metric="euclidean")

            for m_name, est in [("LogisticRegression", lr_m), ("SVM_RBF", svm_m), ("RandomForest", rf_m), ("GradientBoosting", gb_m)]:
                p_te = est.predict_proba(X_pert[te_idx])[:, 1]
                records.append({
                    "perturbation_type": "feature_dropout",
                    "level": p_drop,
                    "fold": fold_idx,
                    "model": m_name,
                    "auroc": float(roc_auc_score(y_te, p_te)),
                    "balanced_accuracy": float(balanced_accuracy_score(y_te, (p_te >= 0.5).astype(int))),
                })
            for gtype, gm in gnn_models.items():
                p_te = gm.predict_proba(X_pert, adj_pert)[te_idx]
                records.append({
                    "perturbation_type": "feature_dropout",
                    "level": p_drop,
                    "fold": fold_idx,
                    "model": gtype,
                    "auroc": float(roc_auc_score(y_te, p_te)),
                    "balanced_accuracy": float(balanced_accuracy_score(y_te, (p_te >= 0.5).astype(int))),
                })

    df_6d = pd.DataFrame(records)
    df_6d.to_csv(os.path.join(results_dir, "phase6d_robustness_noise_dropout.csv"), index=False)

    # Plot Figure 10: Robustness to Sensor Noise & Feature Dropout
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.0))
    agg = df_6d.groupby(["perturbation_type", "model", "level"], as_index=False)["auroc"].mean()

    style_map = {
        "GradientBoosting": ("#1f77b4", "-", "o"),
        "RandomForest": ("#aec7e8", "--", "s"),
        "LogisticRegression": ("#2ca02c", "-", "^"),
        "SVM_RBF": ("#98df8a", "--", "v"),
        "MLP_NoEdges": ("#ff7f0e", "-", "P"),
        "GCN": ("#d62728", "-", "*"),
        "GraphSAGE": ("#9467bd", "--", "X"),
        "GATv2": ("#8c564b", "-.", "d"),
    }
    for m_name, (col, ls, mk) in style_map.items():
        s_n = agg[(agg["perturbation_type"] == "gaussian_noise") & (agg["model"] == m_name)].sort_values("level")
        s_d = agg[(agg["perturbation_type"] == "feature_dropout") & (agg["model"] == m_name)].sort_values("level")
        ax1.plot(s_n["level"], s_n["auroc"], color=col, linestyle=ls, marker=mk, linewidth=1.7, label=m_name)
        ax2.plot(s_d["level"] * 100, s_d["auroc"], color=col, linestyle=ls, marker=mk, linewidth=1.7, label=m_name)

    ax1.set_title("(a) Robustness to Additive Gaussian Sensor Noise (σ)", fontweight="bold")
    ax1.set_xlabel("Additive Sensor Noise Std Dev σ (Standardized Units)")
    ax1.set_ylabel("Test AUROC (10-Fold Mean)")
    ax1.grid(True, linestyle="--", alpha=0.4)

    ax2.set_title("(b) Robustness to Test-Time Sensor Feature Dropout", fontweight="bold")
    ax2.set_xlabel("Random Feature Missingness / Dropout Rate (%)")
    ax2.set_ylabel("Test AUROC (10-Fold Mean)")
    ax2.legend(fontsize=8, ncol=2, loc="lower left")
    ax2.grid(True, linestyle="--", alpha=0.4)

    plt.tight_layout()
    fig.savefig(os.path.join(figures_dir, "fig10_robustness_noise_dropout.pdf"))
    fig.savefig(os.path.join(figures_dir, "fig10_robustness_noise_dropout.png"), dpi=300)
    plt.close(fig)
    return df_6d


# =============================================================================
# (e) Calibration Curves & Reliability Diagrams
# =============================================================================
def run_analysis_6e_calibration(oof_df, results_dir, figures_dir):
    print("Running Phase 6(e): Calibration curves and reliability diagrams...", flush=True)
    sub_oof = oof_df[oof_df["protocol"] == "transductive"].copy()
    n_bins = 8
    bins = np.linspace(0.0, 1.0, n_bins + 1)

    cal_rows = []
    for (scen, mod), grp in sub_oof.groupby(["scenario", "model"]):
        y_t = grp["y_true"].values
        y_p = grp["y_prob"].values
        brier = float(brier_score_loss(y_t, y_p))
        ece = compute_ece(y_t, y_p, n_bins=10)
        for b_i in range(n_bins):
            lo, hi = bins[b_i], bins[b_i + 1]
            mask = (y_p >= lo) & (y_p <= hi) if b_i == 0 else (y_p > lo) & (y_p <= hi)
            if np.sum(mask) > 0:
                cal_rows.append({
                    "scenario": scen,
                    "model": mod,
                    "bin_idx": b_i,
                    "bin_mid": 0.5 * (lo + hi),
                    "mean_pred_prob": float(np.mean(y_p[mask])),
                    "empirical_pos_frac": float(np.mean(y_t[mask])),
                    "count": int(np.sum(mask)),
                    "overall_brier": brier,
                    "overall_ece": ece,
                })

    df_6e = pd.DataFrame(cal_rows)
    df_6e.to_csv(os.path.join(results_dir, "phase6e_calibration_bins.csv"), index=False)

    # Plot Figure 11: Reliability Diagrams & Brier/ECE Bar Comparison
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2))
    rep_models = ["GradientBoosting", "LogisticRegression", "SVM_RBF", "Authors_ANN_Replication", "MLP_NoEdges", "GCN", "GraphSAGE", "GATv2"]
    colors = sns.color_palette("tab10", len(rep_models))

    ax1.plot([0, 1], [0, 1], "k--", linewidth=1.2, label="Perfect Calibration")
    sub_a = df_6e[df_6e["scenario"] == "A_all_features"]
    for idx_m, m_name in enumerate(rep_models):
        m_bins = sub_a[sub_a["model"] == m_name].sort_values("mean_pred_prob")
        if len(m_bins) > 0:
            b_val = m_bins["overall_brier"].iloc[0]
            e_val = m_bins["overall_ece"].iloc[0]
            ax1.plot(
                m_bins["mean_pred_prob"], m_bins["empirical_pos_frac"],
                marker="o", linewidth=1.5, color=colors[idx_m],
                label=f"{m_name} (Brier={b_val:.3f}, ECE={e_val:.3f})"
            )

    ax1.set_title("(a) Reliability Diagram (Scenario A, Out-of-Fold Pooled)", fontweight="bold")
    ax1.set_xlabel("Mean Predicted Probability")
    ax1.set_ylabel("Empirical Fraction of Positives (CKD)")
    ax1.set_xlim(-0.02, 1.02)
    ax1.set_ylim(-0.02, 1.05)
    ax1.legend(fontsize=7.3, loc="lower right")
    ax1.grid(True, linestyle="--", alpha=0.4)

    # Panel B: Brier Score & ECE across all 12 models in Scenario A vs Scenario B
    cal_summary = (
        sub_oof.groupby(["scenario", "model"], as_index=False)
        .apply(lambda g: pd.Series({
            "Brier": float(brier_score_loss(g["y_true"], g["y_prob"])),
            "ECE": compute_ece(g["y_true"].values, g["y_prob"].values, n_bins=10),
        }))
        .reset_index(drop=True)
    )
    sub_cal_a = cal_summary[cal_summary["scenario"] == "A_all_features"].sort_values("Brier")
    x_p = np.arange(len(sub_cal_a))
    ax2.bar(x_p - 0.18, sub_cal_a["Brier"], width=0.35, color="#1f77b4", edgecolor="black", label="Brier Score (Scenario A)")
    ax2.bar(x_p + 0.18, sub_cal_a["ECE"], width=0.35, color="#ff7f0e", edgecolor="black", label="ECE (Scenario A)")
    ax2.set_xticks(x_p)
    ax2.set_xticklabels(sub_cal_a["model"], rotation=35, ha="right")
    ax2.set_ylabel("Calibration Error (Lower = Better)")
    ax2.set_title("(b) Brier Score & Expected Calibration Error (Scenario A)", fontweight="bold")
    ax2.legend(fontsize=8.5, loc="upper left")
    ax2.grid(axis="y", linestyle="--", alpha=0.4)

    plt.tight_layout()
    fig.savefig(os.path.join(figures_dir, "fig11_calibration_reliability.pdf"))
    fig.savefig(os.path.join(figures_dir, "fig11_calibration_reliability.png"), dpi=300)
    plt.close(fig)
    return df_6e


# =============================================================================
# (f) Explainability: SHAP, Permutation Importance, GNN Integrated Gradients & GATv2 Attention
# =============================================================================
def run_analysis_6f_explainability(df, y, scenarios, results_dir, figures_dir, seed=42):
    print("Running Phase 6(f): Explainability (SHAP, Permutation, GNN Integrated Gradients, GATv2 Attention)...", flush=True)
    imp_rows = []

    for scen_key, scen_info in scenarios.items():
        feats = scen_info["features"]
        X_raw = df[feats].values
        F = len(feats)
        X_sc = StandardScaler().fit_transform(X_raw)

        # 1. GradientBoosting SHAP & Permutation Importance
        gb = GradientBoostingClassifier(n_estimators=50, max_depth=2, learning_rate=0.08, random_state=seed).fit(X_sc, y)
        explainer_gb = shap.TreeExplainer(gb)
        shap_vals_gb = explainer_gb.shap_values(X_sc)
        if isinstance(shap_vals_gb, list):
            shap_vals_gb = shap_vals_gb[1]
        mean_shap_gb = np.mean(np.abs(shap_vals_gb), axis=0)
        perm_gb = permutation_importance(gb, X_sc, y, scoring="roc_auc", n_repeats=20, random_state=seed).importances_mean

        # 2. RandomForest SHAP & Permutation Importance
        rf = RandomForestClassifier(n_estimators=60, max_depth=3, random_state=seed).fit(X_sc, y)
        explainer_rf = shap.TreeExplainer(rf)
        shap_vals_rf = explainer_rf.shap_values(X_sc)
        if isinstance(shap_vals_rf, list):
            shap_vals_rf = shap_vals_rf[1]
        elif shap_vals_rf.ndim == 3:
            shap_vals_rf = shap_vals_rf[:, :, 1]
        mean_shap_rf = np.mean(np.abs(shap_vals_rf), axis=0)

        # 3. LogisticRegression Standardized Coefficient Magnitude & Permutation Importance
        lr = LogisticRegression(C=1.0, class_weight="balanced", random_state=seed).fit(X_sc, y)
        lr_abs_coef = np.abs(lr.coef_[0])
        perm_lr = permutation_importance(lr, X_sc, y, scoring="roc_auc", n_repeats=20, random_state=seed).importances_mean

        # 4. GNN Integrated Gradients (GCN, GraphSAGE, GATv2, MLP_NoEdges)
        adj, _ = build_patient_graph(X_sc, train_idx=np.arange(len(y)), graph_type="knn_sym", k=5, metric="euclidean")
        gnn_ig = {}
        gat_att_mat = None
        for gtype in ["MLP_NoEdges", "GCN", "GraphSAGE", "GATv2"]:
            gm = SharedGNNClassifier(
                model_type=gtype, in_dim=F, hidden_dim=16, num_layers=2,
                dropout=0.0, lr=0.01, weight_decay=5e-4, residual=True, epochs=120, seed=seed
            )
            gm.fit(X_sc, adj, y, train_idx=np.arange(len(y)))
            ig_mat = gm.integrated_gradients(X_sc, adj, target_nodes=np.arange(len(y)), steps=30)
            gnn_ig[gtype] = np.mean(ig_mat, axis=0)
            if gtype == "GATv2" and scen_key == "A_all_features":
                _, _, atts = gm.get_embeddings_and_attentions(X_sc, adj)
                gat_att_mat = atts[-1]

        # Normalize each importance vector to sum to 1.0 within scenario for cross-model comparison
        method_dict = {
            "SHAP_GradientBoosting": mean_shap_gb,
            "Perm_GradientBoosting": np.maximum(0.0, perm_gb),
            "SHAP_RandomForest": mean_shap_rf,
            "Coef_LogisticRegression": lr_abs_coef,
            "Perm_LogisticRegression": np.maximum(0.0, perm_lr),
            "IG_MLP_NoEdges": gnn_ig["MLP_NoEdges"],
            "IG_GCN": gnn_ig["GCN"],
            "IG_GraphSAGE": gnn_ig["GraphSAGE"],
            "IG_GATv2": gnn_ig["GATv2"],
        }
        for m_label, vec in method_dict.items():
            norm_vec = vec / (np.sum(vec) + 1e-12)
            ranks = stats.rankdata(-norm_vec, method="min")
            for f_i, f_name in enumerate(feats):
                imp_rows.append({
                    "scenario": scen_key,
                    "method": m_label,
                    "feature": f_name,
                    "raw_importance": float(vec[f_i]),
                    "normalized_importance": float(norm_vec[f_i]),
                    "rank": int(ranks[f_i]),
                })

    df_6f = pd.DataFrame(imp_rows)
    df_6f.to_csv(os.path.join(results_dir, "phase6f_feature_importance_rankings.csv"), index=False)

    # Plot Figure 12: Multi-Model Feature Attribution Heatmap (Scenario A) & Scenario B/C/D Comparison
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.2), gridspec_kw={"width_ratios": [1.25, 1.0]})

    sub_a = df_6f[df_6f["scenario"] == "A_all_features"]
    piv_a = sub_a.pivot(index="feature", columns="method", values="normalized_importance")
    feat_order = ["creatinina", "urea", "acetona", "edad", "temperatura", "bpm", "voc", "amoniaco", "presion_arterial"]
    piv_a = piv_a.reindex(feat_order)

    sns.heatmap(
        piv_a, annot=True, fmt=".2f", cmap="YlOrRd", ax=ax1,
        cbar_kws={"label": "Normalized Attribution Share"}, linewidths=0.5
    )
    ax1.set_title("(a) Scenario A: Normalized Feature Attributions Across Models", fontweight="bold")
    ax1.set_xlabel("Attribution Method & Model")
    ax1.set_ylabel("Feature")
    ax1.tick_params(axis="x", rotation=28)

    # Panel B: Compare Breath Features in Scenario B (Breath-only) across SHAP-GB, Coef-LR, IG-GCN, IG-GATv2
    sub_b = df_6f[
        (df_6f["scenario"] == "B_breath_only") &
        (df_6f["method"].isin(["SHAP_GradientBoosting", "Coef_LogisticRegression", "IG_MLP_NoEdges", "IG_GCN", "IG_GATv2"]))
    ]
    sns.barplot(
        data=sub_b, x="feature", y="normalized_importance", hue="method",
        ax=ax2, edgecolor="black", palette="Set2"
    )
    ax2.axhline(1.0 / 3.0, color="black", linestyle="--", linewidth=1.0, label="Uniform Attribution (0.333)")
    ax2.set_title("(b) Scenario B (Breath-Only): Attribution Share per Biomarker", fontweight="bold")
    ax2.set_xlabel("Exhaled Breath Feature")
    ax2.set_ylabel("Normalized Attribution Share")
    ax2.legend(fontsize=7.8, loc="upper right")
    ax2.grid(axis="y", linestyle="--", alpha=0.4)

    plt.tight_layout()
    fig.savefig(os.path.join(figures_dir, "fig12_explainability_shap_gnn.pdf"))
    fig.savefig(os.path.join(figures_dir, "fig12_explainability_shap_gnn.png"), dpi=300)
    plt.close(fig)
    return df_6f


# =============================================================================
# (g) Failure Analysis: Misclassified Patients & Local Homophily
# =============================================================================
def run_analysis_6g_failures(df, y, oof_df, results_dir, figures_dir):
    print("Running Phase 6(g): Failure analysis of misclassified patients & local homophily...", flush=True)
    feat_cols = [c for c in df.columns if c != "renal"]
    X_sc = StandardScaler().fit_transform(df[feat_cols].values)
    adj, _ = build_patient_graph(X_sc, train_idx=np.arange(len(y)), graph_type="knn_sym", k=5, metric="euclidean")

    # Compute local node homophily and neighbor class fraction for each patient i=0..99
    local_hom = np.zeros(len(y))
    nbr_pos_frac = np.zeros(len(y))
    deg_vec = np.zeros(len(y))
    for i in range(len(y)):
        nbrs = np.where(adj[i] > 0)[0]
        deg_vec[i] = len(nbrs)
        if len(nbrs) > 0:
            local_hom[i] = float(np.mean(y[nbrs] == y[i]))
            nbr_pos_frac[i] = float(np.mean(y[nbrs] == 1))
        else:
            local_hom[i] = np.nan
            nbr_pos_frac[i] = np.nan

    # Compute out-of-fold error rate per patient in Scenario A (transductive) for GCN, GraphSAGE, MLP_NoEdges, GradientBoosting, LogisticRegression
    sub_a = oof_df[(oof_df["scenario"] == "A_all_features") & (oof_df["protocol"] == "transductive")].copy()
    sub_a["pred_label"] = (sub_a["y_prob"] >= 0.5).astype(int)
    sub_a["is_error"] = (sub_a["pred_label"] != sub_a["y_true"]).astype(int)

    pat_err = sub_a.pivot_table(index="patient_id", columns="model", values="is_error", aggfunc="mean")
    pat_prob = sub_a.pivot_table(index="patient_id", columns="model", values="y_prob", aggfunc="mean")

    pat_df = df.copy()
    pat_df["patient_id"] = np.arange(len(df))
    pat_df["degree_k5"] = deg_vec
    pat_df["local_homophily_A"] = local_hom
    pat_df["neighbor_ckd_fraction"] = nbr_pos_frac
    # Count how many of the 3 disjunctive clauses each patient satisfies
    pat_df["n_active_clauses"] = (
        (pat_df["creatinina"] > 2.0).astype(int)
        + (pat_df["urea"] > 60.0).astype(int)
        + (pat_df["acetona"] > 1.5).astype(int)
    )
    # Distance to nearest threshold boundary in original units normalized by range
    d_creat = np.abs(pat_df["creatinina"] - 2.0) / 5.5
    d_urea = np.abs(pat_df["urea"] - 60.0) / 110.0
    d_acet = np.abs(pat_df["acetona"] - 1.5) / 2.4
    pat_df["min_boundary_dist"] = np.minimum(np.minimum(d_creat, d_urea), d_acet)

    for m_col in ["GCN", "GraphSAGE", "GATv2", "MLP_NoEdges", "GradientBoosting", "LogisticRegression"]:
        if m_col in pat_err.columns:
            pat_df[f"err_rate_{m_col}"] = pat_err[m_col].values
            pat_df[f"mean_prob_{m_col}"] = pat_prob[m_col].values

    pat_df["mean_gnn_err_rate"] = pat_df[["err_rate_GCN", "err_rate_GraphSAGE", "err_rate_GATv2"]].mean(axis=1)
    pat_df.to_csv(os.path.join(results_dir, "phase6g_failure_analysis_patients.csv"), index=False)

    # Compare local homophily of frequently misclassified patients (err_rate_GCN >= 0.4) vs correctly classified (< 0.4)
    mis_mask = pat_df["err_rate_GCN"] >= 0.4
    hom_mis = pat_df.loc[mis_mask, "local_homophily_A"].dropna().values
    hom_cor = pat_df.loc[~mis_mask, "local_homophily_A"].dropna().values
    u_stat, mw_p = stats.mannwhitneyu(hom_mis, hom_cor, alternative="two-sided") if len(hom_mis) > 0 else (0.0, 1.0)
    r_err_hom, p_err_hom = stats.spearmanr(pat_df["local_homophily_A"], pat_df["err_rate_GCN"])

    # Plot Figure 13: Failure Analysis (Local Homophily of Misclassified vs Correct Nodes & Boundary Proximity)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.0))

    pat_df["GCN_Status"] = np.where(pat_df["err_rate_GCN"] >= 0.4, "Misclassified (Err ≥ 40%)", "Correct (Err < 40%)")
    sns.boxplot(
        data=pat_df, x="GCN_Status", y="local_homophily_A", ax=ax1,
        palette={"Correct (Err < 40%)": "#2ca02c", "Misclassified (Err ≥ 40%)": "#d62728"}, width=0.4
    )
    sns.stripplot(
        data=pat_df, x="GCN_Status", y="local_homophily_A", hue="renal",
        ax=ax1, palette={0: "#1f77b4", 1: "#ff7f0e"}, size=6, jitter=0.15, edgecolor="black", linewidth=0.5
    )
    ax1.set_title(
        f"(a) Local Node Homophily: Correct vs. Misclassified Patients\nMann-Whitney p = {mw_p:.2e}, Spearman ρ(Hom, Err) = {r_err_hom:.3f}",
        fontweight="bold", fontsize=9.5
    )
    ax1.set_xlabel("Out-of-Fold GCN Classification Status")
    ax1.set_ylabel("Local Node Homophily (Fraction of Same-Class Neighbors)")
    ax1.grid(axis="y", linestyle="--", alpha=0.4)

    # Panel B: Patient Error Rate vs Number of Active Disjunctive Clauses (0 = Control, 1 = Single-clause CKD, 2 = Two-clause, 3 = All three)
    clause_err = pat_df.groupby("n_active_clauses", as_index=False)[
        ["err_rate_GCN", "err_rate_MLP_NoEdges", "err_rate_GradientBoosting", "err_rate_LogisticRegression"]
    ].mean()
    x_c = np.arange(len(clause_err))
    w = 0.20
    ax2.bar(x_c - 1.5 * w, clause_err["err_rate_GradientBoosting"] * 100, width=w, label="GradientBoosting", color="#1f77b4", edgecolor="black")
    ax2.bar(x_c - 0.5 * w, clause_err["err_rate_LogisticRegression"] * 100, width=w, label="LogisticRegression", color="#2ca02c", edgecolor="black")
    ax2.bar(x_c + 0.5 * w, clause_err["err_rate_MLP_NoEdges"] * 100, width=w, label="MLP_NoEdges", color="#ff7f0e", edgecolor="black")
    ax2.bar(x_c + 1.5 * w, clause_err["err_rate_GCN"] * 100, width=w, label="GCN", color="#d62728", edgecolor="black")
    ax2.set_xticks(x_c)
    ax2.set_xticklabels([
        "0 Clauses\n(Control, n=12)",
        "1 Clause\n(Borderline CKD, n=36)",
        "2 Clauses\n(Moderate CKD, n=39)",
        "3 Clauses\n(Severe CKD, n=13)"
    ])
    ax2.set_ylabel("Mean Out-of-Fold Error Rate (%)")
    ax2.set_title("(b) Patient Error Rate by Number of Active Diagnostic Clauses", fontweight="bold")
    ax2.legend(fontsize=8, loc="upper right")
    ax2.grid(axis="y", linestyle="--", alpha=0.4)

    plt.tight_layout()
    fig.savefig(os.path.join(figures_dir, "fig13_failure_analysis_homophily.pdf"))
    fig.savefig(os.path.join(figures_dir, "fig13_failure_analysis_homophily.png"), dpi=300)
    plt.close(fig)
    return pat_df


# =============================================================================
# (h) Embedding Visualization (t-SNE) Colored by Class for MLP vs. GNN (K=1,2,4)
# =============================================================================
def run_analysis_6h_embeddings(df, y, results_dir, figures_dir, seed=42):
    print("Running Phase 6(h): Embedding visualization (t-SNE static PDF/PNG + interactive HTML)...", flush=True)
    feat_cols = [c for c in df.columns if c != "renal"]
    X_sc = StandardScaler().fit_transform(df[feat_cols].values)
    adj, _ = build_patient_graph(X_sc, train_idx=np.arange(len(y)), graph_type="knn_sym", k=5, metric="euclidean")
    F = X_sc.shape[1]

    # Collect embeddings for MLP (K=2) and GCN (K=1, 2, 4)
    embed_configs = [
        ("MLP_NoEdges (K=2)", "MLP_NoEdges", 2),
        ("GCN (K=1)", "GCN", 1),
        ("GCN (K=2)", "GCN", 2),
        ("GCN (K=4)", "GCN", 4),
    ]

    tsne_rows = []
    fig, axes = plt.subplots(1, 4, figsize=(16.5, 4.2))

    for idx, (label, mtype, K) in enumerate(embed_configs):
        gm = SharedGNNClassifier(
            model_type=mtype, in_dim=F, hidden_dim=16, num_layers=K,
            dropout=0.0, lr=0.01, weight_decay=5e-4, residual=False, epochs=120, seed=seed
        )
        gm.fit(X_sc, adj, y, train_idx=np.arange(len(y)))
        _, embeds, _ = gm.get_embeddings_and_attentions(X_sc, adj)
        H_last = embeds[-1]
        os_m = compute_oversmoothing_metrics(H_last, adj)

        tsne = TSNE(n_components=2, perplexity=15, random_state=seed, init="pca", learning_rate="auto")
        coords = tsne.fit_transform(H_last)

        ax = axes[idx]
        for cls, col, mk, clbl in [(0, "#1f77b4", "o", "Control (0)"), (1, "#d62728", "^", "CKD (1)")]:
            m_cls = y == cls
            ax.scatter(
                coords[m_cls, 0], coords[m_cls, 1],
                c=col, marker=mk, s=48, alpha=0.85, edgecolors="black", linewidth=0.5, label=clbl
            )
        ax.set_title(
            f"{label}\nCosSim={os_m['mean_pairwise_cosine_sim']:.2f}, E_D={os_m['dirichlet_energy_ratio']:.2f}",
            fontweight="bold", fontsize=9.5
        )
        ax.set_xlabel("t-SNE Dimension 1")
        if idx == 0:
            ax.set_ylabel("t-SNE Dimension 2")
            ax.legend(loc="best", fontsize=8)
        ax.grid(True, linestyle="--", alpha=0.4)

        for i_p in range(len(y)):
            tsne_rows.append({
                "config": label,
                "model": mtype,
                "depth_K": K,
                "patient_id": i_p,
                "renal": int(y[i_p]),
                "tsne_1": float(coords[i_p, 0]),
                "tsne_2": float(coords[i_p, 1]),
                "creatinina": float(df["creatinina"].iloc[i_p]),
                "urea": float(df["urea"].iloc[i_p]),
                "acetona": float(df["acetona"].iloc[i_p]),
            })

    df_6h = pd.DataFrame(tsne_rows)
    df_6h.to_csv(os.path.join(results_dir, "phase6h_tsne_embeddings.csv"), index=False)

    plt.tight_layout()
    fig.savefig(os.path.join(figures_dir, "fig14_embeddings_tsne.pdf"))
    fig.savefig(os.path.join(figures_dir, "fig14_embeddings_tsne.png"), dpi=300)
    plt.close(fig)

    # Save interactive Plotly HTML (self-contained)
    html_path = os.path.join(figures_dir, "fig14_interactive_embeddings.html")
    pts_json = df_6h.to_json(orient="records")
    html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>RenalBreath-AI: Interactive t-SNE Node Embeddings (MLP vs. GCN K=1,2,4)</title>
<script src="https://cdn.plot.ly/plotly-2.27.0.min.js"></script>
<style>
  body {{ font-family: Arial, sans-serif; margin: 20px; background: #fafafa; }}
  h2 {{ margin-bottom: 6px; }}
  #plot {{ width: 100%; height: 620px; background: white; border: 1px solid #ddd; border-radius: 6px; }}
</style>
</head>
<body>
<h2>RenalBreath-AI: Interactive t-SNE Embeddings (Edge-Free MLP vs. GCN K=1, 2, 4)</h2>
<p>Hover over any patient node to inspect clinical biomarkers (Creatinine, Urea, Breath Acetone) and ground-truth CKD status.</p>
<div id="plot"></div>
<script>
const data = {pts_json};
const configs = ["MLP_NoEdges (K=2)", "GCN (K=1)", "GCN (K=2)", "GCN (K=4)"];
const traces = [];
configs.forEach((cfg, idx) => {{
  [0, 1].forEach(cls => {{
    const sub = data.filter(d => d.config === cfg && d.renal === cls);
    traces.push({{
      x: sub.map(d => d.tsne_1),
      y: sub.map(d => d.tsne_2),
      text: sub.map(d => `Patient #${{d.patient_id}}<br>Class: ${{d.renal === 1 ? 'CKD (1)' : 'Control (0)'}}<br>Creatinine: ${{d.creatinina}} mg/dL<br>Urea: ${{d.urea}} mg/dL<br>Acetone: ${{d.acetona}} ppm`),
      mode: 'markers',
      type: 'scatter',
      name: `${{cfg}} - ${{cls === 1 ? 'CKD' : 'Control'}}`,
      xaxis: `x${{idx + 1}}`,
      yaxis: `y${{idx + 1}}`,
      marker: {{
        color: cls === 1 ? '#d62728' : '#1f77b4',
        symbol: cls === 1 ? 'triangle-up' : 'circle',
        size: 9,
        line: {{ width: 1, color: '#222' }}
      }}
    }});
  }});
}});
const layout = {{
  grid: {{ rows: 1, columns: 4, pattern: 'independent' }},
  annotations: configs.map((c, i) => ({{
    text: `<b>${{c}}</b>`,
    xref: 'paper', yref: 'paper',
    x: (i + 0.5) / 4, y: 1.06,
    showarrow: false, font: {{ size: 13 }}
  }})),
  margin: {{ t: 60, l: 50, r: 30, b: 50 }}
}};
Plotly.newPlot('plot', traces, layout, {{responsive: true}});
</script>
</body>
</html>"""
    with open(html_path, "w") as f:
        f.write(html_content)
    return df_6h


# =============================================================================
# (i) Runtime and Parameter-Efficiency Comparison
# =============================================================================
def run_analysis_6i_efficiency(summary_df, results_dir, figures_dir):
    print("Running Phase 6(i): Runtime and parameter-efficiency Pareto comparison...", flush=True)
    sub_eff = summary_df[
        (summary_df["scenario"] == "A_all_features") &
        (summary_df["protocol"] == "transductive")
    ][[
        "model", "model_family", "n_params_mean", "runtime_sec_mean", "runtime_sec_std",
        "auroc_mean", "auroc_std", "balanced_accuracy_mean", "mcc_mean", "brier_mean"
    ]].copy()
    sub_eff["auroc_per_log10_param"] = sub_eff["auroc_mean"] / np.log10(sub_eff["n_params_mean"] + 10.0)
    sub_eff.to_csv(os.path.join(results_dir, "phase6i_efficiency_pareto.csv"), index=False)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.0))
    fam_colors = {
        "Classical_Tabular": "#1f77b4",
        "Graph_Classical": "#2ca02c",
        "MLP_Ablation": "#ff7f0e",
        "GNN": "#d62728",
    }

    for _, r in sub_eff.iterrows():
        c = fam_colors.get(r["model_family"], "#7f7f7f")
        ax1.scatter(r["n_params_mean"] + 1.0, r["auroc_mean"], color=c, s=80, edgecolors="black", zorder=4)
        ax1.annotate(
            r["model"], (r["n_params_mean"] + 1.0, r["auroc_mean"]),
            xytext=(5, 4), textcoords="offset points", fontsize=8
        )
        ax2.scatter(r["runtime_sec_mean"] * 1000.0, r["auroc_mean"], color=c, s=80, edgecolors="black", zorder=4)
        ax2.annotate(
            r["model"], (r["runtime_sec_mean"] * 1000.0, r["auroc_mean"]),
            xytext=(5, 4), textcoords="offset points", fontsize=8
        )

    ax1.set_xscale("log")
    ax1.set_xlabel("Trainable Parameter Count + 1 (Log Scale)")
    ax1.set_ylabel("Test AUROC (50-Fold Mean, Scenario A)")
    ax1.set_title("(a) Parameter Efficiency: Test AUROC vs. Model Capacity", fontweight="bold")
    ax1.set_ylim(0.91, 0.985)
    ax1.grid(True, linestyle="--", alpha=0.4)

    ax2.set_xscale("log")
    ax2.set_xlabel("Mean Nested-CV Fold Runtime (ms, Log Scale)")
    ax2.set_ylabel("Test AUROC (50-Fold Mean, Scenario A)")
    ax2.set_title("(b) Computational Efficiency: Test AUROC vs. Wall-Clock Time", fontweight="bold")
    ax2.set_ylim(0.91, 0.985)
    ax2.grid(True, linestyle="--", alpha=0.4)

    plt.tight_layout()
    fig.savefig(os.path.join(figures_dir, "fig15_runtime_param_efficiency.pdf"))
    fig.savefig(os.path.join(figures_dir, "fig15_runtime_param_efficiency.png"), dpi=300)
    plt.close(fig)
    return sub_eff


def run_all_phase6(config_path="configs/benchmark_config.yaml"):
    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)

    seed = cfg["project"]["seed"]
    results_dir = cfg["project"]["results_dir"]
    figures_dir = cfg["project"]["figures_dir"]
    df = pd.read_csv(cfg["project"]["data_path"])
    y = df["renal"].values
    scenarios = cfg["scenarios"]

    oof_df = pd.read_csv(os.path.join(results_dir, "phase4_5_oof_predictions.csv"))
    summary_df = pd.read_csv(os.path.join(results_dir, "phase4_5_summary_metrics.csv"))

    run_analysis_6a_depth(df, y, results_dir, figures_dir, seed=seed)
    run_analysis_6b_scarcity(df, y, results_dir, figures_dir, seed=seed)
    run_analysis_6c_graph_sensitivity(df, y, scenarios, results_dir, figures_dir, seed=seed)
    run_analysis_6d_robustness(df, y, results_dir, figures_dir, seed=seed)
    run_analysis_6e_calibration(oof_df, results_dir, figures_dir)
    run_analysis_6f_explainability(df, y, scenarios, results_dir, figures_dir, seed=seed)
    run_analysis_6g_failures(df, y, oof_df, results_dir, figures_dir)
    run_analysis_6h_embeddings(df, y, results_dir, figures_dir, seed=seed)
    run_analysis_6i_efficiency(summary_df, results_dir, figures_dir)
    print("All Phase 6 Analyses (a through i) completed successfully!", flush=True)


if __name__ == "__main__":
    run_all_phase6()
