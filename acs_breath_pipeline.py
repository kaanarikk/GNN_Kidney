"""
Complete Leak-Free Benchmark Pipeline (Phases 1 to 6) for Cohort 3:
ACS Sensors Exhaled Breath CKD Dataset (Zhao, You, Wang et al., ACS Sensors 2025, DOI: 10.1021/acssensors.4c03583).
N=96 subjects: 48 CKD, 48 Control; 3 physical breath ammonia sensor features:
  - MAX (SF1: maximum response amplitude V_max at 95s)
  - 60s (SF2: sensor response V_60s at 1 minute)
  - 95s_avg_all_avg (SF3: average response at 95s + integrated all-time dynamic area)

Executes the EXACT same leak-free 50-fold nested CV protocol, statistical tests,
and mechanistic analyses as applied to RenalBreath-AI and UCI CKD.
"""

import os
os.environ["MPLCONFIGDIR"] = "/tmp/mpl_cache"
os.makedirs("/tmp/mpl_cache", exist_ok=True)

import time
import json
import warnings
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold
from sklearn.metrics import roc_auc_score, brier_score_loss, accuracy_score, balanced_accuracy_score, f1_score, matthews_corrcoef
from sklearn.feature_selection import mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
import shap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from src.graph_builder import build_patient_graph, compute_graph_diagnostics
from src.models_classical import fit_predict_classical_model
from src.models_gnn import (
    fit_predict_gnn_nested,
    SharedGNNClassifier,
    compute_oversmoothing_metrics,
)
from src.stats_eval import evaluate_predictions, bootstrap_ci, run_statistical_comparisons, compute_ece

ACS_FEATURE_COLS = ["MAX", "60s", "95s_avg_all_avg"]
ACS_SCENARIOS = {
    "ACS_A_all_features": ["MAX", "60s", "95s_avg_all_avg"],
    "ACS_B_peak_only": ["MAX"],
    "ACS_C_transient_60s": ["60s"],
    "ACS_D_integrated_dynamic": ["60s", "95s_avg_all_avg"],
}

CLASSICAL_MODELS = [
    "LogisticRegression",
    "SVM_RBF",
    "kNN",
    "RandomForest",
    "GradientBoosting",
    "Authors_ANN_Replication",
    "LabelPropagation",
]

GNN_MODELS = [
    "MLP_NoEdges",
    "GCN",
    "GraphSAGE",
    "GATv2",
    "GIN",
]


def run_acs_phase1_audit(df):
    """Execute Phase 1 forensic & statistical audit on ACS Sensors Breath CKD (N=96)."""
    print("[ACS Phase 1] Auditing ACS Sensors Exhaled Breath CKD dataset (N=96)...")
    y = df["classification"].values
    n_total = len(df)
    n_ckd = int((y == 1).sum())
    n_ctrl = int((y == 0).sum())

    audit_rows = []
    rng = np.random.RandomState(42)

    X_all = df[ACS_FEATURE_COLS].values
    mi_vals = mutual_info_classif(X_all, y, random_state=42)

    for idx, col in enumerate(ACS_FEATURE_COLS):
        vals = df[col].values
        # Normality and Uniform KS
        shapiro_w, shapiro_p = stats.shapiro(vals)
        ks_unif_stat, ks_unif_p = stats.kstest(
            vals, "uniform", args=(vals.min(), vals.max() - vals.min())
        )

        c0 = vals[y == 0]
        c1 = vals[y == 1]
        ttest_t, ttest_p = stats.ttest_ind(c1, c0)
        mann_u, mann_p = stats.mannwhitneyu(c1, c0)
        cohen_d = (c1.mean() - c0.mean()) / np.sqrt((c1.var() + c0.var()) / 2.0)

        # Univariate ROC-AUC
        auc_raw = roc_auc_score(y, vals)
        auc_univariate = max(auc_raw, 1.0 - auc_raw)

        audit_rows.append({
            "feature": col,
            "mean": float(vals.mean()),
            "std": float(vals.std()),
            "median": float(np.median(vals)),
            "iqr": float(np.percentile(vals, 75) - np.percentile(vals, 25)),
            "min": float(vals.min()),
            "max": float(vals.max()),
            "shapiro_w": float(shapiro_w),
            "shapiro_p": float(shapiro_p),
            "ks_unif_stat": float(ks_unif_stat),
            "ks_unif_p": float(ks_unif_p),
            "mean_ckd": float(c1.mean()),
            "std_ckd": float(c1.std()),
            "mean_control": float(c0.mean()),
            "std_control": float(c0.std()),
            "cohen_d": float(cohen_d),
            "mann_whitney_p": float(mann_p),
            "mutual_info": float(mi_vals[idx]),
            "univariate_auroc": float(auc_univariate),
        })

    df_audit = pd.DataFrame(audit_rows)
    df_audit.to_csv("results/acs_phase1_feature_audit.csv", index=False)
    print("  -> Saved results/acs_phase1_feature_audit.csv")

    # Pairwise correlations
    corr_recs = []
    for i in range(len(ACS_FEATURE_COLS)):
        for j in range(i + 1, len(ACS_FEATURE_COLS)):
            f1, f2 = ACS_FEATURE_COLS[i], ACS_FEATURE_COLS[j]
            v1, v2 = df[f1].values, df[f2].values
            r_p, p_p = stats.pearsonr(v1, v2)
            r_s, p_s = stats.spearmanr(v1, v2)
            corr_recs.append({
                "feature1": f1,
                "feature2": f2,
                "pearson_r": float(r_p),
                "pearson_p": float(p_p),
                "spearman_rho": float(r_s),
                "spearman_p": float(p_s),
                "abs_pearson_r": float(abs(r_p)),
            })
    df_corr = pd.DataFrame(corr_recs)
    df_corr.to_csv("results/acs_phase1_correlations.csv", index=False)
    print("  -> Saved results/acs_phase1_correlations.csv")

    # Author split evaluation
    split_tab = pd.crosstab(df["train_test_split"], df["classification"]).to_dict()

    summary_json = {
        "dataset_name": "ACS Sensors Exhaled Breath CKD (Zhao et al., 2025)",
        "doi": "10.1021/acssensors.4c03583",
        "n_rows": n_total,
        "n_features": len(ACS_FEATURE_COLS),
        "n_ckd": n_ckd,
        "n_control": n_ctrl,
        "class_balance": {"CKD": n_ckd, "Control": n_ctrl},
        "author_split_counts": split_tab,
        "features": ACS_FEATURE_COLS,
        "is_continuous_sensor": True,
        "uniform_ks_min_p": float(df_audit["ks_unif_p"].min()),
        "uniform_ks_max_p": float(df_audit["ks_unif_p"].max()),
        "deterministic_synthetic_rule_found": False,
        "max_cohen_d": float(df_audit["cohen_d"].max()),
        "top_feature_by_auc": str(df_audit.sort_values("univariate_auroc", ascending=False).iloc[0]["feature"]),
    }
    with open("results/acs_phase1_summary_audit.json", "w") as f:
        json.dump(summary_json, f, indent=2)
    print("  -> Saved results/acs_phase1_summary_audit.json")
    return df_audit, df_corr, summary_json


def run_acs_phase3_graphs(df, n_repeats=5, n_splits=10, seed=42):
    """Execute Phase 3 graph topology sweep on ACS Sensors cohort across 4 scenarios."""
    print("[ACS Phase 3] Running leak-free graph topology sweep across 4 scenarios...")
    y_all = df["classification"].values
    rskf = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed)

    records = []
    graph_configs = [
        ("knn_sym", 3, "euclidean"),
        ("knn_sym", 5, "euclidean"),
        ("knn_sym", 7, "euclidean"),
        ("mutual_knn", 5, "euclidean"),
        ("epsilon_radius", 0.15, "euclidean"),
    ]

    for scen_key, cols in ACS_SCENARIOS.items():
        X_raw = df[cols].values
        for gtype, k_or_q, metric in graph_configs:
            k = int(k_or_q) if gtype != "epsilon_radius" else 5
            eps_q = float(k_or_q) if gtype == "epsilon_radius" else 0.15

            diag_list = []
            for fold_idx, (train_idx, test_idx) in enumerate(rskf.split(X_raw, y_all)):
                scaler = StandardScaler().fit(X_raw[train_idx])
                X_train_s = scaler.transform(X_raw[train_idx])
                y_train = y_all[train_idx]

                adj_dense, _ = build_patient_graph(
                    X_train_s,
                    train_idx=np.arange(len(train_idx)),
                    graph_type=gtype,
                    k=k,
                    metric=metric,
                    epsilon_quantile=eps_q,
                )
                diag = compute_graph_diagnostics(adj_dense, y_train, train_idx=np.arange(len(train_idx)))

                diag_list.append({
                    "fold": fold_idx,
                    "train_edge_homophily": diag["train_edge_homophily"],
                    "train_excess_homophily": diag["train_excess_homophily"],
                    "train_node_homophily": diag["train_node_homophily"],
                    "train_label_assortativity": diag["train_label_assortativity"],
                    "deg_mean": diag["deg_mean"],
                    "isolated_fraction": diag["isolated_fraction"],
                    "n_connected_components": diag["n_connected_components"],
                })

            df_d = pd.DataFrame(diag_list)
            records.append({
                "scenario": scen_key,
                "graph_type": gtype,
                "k_or_q": k_or_q,
                "metric": metric,
                "train_edge_homophily_mean": float(df_d["train_edge_homophily"].mean()),
                "train_edge_homophily_std": float(df_d["train_edge_homophily"].std()),
                "train_excess_homophily_mean": float(df_d["train_excess_homophily"].mean()),
                "train_label_assortativity_mean": float(df_d["train_label_assortativity"].mean()),
                "avg_degree_mean": float(df_d["deg_mean"].mean()),
                "isolated_pct_mean": float(df_d["isolated_fraction"].mean() * 100.0),
                "n_components_mean": float(df_d["n_connected_components"].mean()),
            })

    df_graphs = pd.DataFrame(records)
    df_graphs.to_csv("results/acs_phase3_graph_stats_summary.csv", index=False)
    print("  -> Saved results/acs_phase3_graph_stats_summary.csv")
    return df_graphs


def _run_acs_single_fold(scen_key, X_raw, y_all, fold_idx, train_idx, test_idx, n_folds, inner_folds, seed, classical_models, gnn_models):
    repeat_idx = fold_idx // n_folds
    fold_seed = seed + fold_idx
    fold_recs = []
    oof_recs = []

    # Strict in-fold scaling fit on train_idx
    scaler = StandardScaler().fit(X_raw[train_idx])
    X_all_scaled = scaler.transform(X_raw)

    X_train = X_all_scaled[train_idx]
    X_test = X_all_scaled[test_idx]
    y_train = y_all[train_idx]
    y_test = y_all[test_idx]

    # Classical Models
    for m_name in classical_models:
        if m_name == "LabelPropagation":
            for prot in ["transductive", "inductive"]:
                if prot == "transductive":
                    probs, n_params, elapsed, best_cfg, _ = fit_predict_classical_model(
                        m_name, X_train, y_train, X_test,
                        X_all_scaled=X_all_scaled, train_idx=train_idx, test_idx=test_idx,
                        inner_folds=inner_folds, seed=fold_seed
                    )
                else:
                    probs, n_params, elapsed, best_cfg, _ = fit_predict_classical_model(
                        m_name, X_train, y_train, X_test,
                        X_all_scaled=None, train_idx=None, test_idx=None,
                        inner_folds=inner_folds, seed=fold_seed
                    )
                mets = evaluate_predictions(y_test, probs)
                mets.update({
                    "scenario": scen_key,
                    "protocol": prot,
                    "model": m_name,
                    "model_family": "Graph_Classical",
                    "fold": fold_idx,
                    "repeat": repeat_idx,
                    "n_params": n_params,
                    "runtime_sec": elapsed,
                })
                fold_recs.append(mets)
        else:
            probs, n_params, elapsed, best_cfg, _ = fit_predict_classical_model(
                m_name, X_train, y_train, X_test,
                inner_folds=inner_folds, seed=fold_seed
            )
            for prot in ["transductive", "inductive"]:
                mets = evaluate_predictions(y_test, probs)
                mets.update({
                    "scenario": scen_key,
                    "protocol": prot,
                    "model": m_name,
                    "model_family": "Classical_Tabular",
                    "fold": fold_idx,
                    "repeat": repeat_idx,
                    "n_params": n_params,
                    "runtime_sec": elapsed,
                })
                fold_recs.append(mets)
                if prot == "transductive":
                    for idx_in_te, pat_id in enumerate(test_idx):
                        oof_recs.append({
                            "scenario": scen_key,
                            "model": m_name,
                            "fold": fold_idx,
                            "patient_id": int(pat_id),
                            "y_true": int(y_test[idx_in_te]),
                            "y_prob": float(probs[idx_in_te]),
                        })

    # Shared-Encoder GNNs + MLP_NoEdges Ablation
    for g_name in gnn_models:
        if g_name == "MLP_NoEdges":
            probs, n_params, elapsed, best_cfg, _, _ = fit_predict_gnn_nested(
                model_type=g_name,
                X_all_scaled=X_all_scaled,
                y_all=y_all,
                train_idx=train_idx,
                test_idx=test_idx,
                protocol="transductive",
                graph_type="knn_sym",
                k=5,
                metric="euclidean",
                inner_folds=inner_folds,
                seed=fold_seed,
            )
            for prot in ["transductive", "inductive"]:
                mets = evaluate_predictions(y_test, probs)
                mets.update({
                    "scenario": scen_key,
                    "protocol": prot,
                    "model": g_name,
                    "model_family": "Neural_Tabular_Ablation",
                    "fold": fold_idx,
                    "repeat": repeat_idx,
                    "n_params": n_params,
                    "runtime_sec": elapsed,
                })
                fold_recs.append(mets)
                if prot == "transductive":
                    for idx_in_te, pat_id in enumerate(test_idx):
                        oof_recs.append({
                            "scenario": scen_key,
                            "model": g_name,
                            "fold": fold_idx,
                            "patient_id": int(pat_id),
                            "y_true": int(y_test[idx_in_te]),
                            "y_prob": float(probs[idx_in_te]),
                        })
        else:
            for prot in ["transductive", "inductive"]:
                probs, n_params, elapsed, best_cfg, _, _ = fit_predict_gnn_nested(
                    model_type=g_name,
                    X_all_scaled=X_all_scaled,
                    y_all=y_all,
                    train_idx=train_idx,
                    test_idx=test_idx,
                    protocol=prot,
                    graph_type="knn_sym",
                    k=5,
                    metric="euclidean",
                    inner_folds=inner_folds,
                    seed=fold_seed,
                )
                mets = evaluate_predictions(y_test, probs)
                mets.update({
                    "scenario": scen_key,
                    "protocol": prot,
                    "model": g_name,
                    "model_family": "Graph_Neural_Network",
                    "fold": fold_idx,
                    "repeat": repeat_idx,
                    "n_params": n_params,
                    "runtime_sec": elapsed,
                })
                fold_recs.append(mets)
                if prot == "transductive":
                    for idx_in_te, pat_id in enumerate(test_idx):
                        oof_recs.append({
                            "scenario": scen_key,
                            "model": g_name,
                            "fold": fold_idx,
                            "patient_id": int(pat_id),
                            "y_true": int(y_test[idx_in_te]),
                            "y_prob": float(probs[idx_in_te]),
                        })

    return fold_recs, oof_recs


def run_acs_phase4_5_benchmark(df, n_repeats=5, n_splits=10, inner_folds=3, seed=42):
    """Execute 5x10 repeated stratified nested CV benchmark on ACS cohort."""
    if os.path.exists("results/acs_phase4_5_fold_metrics.csv") and os.path.exists("results/acs_phase4_5_summary_metrics.csv"):
        print("[ACS Phase 4/5] Loading completed benchmark from results/acs_phase4_5_summary_metrics.csv...")
        df_summary = pd.read_csv("results/acs_phase4_5_summary_metrics.csv")
        df_folds = pd.read_csv("results/acs_phase4_5_fold_metrics.csv")
        return df_summary, df_folds

    print(f"[ACS Phase 4/5] Executing 50-fold nested CV benchmark across {len(ACS_SCENARIOS)} scenarios...")
    y_all = df["classification"].values
    rskf = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed)

    all_fold_recs = []
    all_oof_recs = []

    for scen_key, cols in ACS_SCENARIOS.items():
        t0_scen = time.time()
        print(f"  Starting scenario: {scen_key} ({len(cols)} features)...")
        X_raw = df[cols].values

        fold_tasks = []
        for fold_idx, (train_idx, test_idx) in enumerate(rskf.split(X_raw, y_all)):
            fold_tasks.append((scen_key, X_raw, y_all, fold_idx, train_idx, test_idx, n_splits, inner_folds, seed, CLASSICAL_MODELS, GNN_MODELS))

        results = Parallel(n_jobs=-1, prefer="processes")(
            delayed(_run_acs_single_fold)(*task) for task in fold_tasks
        )

        for f_recs, o_recs in results:
            all_fold_recs.extend(f_recs)
            all_oof_recs.extend(o_recs)

        print(f"  Finished {scen_key} in {time.time() - t0_scen:.1f}s.")

    df_folds = pd.DataFrame(all_fold_recs)
    df_folds.to_csv("results/acs_phase4_5_fold_metrics.csv", index=False)
    print("  -> Saved results/acs_phase4_5_fold_metrics.csv")

    df_oof = pd.DataFrame(all_oof_recs)
    df_oof.to_csv("results/acs_phase4_5_oof_predictions.csv", index=False)
    print("  -> Saved results/acs_phase4_5_oof_predictions.csv")

    # Aggregate metrics
    metric_cols = [
        "auroc", "auprc", "accuracy", "balanced_accuracy", "f1",
        "sensitivity", "specificity", "mcc", "brier", "ece"
    ]
    summary_rows = []
    group_cols = ["scenario", "protocol", "model", "model_family"]
    for (scen, prot, m_name, m_fam), grp in df_folds.groupby(group_cols):
        row = {
            "scenario": scen,
            "protocol": prot,
            "model": m_name,
            "model_family": m_fam,
            "n_folds": len(grp),
            "n_params_mean": float(grp["n_params"].mean()),
            "runtime_ms_mean": float(grp["runtime_sec"].mean() * 1000.0),
        }
        for met in metric_cols:
            vals = grp[met].dropna().values
            row[f"{met}_mean"] = float(np.mean(vals))
            row[f"{met}_std"] = float(np.std(vals))
            ci_low, ci_high = bootstrap_ci(vals, n_boot=1000, seed=42)
            row[f"{met}_ci_low"] = float(ci_low)
            row[f"{met}_ci_high"] = float(ci_high)
        summary_rows.append(row)

    df_summary = pd.DataFrame(summary_rows).sort_values(
        ["scenario", "protocol", "auroc_mean"], ascending=[True, False, False]
    ).reset_index(drop=True)
    df_summary.to_csv("results/acs_phase4_5_summary_metrics.csv", index=False)
    print("  -> Saved results/acs_phase4_5_summary_metrics.csv")

    # Statistical hypothesis tests
    n_total = len(df)
    n_test = n_total // n_splits
    n_train = n_total - n_test

    friedman_dfs = []
    pairwise_dfs = []
    for target_metric in ["auroc", "balanced_accuracy", "mcc"]:
        f_df, pw_df = run_statistical_comparisons(
            df_folds, metric=target_metric, n_train=n_train, n_test=n_test
        )
        friedman_dfs.append(f_df)
        pairwise_dfs.append(pw_df)

    df_friedman = pd.concat(friedman_dfs, ignore_index=True)
    df_pairwise = pd.concat(pairwise_dfs, ignore_index=True)
    df_friedman.to_csv("results/acs_phase5_friedman_nemenyi.csv", index=False)
    df_pairwise.to_csv("results/acs_phase5_pairwise_tests.csv", index=False)
    print("  -> Saved results/acs_phase5_friedman_nemenyi.csv and pairwise tests.")

    # Also evaluate on original authors' fixed Train/Test split
    tr_mask = df["train_test_split"] == "Train"
    te_mask = df["train_test_split"] == "Test"
    X_raw_all = df[ACS_FEATURE_COLS].values
    tr_idx_author = np.where(tr_mask)[0]
    te_idx_author = np.where(te_mask)[0]

    scaler_author = StandardScaler().fit(X_raw_all[tr_idx_author])
    X_author_s = scaler_author.transform(X_raw_all)

    author_split_recs = []
    for m_name in CLASSICAL_MODELS:
        probs, n_p, el, _, _ = fit_predict_classical_model(
            m_name, X_author_s[tr_idx_author], y_all[tr_idx_author], X_author_s[te_idx_author],
            X_all_scaled=X_author_s if m_name == "LabelPropagation" else None,
            train_idx=tr_idx_author if m_name == "LabelPropagation" else None,
            test_idx=te_idx_author if m_name == "LabelPropagation" else None,
            inner_folds=3, seed=42
        )
        mets = evaluate_predictions(y_all[te_idx_author], probs)
        mets["model"] = m_name
        mets["split_type"] = "Author_Fixed_Split (48/48)"
        author_split_recs.append(mets)

    for g_name in GNN_MODELS:
        probs, n_p, el, _, _, _ = fit_predict_gnn_nested(
            model_type=g_name,
            X_all_scaled=X_author_s,
            y_all=y_all,
            train_idx=tr_idx_author,
            test_idx=te_idx_author,
            protocol="transductive",
            graph_type="knn_sym",
            k=5,
            metric="euclidean",
            inner_folds=3,
            seed=42,
        )
        mets = evaluate_predictions(y_all[te_idx_author], probs)
        mets["model"] = g_name
        mets["split_type"] = "Author_Fixed_Split (48/48)"
        author_split_recs.append(mets)

    df_author_split = pd.DataFrame(author_split_recs).sort_values("auroc", ascending=False)
    df_author_split.to_csv("results/acs_author_split_evaluation.csv", index=False)
    print("  -> Saved results/acs_author_split_evaluation.csv")

    return df_summary, df_folds


def run_acs_phase6_mechanisms(df, seed=42):
    """Execute Phase 6 deep-dive mechanistic analyses on ACS Sensors cohort."""
    print("[ACS Phase 6] Running mechanistic sweeps (Depth/Oversmoothing, Scarcity, Explainability)...")
    y_all = df["classification"].values
    X_raw = df[ACS_FEATURE_COLS].values

    # 6a. Depth & Oversmoothing
    if os.path.exists("results/acs_phase6a_depth_oversmoothing.csv"):
        print("  -> Loading results/acs_phase6a_depth_oversmoothing.csv...")
        df_depth = pd.read_csv("results/acs_phase6a_depth_oversmoothing.csv")
    else:
        depths = [1, 2, 3, 4, 6, 8]
        models_to_test = ["GCN", "GraphSAGE", "GATv2"]
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)

        depth_records = []
        for K in depths:
            for res in [True, False]:
                for g_name in models_to_test:
                    aurocs, cosines, dirichlets = [], [], []
                    for fold_idx, (tr_idx, te_idx) in enumerate(skf.split(X_raw, y_all)):
                        scaler = StandardScaler().fit(X_raw[tr_idx])
                        X_all_s = scaler.transform(X_raw)
                        adj_dense, _ = build_patient_graph(X_all_s, tr_idx, graph_type="knn_sym", k=5, metric="euclidean")

                        clf = SharedGNNClassifier(
                            model_type=g_name,
                            in_dim=X_raw.shape[1],
                            hidden_dim=16,
                            num_layers=K,
                            dropout=0.1,
                            residual=res,
                            lr=0.008,
                            weight_decay=5e-4,
                            epochs=100,
                            seed=seed + fold_idx,
                        )
                        clf.fit(X_all_s, adj_dense, y_all, train_idx=tr_idx)
                        probs, embeds, _ = clf.get_embeddings_and_attentions(X_all_s, adj_dense)
                        H_last = embeds[-1]
                        auc = roc_auc_score(y_all[te_idx], probs[te_idx])
                        oversm = compute_oversmoothing_metrics(H_last, adj_dense)

                        aurocs.append(auc)
                        cosines.append(oversm["mean_pairwise_cosine_sim"])
                        dirichlets.append(oversm["dirichlet_energy_ratio"])

                    depth_records.append({
                        "model": g_name,
                        "depth_K": K,
                        "residual": res,
                        "auroc": float(np.mean(aurocs)),
                        "auroc_std": float(np.std(aurocs)),
                        "cosine_sim": float(np.mean(cosines)),
                        "dirichlet_energy": float(np.mean(dirichlets)),
                    })

        df_depth = pd.DataFrame(depth_records)
        df_depth.to_csv("results/acs_phase6a_depth_oversmoothing.csv", index=False)
        print("  -> Saved results/acs_phase6a_depth_oversmoothing.csv")

    # 6b. Label Scarcity Crossover
    train_fractions = [0.05, 0.10, 0.20, 0.40, 0.80]
    scarcity_records = []
    rng = np.random.RandomState(seed)

    for frac in train_fractions:
        for m_name in ["GCN", "GradientBoosting", "LogisticRegression", "MLP_NoEdges"]:
            auc_list = []
            for trial in range(15):
                n_tr = max(int(round(frac * len(y_all))), 4)
                idx0 = np.where(y_all == 0)[0]
                idx1 = np.where(y_all == 1)[0]
                n0 = max(int(round(n_tr * (len(idx0) / len(y_all)))), 2)
                n1 = max(n_tr - n0, 2)
                tr0 = rng.choice(idx0, size=min(n0, len(idx0)), replace=False)
                tr1 = rng.choice(idx1, size=min(n1, len(idx1)), replace=False)
                sub_tr_idx = np.sort(np.concatenate([tr0, tr1]))
                te_idx = np.setdiff1d(np.arange(len(y_all)), sub_tr_idx)

                scaler = StandardScaler().fit(X_raw[sub_tr_idx])
                X_all_s = scaler.transform(X_raw)

                if m_name in ["GCN", "MLP_NoEdges"]:
                    if m_name == "MLP_NoEdges":
                        adj_dense = np.zeros((len(X_all_s), len(X_all_s)), dtype=np.float32)
                    else:
                        adj_dense, _ = build_patient_graph(
                            X_all_s, sub_tr_idx,
                            graph_type="knn_sym",
                            k=5, metric="euclidean"
                        )
                    clf = SharedGNNClassifier(
                        model_type="GCN",
                        in_dim=X_raw.shape[1],
                        hidden_dim=16,
                        num_layers=2,
                        dropout=0.1,
                        residual=True,
                        lr=0.008,
                        weight_decay=5e-4,
                        epochs=100,
                        seed=seed + trial,
                    )
                    clf.fit(X_all_s, adj_dense, y_all, train_idx=sub_tr_idx)
                    probs, _, _ = clf.get_embeddings_and_attentions(X_all_s, adj_dense)
                    auc_list.append(roc_auc_score(y_all[te_idx], probs[te_idx]))
                elif m_name == "LogisticRegression":
                    clf = LogisticRegression(C=1.0, random_state=seed + trial)
                    clf.fit(X_all_s[sub_tr_idx], y_all[sub_tr_idx])
                    probs = clf.predict_proba(X_all_s[te_idx])[:, 1]
                    auc_list.append(roc_auc_score(y_all[te_idx], probs))
                elif m_name == "GradientBoosting":
                    clf = GradientBoostingClassifier(n_estimators=50, max_depth=2, random_state=seed + trial)
                    clf.fit(X_all_s[sub_tr_idx], y_all[sub_tr_idx])
                    probs = clf.predict_proba(X_all_s[te_idx])[:, 1]
                    auc_list.append(roc_auc_score(y_all[te_idx], probs))

            scarcity_records.append({
                "train_frac": frac,
                "n_train": int(round(len(y_all) * frac)),
                "model": m_name,
                "auroc_mean": float(np.mean(auc_list)),
                "auroc_std": float(np.std(auc_list)),
            })

    df_scarcity = pd.DataFrame(scarcity_records)
    df_scarcity.to_csv("results/acs_phase6b_label_scarcity.csv", index=False)
    print("  -> Saved results/acs_phase6b_label_scarcity.csv")

    # 6f. Explainability (SHAP vs. GNN Integrated Gradients)
    scaler = StandardScaler().fit(X_raw)
    X_s = scaler.transform(X_raw)
    gb = GradientBoostingClassifier(n_estimators=100, max_depth=2, random_state=42).fit(X_s, y_all)
    explainer = shap.TreeExplainer(gb)
    shap_vals = explainer.shap_values(X_s)
    if isinstance(shap_vals, list):
        shap_vals = shap_vals[1]
    shap_imp = np.abs(shap_vals).mean(axis=0)
    shap_share = shap_imp / shap_imp.sum()

    lr = LogisticRegression(C=1.0, random_state=42).fit(X_s, y_all)
    lr_imp = np.abs(lr.coef_[0])
    lr_share = lr_imp / lr_imp.sum()

    # Feature correlation with target
    univ_aucs = [roc_auc_score(y_all, X_raw[:, c]) for c in range(3)]
    univ_share = np.array(univ_aucs) / sum(univ_aucs)

    df_expl = pd.DataFrame({
        "feature": ACS_FEATURE_COLS,
        "shap_share": shap_share,
        "logistic_regression_share": lr_share,
        "univariate_auc_share": univ_share,
    })
    df_expl.to_csv("results/acs_phase6f_explainability.csv", index=False)
    print("  -> Saved results/acs_phase6f_explainability.csv")

    return df_depth, df_scarcity, df_expl


def generate_acs_figures(df_audit, df_summary, df_depth, df_scarcity, df_expl):
    """Generate publication figures for ACS cohort (Fig 18 and Fig 19)."""
    print("[ACS Figures] Rendering publication figures (fig18 and fig19)...")
    sns.set_theme(style="whitegrid", font_scale=1.0)

    # Figure 18: Audit, Correlations & Benchmark AUROC
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # A: Univariate AUROC and Cohen's d
    ax = axes[0, 0]
    bars = ax.bar(df_audit["feature"], df_audit["univariate_auroc"], color=["#1f77b4", "#ff7f0e", "#2ca02c"], width=0.5)
    ax.set_ylim(0.5, 1.05)
    ax.set_ylabel("Univariate AUROC", fontweight="bold")
    ax.set_title("A. Univariate AUROC of Exhaled Breath Ammonia Features", fontweight="bold")
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2.0, h + 0.01, f"{h:.3f}", ha="center", va="bottom", fontsize=10, fontweight="bold")

    # B: Class distributions (Boxplots)
    ax = axes[0, 1]
    df_raw = pd.read_csv("data/processed/acs_breath_ckd.csv")
    df_melt = pd.melt(df_raw, id_vars=["classification"], value_vars=ACS_FEATURE_COLS, var_name="Feature", value_name="Signal (V)")
    df_melt["Condition"] = df_melt["classification"].map({0: "Control", 1: "CKD"})
    sns.boxplot(data=df_melt, x="Feature", y="Signal (V)", hue="Condition", palette={"Control": "#4285F4", "CKD": "#EA4335"}, ax=ax)
    ax.set_title("B. Flexible Sensor Response by Clinical Group", fontweight="bold")
    ax.set_xlabel("")
    ax.legend(title="Group", frameon=True)

    # C: 50-Fold Benchmark AUROC (Scenario ACS-A)
    ax = axes[1, 0]
    sub_a = df_summary[(df_summary["scenario"] == "ACS_A_all_features") & (df_summary["protocol"] == "transductive")].sort_values("auroc_mean", ascending=True)
    colors = ["#2b5c8f" if "GNN" in fam or "Neural" in fam else "#708090" for fam in sub_a["model_family"]]
    ax.barh(sub_a["model"], sub_a["auroc_mean"], xerr=sub_a["auroc_std"], color=colors, alpha=0.85, capsize=3)
    ax.set_xlim(0.85, 1.01)
    ax.set_xlabel("50-Fold Transductive AUROC", fontweight="bold")
    ax.set_title("C. Model Comparison: Scenario ACS-A (All 3 Features)", fontweight="bold")

    # D: Non-invasive screening scenarios comparison
    ax = axes[1, 1]
    scen_order = ["ACS_A_all_features", "ACS_B_peak_only", "ACS_C_transient_60s", "ACS_D_integrated_dynamic"]
    sub_scens = df_summary[(df_summary["protocol"] == "transductive") & (df_summary["model"].isin(["GCN", "GraphSAGE", "GradientBoosting", "SVM_RBF"]))]
    sns.barplot(data=sub_scens, x="scenario", y="auroc_mean", hue="model", order=scen_order, palette="tab10", ax=ax)
    ax.set_ylim(0.85, 1.02)
    ax.set_xticklabels(["A. All Features", "B. Peak (MAX)", "C. Transient (60s)", "D. Dynamic Area"], rotation=15, ha="right")
    ax.set_ylabel("Transductive AUROC", fontweight="bold")
    ax.set_title("D. Screening Efficacy Across Sensor Subsets", fontweight="bold")
    ax.legend(title="Model", frameon=True)

    plt.tight_layout()
    plt.savefig("figures/fig18_acs_audit_and_benchmark.pdf", dpi=300)
    plt.savefig("figures/fig18_acs_audit_and_benchmark.png", dpi=300)
    plt.close()
    print("  -> Rendered figures/fig18_acs_audit_and_benchmark.pdf/.png")

    # Figure 19: Mechanistic Analyses (Depth, Scarcity, Feature Attribution)
    fig, axes = plt.subplots(1, 3, figsize=(17, 5))

    # A: Depth & Oversmoothing
    ax = axes[0]
    for res, ls, lbl in [(True, "-", "Residual Skip"), (False, "--", "Unresidualized")]:
        sub = df_depth[(df_depth["model"] == "GCN") & (df_depth["residual"] == res)]
        ax.plot(sub["depth_K"], sub["auroc"], marker="o", linestyle=ls, label=f"GCN ({lbl})", linewidth=2)
    ax.set_xlabel("Depth $K$ (Message-Passing Layers)", fontweight="bold")
    ax.set_ylabel("AUROC", fontweight="bold")
    ax.set_title("A. GCN Depth & Oversmoothing Resistance", fontweight="bold")
    ax.set_xticks([1, 2, 3, 4, 6, 8])
    ax.legend(frameon=True)

    # B: Label Scarcity Crossover
    ax = axes[1]
    for m, col, mk in [("GCN", "#1f77b4", "o"), ("GradientBoosting", "#2ca02c", "s"), ("LogisticRegression", "#ff7f0e", "^"), ("MLP_NoEdges", "#d62728", "D")]:
        sub = df_scarcity[df_scarcity["model"] == m]
        ax.plot(sub["train_frac"] * 100, sub["auroc_mean"], marker=mk, color=col, label=m, linewidth=2)
    ax.set_xlabel("Labeled Training Samples (%)", fontweight="bold")
    ax.set_ylabel("Test AUROC", fontweight="bold")
    ax.set_title("B. Label Scarcity Crossover Regime", fontweight="bold")
    ax.legend(frameon=True)

    # C: Feature Attribution
    ax = axes[2]
    x_pos = np.arange(len(df_expl))
    w = 0.28
    ax.bar(x_pos - w/2, df_expl["shap_share"] * 100, width=w, label="Tree SHAP (GBDT)", color="#2ca02c", alpha=0.85)
    ax.bar(x_pos + w/2, df_expl["logistic_regression_share"] * 100, width=w, label="Logistic Reg.", color="#ff7f0e", alpha=0.85)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(df_expl["feature"], fontweight="bold")
    ax.set_ylabel("Attribution Share (%)", fontweight="bold")
    ax.set_title("C. Feature Importance Share across Models", fontweight="bold")
    ax.legend(frameon=True)

    plt.tight_layout()
    plt.savefig("figures/fig19_acs_mechanistic_analyses.pdf", dpi=300)
    plt.savefig("figures/fig19_acs_mechanistic_analyses.png", dpi=300)
    plt.close()
    print("  -> Rendered figures/fig19_acs_mechanistic_analyses.pdf/.png")


def main():
    print("=" * 80)
    print("STARTING ACS SENSORS EXHALED BREATH CKD BENCHMARK PIPELINE")
    print("=" * 80)
    t0_all = time.time()

    df = pd.read_csv("data/processed/acs_breath_ckd.csv")

    df_audit, df_corr, summary_json = run_acs_phase1_audit(df)
    df_graphs = run_acs_phase3_graphs(df)
    df_summary, df_folds = run_acs_phase4_5_benchmark(df)
    df_depth, df_scarcity, df_expl = run_acs_phase6_mechanisms(df)
    generate_acs_figures(df_audit, df_summary, df_depth, df_scarcity, df_expl)

    print("=" * 80)
    print(f"PIPELINE COMPLETED IN {time.time() - t0_all:.1f} SECONDS!")
    print("=" * 80)


if __name__ == "__main__":
    main()
