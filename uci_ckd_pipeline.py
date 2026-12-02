"""
Complete Leak-Free Benchmark Pipeline (Phases 1 to 6) for Dataset 2:
UCI Chronic Kidney Disease Cohort (Rubini et al., 2015; N=400: 250 CKD, 150 Control, 24 features).
Executes the EXACT same protocol, models, statistical tests, and mechanistic analyses
as applied to RenalBreath-AI, with strict in-fold median imputation + standardization.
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
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold
from sklearn.metrics import roc_auc_score, brier_score_loss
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

UCI_COLS = [
    "age", "bp", "sg", "al", "su", "rbc", "pc", "pcc", "ba",
    "bgr", "bu", "sc", "sod", "pot", "hemo", "pcv", "wbcc", "rbcc",
    "htn", "dm", "cad", "appet", "pe", "ane", "class"
]

UCI_FEATURE_COLS = UCI_COLS[:-1]

UCI_SCENARIOS = {
    "UCI_A_all_features": [
        "age", "bp", "sg", "al", "su", "rbc", "pc", "pcc", "ba",
        "bgr", "bu", "sc", "sod", "pot", "hemo", "pcv", "wbcc", "rbcc",
        "htn", "dm", "cad", "appet", "pe", "ane"
    ],
    "UCI_B_non_invasive": [
        "age", "bp", "htn", "dm", "cad", "appet", "pe", "ane"
    ],
    "UCI_C_no_sc_bu": [
        "age", "bp", "sg", "al", "su", "rbc", "pc", "pcc", "ba",
        "bgr", "sod", "pot", "hemo", "pcv", "wbcc", "rbcc",
        "htn", "dm", "cad", "appet", "pe", "ane"
    ],
    "UCI_D_serum_only": [
        "sc", "bu"
    ],
}


def load_and_clean_uci_ckd(
    arff_path="data/raw/uci_ckd/Chronic_Kidney_Disease/chronic_kidney_disease_full.arff",
    out_csv="data/processed/uci_ckd_400.csv",
):
    """Parse UCI CKD ARFF into clean numerical/binary DataFrame with NaN for '?'."""
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    with open(arff_path, "r", errors="ignore") as f:
        lines = f.readlines()

    data_started = False
    rows = []
    for line in lines:
        s = line.strip()
        if not s or s.startswith("%"):
            continue
        if s.lower().startswith("@data"):
            data_started = True
            continue
        if not data_started:
            continue
        parts = [p.strip().strip("'").strip('"') for p in s.split(",")]
        parts = [p for p in parts if p != "" or len(parts) == 25]
        if len(parts) > 25:
            parts = parts[:25]
        if len(parts) == 25:
            rows.append(parts)

    df_raw = pd.DataFrame(rows, columns=UCI_COLS)

    # Map binary nominal features to {0.0, 1.0, np.nan}
    binary_maps = {
        "rbc": {"normal": 0.0, "abnormal": 1.0},
        "pc": {"normal": 0.0, "abnormal": 1.0},
        "pcc": {"notpresent": 0.0, "present": 1.0},
        "ba": {"notpresent": 0.0, "present": 1.0},
        "htn": {"no": 0.0, "yes": 1.0},
        "dm": {"no": 0.0, "yes": 1.0},
        "cad": {"no": 0.0, "yes": 1.0},
        "appet": {"good": 0.0, "poor": 1.0},
        "pe": {"no": 0.0, "yes": 1.0},
        "ane": {"no": 0.0, "yes": 1.0},
    }

    df = pd.DataFrame()
    for c in UCI_FEATURE_COLS:
        if c in binary_maps:
            df[c] = df_raw[c].str.lower().map(binary_maps[c]).astype(float)
        else:
            s_clean = df_raw[c].replace("?", np.nan)
            df[c] = pd.to_numeric(s_clean, errors="coerce").astype(float)

    df["class"] = df_raw["class"].str.lower().map({"notckd": 0, "ckd": 1}).astype(int)
    df.to_csv(out_csv, index=False)
    return df


def run_uci_phase1_audit(df):
    """Execute Phase 1 forensic & statistical audit on UCI CKD (N=400)."""
    print("[UCI Phase 1] Auditing UCI Chronic Kidney Disease dataset (N=400)...")
    y = df["class"].values
    n_total = len(df)
    n_ckd = int((y == 1).sum())
    n_ctrl = int((y == 0).sum())

    audit_rows = []
    rng = np.random.RandomState(42)

    # For MI calculation, impute with median globally ONLY for exploratory MI description
    X_imp_all = SimpleImputer(strategy="median").fit_transform(df[UCI_FEATURE_COLS].values)
    mi_vals = mutual_info_classif(X_imp_all, y, random_state=42)

    for idx, col in enumerate(UCI_FEATURE_COLS):
        vals = df[col].values
        mask = ~np.isnan(vals)
        v_valid = vals[mask]
        y_valid = y[mask]
        v0 = v_valid[y_valid == 0]
        v1 = v_valid[y_valid == 1]

        miss_cnt = int(np.isnan(vals).sum())
        miss_pct = 100.0 * miss_cnt / n_total

        mean0, sd0 = float(np.mean(v0)), float(np.std(v0, ddof=1))
        mean1, sd1 = float(np.mean(v1)), float(np.std(v1, ddof=1))
        pooled_sd = np.sqrt(((len(v0) - 1) * sd0 ** 2 + (len(v1) - 1) * sd1 ** 2) / max(len(v0) + len(v1) - 2, 1))
        cohen_d = float((mean1 - mean0) / pooled_sd) if pooled_sd > 1e-12 else 0.0

        u_stat, mw_p = stats.mannwhitneyu(v1, v0, alternative="two-sided")
        raw_auc = roc_auc_score(y_valid, v_valid)
        pol_auc = max(raw_auc, 1.0 - raw_auc)
        direction = "+" if raw_auc >= 0.5 else "-"

        # Bootstrap CI on valid rows
        boot_aucs = []
        for _ in range(500):
            b_idx = rng.choice(len(y_valid), size=len(y_valid), replace=True)
            if len(np.unique(y_valid[b_idx])) < 2:
                continue
            b_a = roc_auc_score(y_valid[b_idx], v_valid[b_idx])
            boot_aucs.append(max(b_a, 1.0 - b_a))
        ci_low, ci_high = np.percentile(boot_aucs, [2.5, 97.5])

        _, shapiro_p = stats.shapiro(v_valid)

        audit_rows.append({
            "feature": col,
            "missing_count": miss_cnt,
            "missing_pct": miss_pct,
            "obs_min": float(np.min(v_valid)),
            "obs_max": float(np.max(v_valid)),
            "ctrl_mean": mean0,
            "ctrl_sd": sd0,
            "ckd_mean": mean1,
            "ckd_sd": sd1,
            "cohen_d": cohen_d,
            "mw_p": float(mw_p),
            "mi_bits": float(mi_vals[idx]),
            "univariate_auroc": float(pol_auc),
            "auroc_ci_low": float(ci_low),
            "auroc_ci_high": float(ci_high),
            "direction": direction,
            "shapiro_p": float(shapiro_p),
        })

    df_audit = pd.DataFrame(audit_rows).sort_values("univariate_auroc", ascending=False).reset_index(drop=True)
    # Benjamini-Hochberg FDR
    pvals = df_audit["mw_p"].values
    ranks = np.argsort(np.argsort(pvals)) + 1
    qvals = np.minimum(1.0, pvals * len(pvals) / ranks)
    df_audit["mw_q_fdr"] = qvals
    df_audit.to_csv("results/uci_phase1_feature_audit.csv", index=False)

    # Check physiological pairwise correlations (pairwise complete observations)
    corr_mat = df[UCI_FEATURE_COLS].corr(method="pearson")
    corr_mat.to_csv("results/uci_phase1_correlations.csv")

    summary_json = {
        "n_samples": int(n_total),
        "n_ckd": int(n_ckd),
        "n_ctrl": int(n_ctrl),
        "n_features": len(UCI_FEATURE_COLS),
        "complete_cases_count": int(df.dropna().shape[0]),
        "overall_missing_cell_pct": float(100.0 * df[UCI_FEATURE_COLS].isna().sum().sum() / (n_total * len(UCI_FEATURE_COLS))),
        "key_physiological_correlations": {
            "hemo_vs_pcv": float(corr_mat.loc["hemo", "pcv"]),
            "hemo_vs_rbcc": float(corr_mat.loc["hemo", "rbcc"]),
            "sc_vs_bu": float(corr_mat.loc["sc", "bu"]),
            "sc_vs_hemo": float(corr_mat.loc["sc", "hemo"]),
            "bu_vs_hemo": float(corr_mat.loc["bu", "hemo"]),
            "bgr_vs_su": float(corr_mat.loc["bgr", "su"]),
        },
    }
    with open("results/uci_phase1_summary_audit.json", "w") as f:
        json.dump(summary_json, f, indent=2)

    print(f"  -> Saved results/uci_phase1_feature_audit.csv. Top features by Univariate AUROC:")
    print(df_audit[["feature", "missing_pct", "univariate_auroc", "cohen_d", "mi_bits"]].head(8).to_string(index=False))
    return df_audit, summary_json


def run_uci_phase3_graphs(df):
    """Evaluate leak-free patient graph construction across scenarios and topologies on UCI CKD."""
    print("[UCI Phase 3] Evaluating leak-free patient graph topologies & training edge homophily on UCI CKD...")
    y = df["class"].values
    skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)

    configs = [
        ("knn_sym", 3, "euclidean", 0.15),
        ("knn_sym", 5, "euclidean", 0.15),
        ("knn_sym", 10, "euclidean", 0.15),
        ("knn_sym", 5, "cosine", 0.15),
        ("mutual_knn", 5, "euclidean", 0.15),
        ("mutual_knn", 5, "cosine", 0.15),
        ("epsilon_radius", 5, "euclidean", 0.15),
        ("gaussian_kernel", 5, "euclidean", 0.15),
    ]

    records = []
    for scen_key, fcols in UCI_SCENARIOS.items():
        X_raw = df[fcols].values
        for gtype, k, metric, eps_q in configs:
            fold_diags = []
            for fold_idx, (tr_idx, te_idx) in enumerate(skf.split(X_raw, y)):
                imp = SimpleImputer(strategy="median").fit(X_raw[tr_idx])
                X_imp = imp.transform(X_raw)
                scaler = StandardScaler().fit(X_imp[tr_idx])
                X_scaled = scaler.transform(X_imp)

                adj, _ = build_patient_graph(
                    X_scaled, tr_idx, graph_type=gtype, k=k, metric=metric, epsilon_quantile=eps_q
                )
                diag = compute_graph_diagnostics(adj, y, tr_idx)
                fold_diags.append(diag)

            df_d = pd.DataFrame(fold_diags)
            records.append({
                "scenario": scen_key,
                "graph_type": gtype,
                "k": k,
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
    df_graphs.to_csv("results/uci_phase3_graph_stats_summary.csv", index=False)
    print("  -> Saved results/uci_phase3_graph_stats_summary.csv")
    return df_graphs


def _run_uci_single_fold(scen_key, X_raw, y_all, fold_idx, train_idx, test_idx, n_folds, inner_folds, seed, classical_models, gnn_models):
    repeat_idx = fold_idx // n_folds
    fold_seed = seed + fold_idx
    fold_recs = []
    oof_recs = []

    # 1. Leak-free In-Fold Median Imputation + StandardScaler fit STRICTLY on train_idx
    imputer = SimpleImputer(strategy="median").fit(X_raw[train_idx])
    X_all_imp = imputer.transform(X_raw)
    scaler = StandardScaler().fit(X_all_imp[train_idx])
    X_all_scaled = scaler.transform(X_all_imp)

    X_train = X_all_scaled[train_idx]
    X_test = X_all_scaled[test_idx]
    y_train = y_all[train_idx]
    y_test = y_all[test_idx]

    # Classical Baselines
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

    # Shared-Encoder GNNs + Controlled Edge-Free MLP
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
                    "model_family": "GNN",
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


def run_uci_phase4_5_benchmark(df):
    """Execute 5x10 repeated stratified nested CV across all 12 models and 4 scenarios on UCI CKD."""
    y_all = df["class"].values
    n_repeats = 5
    n_folds = 10
    inner_folds = 3
    seed = 42

    classical_models = [
        "LogisticRegression",
        "SVM_RBF",
        "kNN",
        "RandomForest",
        "GradientBoosting",
        "LabelPropagation",
        "Authors_ANN_Replication",
    ]
    gnn_models = [
        "MLP_NoEdges",
        "GCN",
        "GraphSAGE",
        "GATv2",
        "GIN",
    ]

    if os.path.exists("results/uci_phase4_5_fold_metrics.csv") and os.path.exists("results/uci_phase4_5_oof_predictions.csv"):
        print("[UCI Phase 4-5] Loading completed fold metrics from results/uci_phase4_5_fold_metrics.csv...")
        df_folds = pd.read_csv("results/uci_phase4_5_fold_metrics.csv")
        df_oof = pd.read_csv("results/uci_phase4_5_oof_predictions.csv")
    else:
        rskf = RepeatedStratifiedKFold(n_splits=n_folds, n_repeats=n_repeats, random_state=seed)
        fold_records = []
        oof_records = []

        for scen_key, fcols in UCI_SCENARIOS.items():
            X_raw = df[fcols].values
            t_s = time.time()
            print(f"[UCI Phase 4-5] Running {n_repeats}x{n_folds}=50 folds for {scen_key} (F={len(fcols)})...")
            splits = list(rskf.split(X_raw, y_all))
            results_list = Parallel(n_jobs=-1, prefer="processes")(
                delayed(_run_uci_single_fold)(
                    scen_key, X_raw, y_all, fold_idx, tr_idx, te_idx,
                    n_folds, inner_folds, seed, classical_models, gnn_models
                )
                for fold_idx, (tr_idx, te_idx) in enumerate(splits)
            )
            for f_recs, o_recs in results_list:
                fold_records.extend(f_recs)
                oof_records.extend(o_recs)
            print(f"  -> Completed {scen_key} in {time.time() - t_s:.1f}s")

        df_folds = pd.DataFrame(fold_records)
        df_oof = pd.DataFrame(oof_records)
        df_folds.to_csv("results/uci_phase4_5_fold_metrics.csv", index=False)
        df_oof.to_csv("results/uci_phase4_5_oof_predictions.csv", index=False)

    # Compute summary table with 95% bootstrap CIs
    metric_cols = [
        "auroc", "auprc", "accuracy", "balanced_accuracy",
        "f1", "sensitivity", "specificity", "mcc", "brier", "ece"
    ]
    summary_rows = []
    for (scen, prot, mod, fam), grp in df_folds.groupby(["scenario", "protocol", "model", "model_family"]):
        row = {
            "scenario": scen,
            "protocol": prot,
            "model": mod,
            "model_family": fam,
            "n_folds": len(grp),
            "n_params_mean": float(grp["n_params"].mean()),
            "runtime_ms_mean": float(grp["runtime_sec"].mean() * 1000.0),
        }
        for m in metric_cols:
            vals = grp[m].values
            mean_v = float(np.nanmean(vals))
            std_v = float(np.nanstd(vals, ddof=1))
            ci_l, ci_h = bootstrap_ci(vals, n_boot=1000, seed=seed)
            row[f"{m}_mean"] = mean_v
            row[f"{m}_std"] = std_v
            row[f"{m}_ci_low"] = ci_l
            row[f"{m}_ci_high"] = ci_h
        summary_rows.append(row)

    df_summary = pd.DataFrame(summary_rows).sort_values(
        ["scenario", "protocol", "auroc_mean"], ascending=[True, False, False]
    ).reset_index(drop=True)
    df_summary.to_csv("results/uci_phase4_5_summary_metrics.csv", index=False)

    # Statistical tests (Friedman, Nemenyi, Wilcoxon-Holm, Nadeau-Bengio)
    friedman_dfs = []
    pairwise_dfs = []
    n_total = len(df)
    n_test = n_total // n_folds
    n_train = n_total - n_test

    for target_metric in ["auroc", "balanced_accuracy", "mcc"]:
        f_df, pw_df = run_statistical_comparisons(
            df_folds, metric=target_metric, n_train=n_train, n_test=n_test
        )
        friedman_dfs.append(f_df)
        pairwise_dfs.append(pw_df)

    df_friedman = pd.concat(friedman_dfs, ignore_index=True)
    df_pairwise = pd.concat(pairwise_dfs, ignore_index=True)
    df_friedman.to_csv("results/uci_phase5_friedman_nemenyi.csv", index=False)
    df_pairwise.to_csv("results/uci_phase5_pairwise_tests.csv", index=False)
    print("  -> Saved results/uci_phase4_5_summary_metrics.csv and statistical test logs.")
    return df_folds, df_summary, df_friedman, df_pairwise


def run_uci_phase6_analyses(df):
    """Run Phase 6 Mechanistic Analyses (Depth/Oversmoothing, Label Scarcity, Explainability) on UCI CKD."""
    print("[UCI Phase 6] Running Depth/Oversmoothing, Label Scarcity, and Explainability on UCI CKD...")
    y = df["class"].values
    X_raw_A = df[UCI_SCENARIOS["UCI_A_all_features"]].values

    # 6(a) Depth Sweep K=1..8 on UCI_A_all_features
    skf5 = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    depth_rows = []
    for k_depth in [1, 2, 3, 4, 6, 8]:
        for m_type in ["GCN", "GATv2", "GraphSAGE", "MLP_NoEdges"]:
            for use_res in ([False, True] if m_type != "MLP_NoEdges" else [False]):
                aucs, cos_sims, dir_ens = [], [], []
                for f_idx, (tr_idx, te_idx) in enumerate(skf5.split(X_raw_A, y)):
                    imp = SimpleImputer(strategy="median").fit(X_raw_A[tr_idx])
                    X_imp = imp.transform(X_raw_A)
                    scaler = StandardScaler().fit(X_imp[tr_idx])
                    X_sc = scaler.transform(X_imp)

                    adj, _ = build_patient_graph(X_sc, tr_idx, graph_type="knn_sym", k=5, metric="euclidean")
                    gnn = SharedGNNClassifier(
                        model_type=m_type, in_dim=X_sc.shape[1], hidden_dim=16, num_layers=k_depth,
                        dropout=0.1, lr=0.008, weight_decay=5e-4, residual=use_res, epochs=80, seed=42 + f_idx
                    )
                    gnn.fit(X_sc, adj, y, train_idx=tr_idx)
                    probs, embeds, _ = gnn.get_embeddings_and_attentions(X_sc, adj)
                    H_last = embeds[-1]
                    aucs.append(roc_auc_score(y[te_idx], probs[te_idx]))
                    os_m = compute_oversmoothing_metrics(H_last, adj)
                    cos_sims.append(os_m["mean_pairwise_cosine_sim"])
                    dir_ens.append(os_m["dirichlet_energy_ratio"])

                depth_rows.append({
                    "depth_K": k_depth,
                    "model": m_type,
                    "residual": use_res,
                    "auroc_mean": float(np.mean(aucs)),
                    "cosine_sim_mean": float(np.mean(cos_sims)),
                    "dirichlet_energy_mean": float(np.mean(dir_ens)),
                })

    df_depth = pd.DataFrame(depth_rows)
    df_depth.to_csv("results/uci_phase6a_depth_oversmoothing.csv", index=False)

    # 6(b) Extreme Label Scarcity on UCI CKD: train_frac in {0.03 (n=12), 0.05 (n=20), 0.10 (n=40), 0.20 (n=80), 0.40, 0.80}
    scarcity_rows = []
    rng = np.random.RandomState(42)
    for frac in [0.03, 0.05, 0.10, 0.20, 0.40, 0.80]:
        for trial in range(15):
            n_tr = max(int(frac * len(y)), 6)
            idx0 = np.where(y == 0)[0]
            idx1 = np.where(y == 1)[0]
            n0 = max(int(round(n_tr * (len(idx0) / len(y)))), 2)
            n1 = n_tr - n0
            tr0 = rng.choice(idx0, size=n0, replace=False)
            tr1 = rng.choice(idx1, size=n1, replace=False)
            tr_idx = np.sort(np.concatenate([tr0, tr1]))
            te_idx = np.setdiff1d(np.arange(len(y)), tr_idx)

            imp = SimpleImputer(strategy="median").fit(X_raw_A[tr_idx])
            X_imp = imp.transform(X_raw_A)
            scaler = StandardScaler().fit(X_imp[tr_idx])
            X_sc = scaler.transform(X_imp)

            adj, _ = build_patient_graph(X_sc, tr_idx, graph_type="knn_sym", k=5, metric="euclidean")
            for m_type in ["GCN", "MLP_NoEdges"]:
                gnn = SharedGNNClassifier(
                    model_type=m_type, in_dim=X_sc.shape[1], hidden_dim=16, num_layers=2,
                    dropout=0.1, lr=0.008, weight_decay=5e-4, residual=True, epochs=80, seed=100 + trial
                )
                gnn.fit(X_sc, adj, y, train_idx=tr_idx)
                probs = gnn.predict_proba(X_sc, adj)
                scarcity_rows.append({
                    "train_frac": frac,
                    "n_train": len(tr_idx),
                    "trial": trial,
                    "model": m_type,
                    "auroc": float(roc_auc_score(y[te_idx], probs[te_idx])),
                })

            lr_clf = LogisticRegression(C=1.0, max_iter=500, random_state=42).fit(X_sc[tr_idx], y[tr_idx])
            scarcity_rows.append({
                "train_frac": frac,
                "n_train": len(tr_idx),
                "trial": trial,
                "model": "LogisticRegression",
                "auroc": float(roc_auc_score(y[te_idx], lr_clf.predict_proba(X_sc[te_idx])[:, 1])),
            })

            gb_clf = GradientBoostingClassifier(n_estimators=50, max_depth=3, random_state=42).fit(X_sc[tr_idx], y[tr_idx])
            scarcity_rows.append({
                "train_frac": frac,
                "n_train": len(tr_idx),
                "trial": trial,
                "model": "GradientBoosting",
                "auroc": float(roc_auc_score(y[te_idx], gb_clf.predict_proba(X_sc[te_idx])[:, 1])),
            })

    df_scarcity = pd.DataFrame(scarcity_rows).groupby(["train_frac", "n_train", "model"], as_index=False).agg(
        auroc_mean=("auroc", "mean"),
        auroc_std=("auroc", "std"),
    )
    df_scarcity.to_csv("results/uci_phase6b_label_scarcity.csv", index=False)

    # 6(f) Feature Explainability (SHAP TreeExplainer vs GCN Integrated Gradients) on UCI_A_all_features
    imp_full = SimpleImputer(strategy="median").fit(X_raw_A)
    X_sc_full = StandardScaler().fit_transform(imp_full.transform(X_raw_A))
    gb_full = GradientBoostingClassifier(n_estimators=100, max_depth=3, random_state=42).fit(X_sc_full, y)
    explainer = shap.TreeExplainer(gb_full)
    shap_vals = explainer.shap_values(X_sc_full)
    if isinstance(shap_vals, list):
        shap_vals = shap_vals[1]
    shap_imp = np.mean(np.abs(shap_vals), axis=0)
    shap_imp = shap_imp / np.sum(shap_imp)

    adj_full, _ = build_patient_graph(X_sc_full, np.arange(len(y)), graph_type="knn_sym", k=5, metric="euclidean")
    gcn_full = SharedGNNClassifier(
        model_type="GCN", in_dim=X_sc_full.shape[1], hidden_dim=16, num_layers=2,
        dropout=0.0, lr=0.01, weight_decay=5e-4, residual=True, epochs=100, seed=42
    )
    gcn_full.fit(X_sc_full, adj_full, y, train_idx=np.arange(len(y)))
    ig_mat = gcn_full.integrated_gradients(X_sc_full, adj_full, target_nodes=np.arange(len(y)), steps=25)
    ig_gcn = np.mean(ig_mat, axis=0)
    ig_gcn = ig_gcn / (np.sum(ig_gcn) + 1e-12)

    df_exp = pd.DataFrame({
        "feature": UCI_SCENARIOS["UCI_A_all_features"],
        "SHAP_GradientBoosting": shap_imp,
        "IG_GCN": ig_gcn,
    }).sort_values("SHAP_GradientBoosting", ascending=False).reset_index(drop=True)
    df_exp.to_csv("results/uci_phase6f_explainability.csv", index=False)
    print("  -> Saved UCI Phase 6 mechanistic results.")
    return df_depth, df_scarcity, df_exp


def plot_uci_figures(df_audit, df_graphs, df_summary, df_depth, df_scarcity, df_exp):
    """Generate publication figures for Dataset 2 (UCI CKD, N=400)."""
    print("[UCI Figures] Generating publication figures fig16 and fig17...")
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))

    # Panel A: Top 12 Features Univariate AUROC & Missingness on UCI CKD
    top12 = df_audit.head(12).iloc[::-1]
    ax = axes[0]
    y_pos = np.arange(len(top12))
    bars = ax.barh(y_pos, top12["univariate_auroc"], color="#2b5c8f", alpha=0.88, edgecolor="black", height=0.68)
    ax.errorbar(
        top12["univariate_auroc"], y_pos,
        xerr=[top12["univariate_auroc"] - top12["auroc_ci_low"], top12["auroc_ci_high"] - top12["univariate_auroc"]],
        fmt="none", ecolor="black", capsize=2.5, lw=1.0
    )
    ax.set_yticks(y_pos)
    ax.set_yticklabels([f"{r.feature} ({r.missing_pct:.0f}% miss)" for _, r in top12.iterrows()])
    ax.set_xlim(0.45, 1.02)
    ax.axvline(0.5, color="gray", ls="--", lw=1)
    ax.set_xlabel("Polarity-Aligned Univariate AUROC (95% CI)")
    ax.set_title("(a) UCI CKD (N=400): Top 12 Features & Missingness")
    ax.grid(axis="x", alpha=0.3)

    # Panel B: Training Edge Homophily Across Scenarios (knn_sym k=5 vs Null 0.531)
    ax = axes[1]
    sub_g = df_graphs[(df_graphs["graph_type"] == "knn_sym") & (df_graphs["k"] == 5) & (df_graphs["metric"] == "euclidean")]
    scen_labels = ["UCI-A\nAll (24)", "UCI-B\nNon-Inv (8)", "UCI-C\nNo SC/BU (22)", "UCI-D\nSC+BU (2)"]
    x_g = np.arange(len(sub_g))
    ax.bar(x_g - 0.18, sub_g["train_edge_homophily_mean"], width=0.35, yerr=sub_g["train_edge_homophily_std"],
           label="Train Edge Homophily", color="#1b9e77", edgecolor="black", capsize=3)
    ax.bar(x_g + 0.18, sub_g["train_label_assortativity_mean"], width=0.35,
           label="Label Assortativity (r)", color="#d95f02", edgecolor="black")
    ax.axhline(0.53125, color="red", ls="--", lw=1.2, label="Random Null Homophily (0.531)")
    ax.set_xticks(x_g)
    ax.set_xticklabels(scen_labels)
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("Topological Homophily / Assortativity")
    ax.set_title("(b) UCI CKD Leak-Free Graph Homophily (kNN k=5)")
    ax.legend(loc="lower right", frameon=True)
    ax.grid(axis="y", alpha=0.3)

    # Panel C: Scenario Comparison (AUROC Across Scenarios UCI-A to UCI-D for Key Models)
    ax = axes[2]
    key_mods = ["RandomForest", "GradientBoosting", "LogisticRegression", "GCN", "GraphSAGE", "GATv2", "MLP_NoEdges"]
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#7f7f7f"]
    sub_trans = df_summary[df_summary["protocol"] == "transductive"]
    width = 0.11
    for i, (m, col_c) in enumerate(zip(key_mods, colors)):
        m_vals = []
        for sc in UCI_SCENARIOS.keys():
            r_m = sub_trans[(sub_trans["scenario"] == sc) & (sub_trans["model"] == m)]
            m_vals.append(float(r_m["auroc_mean"].values[0]) if len(r_m) > 0 else np.nan)
        ax.bar(x_g + (i - 3) * width, m_vals, width=width, label=m, color=col_c, edgecolor="black", lw=0.5)
    ax.set_xticks(x_g)
    ax.set_xticklabels(scen_labels)
    ax.set_ylim(0.80, 1.01)
    ax.set_ylabel("5x10 Nested CV Test AUROC")
    ax.set_title("(c) UCI CKD Benchmark AUROC Across Scenarios A–D")
    ax.legend(loc="lower left", fontsize=7.5, ncol=2, frameon=True)
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    fig.savefig("figures/fig16_uci_audit_and_benchmark.pdf")
    fig.savefig("figures/fig16_uci_audit_and_benchmark.png", dpi=300)
    plt.close(fig)

    # Figure 17: Mechanistic Analyses on UCI CKD (Depth Oversmoothing, Label Scarcity, SHAP vs IG)
    fig2, axes2 = plt.subplots(1, 3, figsize=(16, 4.6))

    # Panel A: Depth Sweep K=1..8 on UCI CKD
    ax = axes2[0]
    for m_type, res_flag, ls_style, col_c, lbl in [
        ("GCN", False, "--", "#d62728", "GCN (No-Res)"),
        ("GCN", True, "-", "#d62728", "GCN (Residual)"),
        ("GATv2", False, "--", "#9467bd", "GATv2 (No-Res)"),
        ("GATv2", True, "-", "#9467bd", "GATv2 (Residual)"),
        ("GraphSAGE", False, "-", "#2ca02c", "GraphSAGE (No-Res)"),
        ("MLP_NoEdges", False, ":", "#333333", "MLP_NoEdges"),
    ]:
        sub_d = df_depth[(df_depth["model"] == m_type) & (df_depth["residual"] == res_flag)]
        ax.plot(sub_d["depth_K"], sub_d["auroc_mean"], marker="o", ls=ls_style, color=col_c, label=lbl, lw=1.8)
    ax.set_xlabel("Message-Passing Depth K")
    ax.set_ylabel("Test AUROC (UCI CKD Scenario A)")
    ax.set_title("(a) UCI CKD Depth Sweep (K=1..8) & Oversmoothing")
    ax.legend(loc="lower left", fontsize=8)
    ax.grid(alpha=0.3)

    # Panel B: Label Scarcity on UCI CKD
    ax = axes2[1]
    for m_name, col_c, mk in [
        ("GCN", "#d62728", "o"),
        ("MLP_NoEdges", "#7f7f7f", "s"),
        ("LogisticRegression", "#2ca02c", "^"),
        ("GradientBoosting", "#ff7f0e", "D"),
    ]:
        sub_s = df_scarcity[df_scarcity["model"] == m_name]
        ax.plot(sub_s["train_frac"] * 100.0, sub_s["auroc_mean"], marker=mk, color=col_c, label=m_name, lw=1.8)
    ax.set_xlabel("Labeled Training Fraction (%) [N=400]")
    ax.set_ylabel("Test AUROC")
    ax.set_title("(b) UCI CKD Label Scarcity (5% to 80% Labels)")
    ax.legend(loc="lower right", fontsize=8.5)
    ax.grid(alpha=0.3)

    # Panel C: Top 10 Feature Attribution Comparison (SHAP-GB vs IG-GCN)
    ax = axes2[2]
    top10_exp = df_exp.head(10).iloc[::-1]
    y_e = np.arange(len(top10_exp))
    ax.barh(y_e + 0.18, top10_exp["SHAP_GradientBoosting"], height=0.35, color="#ff7f0e", edgecolor="black", label="SHAP (GradBoost)")
    ax.barh(y_e - 0.18, top10_exp["IG_GCN"], height=0.35, color="#d62728", edgecolor="black", label="Integrated Gradients (GCN)")
    ax.set_yticks(y_e)
    ax.set_yticklabels(top10_exp["feature"])
    ax.set_xlabel("Normalized Feature Attribution Share")
    ax.set_title("(c) UCI CKD Explainability: Concentrated Tree vs Diffused GNN")
    ax.legend(loc="lower right", fontsize=8.5)
    ax.grid(axis="x", alpha=0.3)

    plt.tight_layout()
    fig2.savefig("figures/fig17_uci_mechanistic_analyses.pdf")
    fig2.savefig("figures/fig17_uci_mechanistic_analyses.png", dpi=300)
    plt.close(fig2)
    print("  -> Saved figures/fig16_uci_audit_and_benchmark.pdf and figures/fig17_uci_mechanistic_analyses.pdf")


if __name__ == "__main__":
    t0 = time.time()
    df_uci = load_and_clean_uci_ckd()
    df_audit, audit_json = run_uci_phase1_audit(df_uci)
    df_graphs = run_uci_phase3_graphs(df_uci)
    df_folds, df_summary, df_friedman, df_pairwise = run_uci_phase4_5_benchmark(df_uci)
    df_depth, df_scarcity, df_exp = run_uci_phase6_analyses(df_uci)
    plot_uci_figures(df_audit, df_graphs, df_summary, df_depth, df_scarcity, df_exp)
    print(f"All UCI CKD phases completed successfully in {time.time() - t0:.1f}s!")
