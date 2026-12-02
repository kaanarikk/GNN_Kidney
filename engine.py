"""
Phase 4 & Phase 5 Master Benchmark Engine:
Executes 5x10 Repeated Stratified Nested Cross-Validation across all 4 Feature Scenarios (A-D),
comparing 7 Classical Baselines and 5 Shared-Encoder GNN/MLP architectures under both
Transductive and Inductive protocols, plus Feature-Correlation Graph GNN.
Logs fold-level metrics, out-of-fold patient predictions, summary tables with 95% bootstrap CIs,
and Friedman/Nemenyi/Wilcoxon/Nadeau-Bengio statistical tests.
"""

import os
os.environ["MPLCONFIGDIR"] = "/tmp/mpl_cache"
os.makedirs("/tmp/mpl_cache", exist_ok=True)

import time
import json
import warnings
import numpy as np
import pandas as pd
import yaml
from joblib import Parallel, delayed
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.preprocessing import StandardScaler

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from src.models_classical import fit_predict_classical_model
from src.models_gnn import fit_predict_gnn_nested
from src.stats_eval import evaluate_predictions, bootstrap_ci, run_statistical_comparisons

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


def _run_single_fold(scen_key, X_raw, y_all, fold_idx, train_idx, test_idx, n_folds, inner_folds, seed, classical_models, gnn_models):
    repeat_idx = fold_idx // n_folds
    fold_seed = seed + fold_idx
    fold_recs = []
    oof_recs = []

    # Fit StandardScaler STRICTLY on training fold
    scaler = StandardScaler().fit(X_raw[train_idx])
    X_all_scaled = scaler.transform(X_raw)
    X_train = X_all_scaled[train_idx]
    X_test = X_all_scaled[test_idx]
    y_train = y_all[train_idx]
    y_test = y_all[test_idx]

    # 1. Classical Baselines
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
                    "best_hparams": json.dumps(best_cfg),
                })
                fold_recs.append(mets)
                for idx_in_te, pat_id in enumerate(test_idx):
                    oof_recs.append({
                        "scenario": scen_key,
                        "protocol": prot,
                        "model": m_name,
                        "fold": fold_idx,
                        "repeat": repeat_idx,
                        "patient_id": int(pat_id),
                        "y_true": int(y_test[idx_in_te]),
                        "y_prob": float(probs[idx_in_te]),
                    })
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
                    "best_hparams": json.dumps(best_cfg),
                })
                fold_recs.append(mets)
                for idx_in_te, pat_id in enumerate(test_idx):
                    oof_recs.append({
                        "scenario": scen_key,
                        "protocol": prot,
                        "model": m_name,
                        "fold": fold_idx,
                        "repeat": repeat_idx,
                        "patient_id": int(pat_id),
                        "y_true": int(y_test[idx_in_te]),
                        "y_prob": float(probs[idx_in_te]),
                    })

    # 2. Shared-Encoder GNNs and Edge-Free MLP Ablation
    for gnn_name in gnn_models:
        if gnn_name == "MLP_NoEdges":
            probs, n_params, elapsed, best_cfg, _, _ = fit_predict_gnn_nested(
                model_type=gnn_name,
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
                    "model": gnn_name,
                    "model_family": "MLP_Ablation",
                    "fold": fold_idx,
                    "repeat": repeat_idx,
                    "n_params": n_params,
                    "runtime_sec": elapsed,
                    "best_hparams": json.dumps(best_cfg),
                })
                fold_recs.append(mets)
                for idx_in_te, pat_id in enumerate(test_idx):
                    oof_recs.append({
                        "scenario": scen_key,
                        "protocol": prot,
                        "model": gnn_name,
                        "fold": fold_idx,
                        "repeat": repeat_idx,
                        "patient_id": int(pat_id),
                        "y_true": int(y_test[idx_in_te]),
                        "y_prob": float(probs[idx_in_te]),
                    })
        else:
            for prot in ["transductive", "inductive"]:
                probs, n_params, elapsed, best_cfg, _, _ = fit_predict_gnn_nested(
                    model_type=gnn_name,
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
                    "model": gnn_name,
                    "model_family": "GNN",
                    "fold": fold_idx,
                    "repeat": repeat_idx,
                    "n_params": n_params,
                    "runtime_sec": elapsed,
                    "best_hparams": json.dumps(best_cfg),
                })
                fold_recs.append(mets)
                for idx_in_te, pat_id in enumerate(test_idx):
                    oof_recs.append({
                        "scenario": scen_key,
                        "protocol": prot,
                        "model": gnn_name,
                        "fold": fold_idx,
                        "repeat": repeat_idx,
                        "patient_id": int(pat_id),
                        "y_true": int(y_test[idx_in_te]),
                        "y_prob": float(probs[idx_in_te]),
                    })
    return fold_recs, oof_recs


def run_full_benchmark(config_path="configs/benchmark_config.yaml"):
    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)

    seed = cfg["project"]["seed"]
    n_repeats = cfg["project"]["n_repeats"]
    n_folds = cfg["project"]["n_folds"]
    inner_folds = cfg["project"]["inner_folds"]
    n_boot = cfg["project"]["bootstrap_iterations"]
    results_dir = cfg["project"]["results_dir"]
    figures_dir = cfg["project"]["figures_dir"]
    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(figures_dir, exist_ok=True)

    df = pd.read_csv(cfg["project"]["data_path"])
    y_all = df["renal"].values
    scenarios = cfg["scenarios"]

    classical_models = cfg["models"]["classical"]
    gnn_models = cfg["models"]["gnn"]

    rskf = RepeatedStratifiedKFold(n_splits=n_folds, n_repeats=n_repeats, random_state=seed)
    splits = list(rskf.split(df, y_all))

    fold_records = []
    oof_records = []

    for scen_key, scen_info in scenarios.items():
        feat_cols = scen_info["features"]
        X_raw = df[feat_cols].values
        t_scen = time.perf_counter()
        print(f"=== Running Scenario {scen_key} ({len(feat_cols)} features) across {len(splits)} folds ===", flush=True)

        for fold_idx, (train_idx, test_idx) in enumerate(splits):
            f_recs, o_recs = _run_single_fold(
                scen_key, X_raw, y_all, fold_idx, train_idx, test_idx,
                n_folds, inner_folds, seed, classical_models, gnn_models
            )
            fold_records.extend(f_recs)
            oof_records.extend(o_recs)
            if (fold_idx + 1) % 10 == 0:
                print(f"  [{scen_key}] Completed {fold_idx + 1}/{len(splits)} folds ({time.perf_counter() - t_scen:.1f}s)", flush=True)

        print(f"Completed Scenario {scen_key} in {time.perf_counter() - t_scen:.1f}s", flush=True)

    fold_df = pd.DataFrame(fold_records)
    oof_df = pd.DataFrame(oof_records)
    fold_df.to_csv(os.path.join(results_dir, "phase4_5_cv_folds_raw.csv"), index=False)
    oof_df.to_csv(os.path.join(results_dir, "phase4_5_oof_predictions.csv"), index=False)

    # Aggregate summary metrics (mean, std, and 95% bootstrap CI)
    metric_names = [
        "auroc", "auprc", "accuracy", "balanced_accuracy", "f1",
        "sensitivity", "specificity", "mcc", "brier", "ece"
    ]
    summary_rows = []
    for (scen, prot, mod, fam), grp in fold_df.groupby(["scenario", "protocol", "model", "model_family"]):
        row = {
            "scenario": scen,
            "protocol": prot,
            "model": mod,
            "model_family": fam,
            "n_folds": len(grp),
            "n_params_mean": float(grp["n_params"].mean()),
            "runtime_sec_mean": float(grp["runtime_sec"].mean()),
            "runtime_sec_std": float(grp["runtime_sec"].std(ddof=1)),
        }
        for m in metric_names:
            vals = grp[m].values
            row[f"{m}_mean"] = float(np.nanmean(vals))
            row[f"{m}_std"] = float(np.nanstd(vals, ddof=1))
            ci_l, ci_h = bootstrap_ci(vals, n_boot=n_boot, seed=seed)
            row[f"{m}_ci95_low"] = ci_l
            row[f"{m}_ci95_high"] = ci_h
        summary_rows.append(row)

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(os.path.join(results_dir, "phase4_5_summary_metrics.csv"), index=False)

    # Statistical hypothesis tests (Friedman, Nemenyi, Wilcoxon + Holm, Nadeau-Bengio, Effect Sizes)
    friedman_auc, pairwise_auc = run_statistical_comparisons(fold_df, metric="auroc", n_test=10, n_train=90)
    friedman_bacc, pairwise_bacc = run_statistical_comparisons(fold_df, metric="balanced_accuracy", n_test=10, n_train=90)
    friedman_mcc, pairwise_mcc = run_statistical_comparisons(fold_df, metric="mcc", n_test=10, n_train=90)

    friedman_all = pd.concat([friedman_auc, friedman_bacc, friedman_mcc], ignore_index=True)
    pairwise_all = pd.concat([pairwise_auc, pairwise_bacc, pairwise_mcc], ignore_index=True)
    friedman_all.to_csv(os.path.join(results_dir, "phase5_friedman_nemenyi.csv"), index=False)
    pairwise_all.to_csv(os.path.join(results_dir, "phase5_pairwise_tests.csv"), index=False)

    # Generate Figure 5: AUROC & Balanced Accuracy Comparison across Scenarios A-D
    plot_phase5_figures(summary_df, friedman_auc, figures_dir)
    print("Phase 4 & 5 Full Benchmark completed successfully.")
    return summary_df, friedman_all, pairwise_all


def plot_phase5_figures(summary_df, friedman_auc, figures_dir):
    scen_titles = {
        "A_all_features": "(a) Scenario A: All Features (9D)",
        "B_breath_only": "(b) Scenario B: Breath Biomarkers Only (3D)",
        "C_breath_vitals": "(c) Scenario C: Breath + Vitals (7D, No Serum)",
        "D_serum_only": "(d) Scenario D: Serum Creatinine + Urea Only (2D)",
    }
    model_order = [
        "GradientBoosting", "RandomForest", "LogisticRegression", "SVM_RBF",
        "kNN", "Authors_ANN_Replication", "LabelPropagation",
        "MLP_NoEdges", "GCN", "GraphSAGE", "GATv2", "GIN"
    ]
    family_colors = {
        "Classical_Tabular": "#1f77b4",
        "Graph_Classical": "#2ca02c",
        "MLP_Ablation": "#ff7f0e",
        "GNN": "#d62728",
    }

    fig, axes = plt.subplots(2, 2, figsize=(14.5, 10.5))
    axes = axes.flatten()

    trans_df = summary_df[summary_df["protocol"] == "transductive"].copy()
    ind_df = summary_df[summary_df["protocol"] == "inductive"].copy()

    for idx, (scen_key, title) in enumerate(scen_titles.items()):
        ax = axes[idx]
        sub_t = trans_df[trans_df["scenario"] == scen_key].set_index("model").reindex(model_order).reset_index()
        sub_i = ind_df[ind_df["scenario"] == scen_key].set_index("model").reindex(model_order).reset_index()

        y_pos = np.arange(len(model_order))
        means_t = sub_t["auroc_mean"].values
        ci_l_t = means_t - sub_t["auroc_ci95_low"].values
        ci_h_t = sub_t["auroc_ci95_high"].values - means_t
        colors = [family_colors.get(f, "#7f7f7f") for f in sub_t["model_family"]]

        ax.barh(
            y_pos + 0.16, means_t, height=0.32, xerr=[ci_l_t, ci_h_t], capsize=2,
            color=colors, alpha=0.88, edgecolor="black", label="Transductive"
        )
        # Overlay inductive for GNNs & LabelPropagation
        means_i = sub_i["auroc_mean"].values
        ax.scatter(
            means_i, y_pos - 0.16, color="black", marker="D", s=24, zorder=5,
            label="Inductive Mean"
        )

        ax.axvline(0.5, color="gray", linestyle="--", linewidth=1.0)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(model_order)
        ax.invert_yaxis()
        ax.set_xlim(0.35, 1.04)
        ax.set_xlabel("AUROC (Mean ± 95% Bootstrap CI across 50 Folds)")
        ax.set_title(title, fontweight="bold")
        ax.grid(axis="x", linestyle="--", alpha=0.4)
        for i_m, m_val in enumerate(means_t):
            ax.text(min(sub_t["auroc_ci95_high"].values[i_m] + 0.01, 0.99), i_m + 0.16, f"{m_val:.3f}", va="center", fontsize=7.8)
        if idx == 0:
            ax.legend(loc="lower left", fontsize=8)

    plt.suptitle(
        "Phase 4–5 Benchmark: Classical Baselines vs. Shared-Encoder GNNs Across Scenarios A–D",
        fontsize=13, fontweight="bold", y=1.01
    )
    plt.tight_layout()
    fig.savefig(os.path.join(figures_dir, "fig5_scenario_auroc_comparison.pdf"))
    fig.savefig(os.path.join(figures_dir, "fig5_scenario_auroc_comparison.png"), dpi=300)
    plt.close(fig)

    # Figure 6: Friedman Average Ranks & Nemenyi Critical Difference Diagram across Scenarios A-D
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.5))
    axes = axes.flatten()
    f_trans = friedman_auc[friedman_auc["protocol"] == "transductive"]

    for idx, (scen_key, title) in enumerate(scen_titles.items()):
        ax = axes[idx]
        sub_f = f_trans[f_trans["scenario"] == scen_key].sort_values("avg_rank", ascending=True)
        cd = sub_f["nemenyi_cd_05"].iloc[0]
        f_p = sub_f["friedman_p"].iloc[0]
        f_chi = sub_f["friedman_chi2"].iloc[0]

        y_p = np.arange(len(sub_f))
        ranks = sub_f["avg_rank"].values
        best_rank = ranks[0]

        bar_cols = ["#2ca02c" if (r - best_rank) <= cd else "#d62728" for r in ranks]
        ax.barh(y_p, ranks, color=bar_cols, alpha=0.82, edgecolor="black", height=0.6)
        ax.axvline(best_rank + cd, color="black", linestyle="--", linewidth=1.4, label=f"Best + Nemenyi CD ({cd:.2f})")
        ax.set_yticks(y_p)
        ax.set_yticklabels(sub_f["model"].values)
        ax.invert_yaxis()
        ax.set_xlabel("Average Friedman Rank (Lower = Better, 1..12)")
        ax.set_title(f"{title}\nFriedman χ²={f_chi:.1f}, p={f_p:.2e}", fontweight="bold", fontsize=9.5)
        for i_r, r_val in enumerate(ranks):
            ax.text(r_val + 0.12, i_r, f"{r_val:.2f}", va="center", fontsize=8)
        ax.set_xlim(0, 13.0)
        ax.legend(loc="lower right", fontsize=8)
        ax.grid(axis="x", linestyle="--", alpha=0.4)

    plt.tight_layout()
    fig.savefig(os.path.join(figures_dir, "fig6_critical_difference_ranks.pdf"))
    fig.savefig(os.path.join(figures_dir, "fig6_critical_difference_ranks.png"), dpi=300)
    plt.close(fig)
    return


if __name__ == "__main__":
    run_full_benchmark()
