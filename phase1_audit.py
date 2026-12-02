"""
Phase 1: Forensic Data Audit & Separability Analysis for RenalBreath-AI.
Computes summary statistics, distribution tests, synthetic data forensics,
univariate & bivariate separability, and audits the original authors' split.
"""

import os
os.environ["MPLCONFIGDIR"] = "/tmp/mpl_cache"
os.makedirs("/tmp/mpl_cache", exist_ok=True)
import json
import warnings
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score, balanced_accuracy_score, accuracy_score, mutual_info_score
from sklearn.feature_selection import mutual_info_classif
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.model_selection import RepeatedStratifiedKFold, train_test_split

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings("ignore")

# Publication plot styling
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

FEATURE_META = {
    "edad": ("Age", "years", (20, 85)),
    "presion_arterial": ("Blood Pressure (SBP)", "mmHg", (90, 180)),
    "acetona": ("Breath Acetone", "ppm", (0.1, 2.5)),
    "amoniaco": ("Breath Ammonia", "ppm", (0.1, 2.0)),
    "voc": ("Volatile Organic Compounds", "ppm", (0.3, 3.0)),
    "temperatura": ("Body Temperature", "°C", (35.5, 38.5)),
    "bpm": ("Heart Rate", "bpm", (60, 120)),
    "creatinina": ("Serum Creatinine", "mg/dL", (0.5, 6.0)),
    "urea": ("Blood Urea", "mg/dL", (10.0, 120.0)),
}


def bootstrap_auroc_ci(y_true, y_score, n_boot=2000, seed=42):
    rng = np.random.RandomState(seed)
    aucs = []
    n = len(y_true)
    for _ in range(n_boot):
        idx = rng.randint(0, n, n)
        if len(np.unique(y_true[idx])) < 2:
            continue
        aucs.append(roc_auc_score(y_true[idx], y_score[idx]))
    aucs = np.array(aucs)
    return np.percentile(aucs, 2.5), np.percentile(aucs, 97.5)


def cohens_d(x1, x0):
    n1, n0 = len(x1), len(x0)
    s1, s0 = np.var(x1, ddof=1), np.var(x0, ddof=1)
    s_pool = np.sqrt(((n1 - 1) * s1 + (n0 - 1) * s0) / (n1 + n0 - 2))
    return (np.mean(x1) - np.mean(x0)) / (s_pool + 1e-12)


def run_phase1_audit(
    data_path="data/raw/renalbreath_100.csv",
    results_dir="results",
    figures_dir="figures",
):
    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(figures_dir, exist_ok=True)

    df = pd.read_csv(data_path)
    features = [c for c in df.columns if c != "renal"]
    y = df["renal"].values

    # 1. Basic dataset properties
    n_rows, n_cols = df.shape
    n_missing = int(df.isna().sum().sum())
    n_exact_dups = int(df.duplicated().sum())
    n_feature_dups = int(df[features].duplicated().sum())
    class_counts = df["renal"].value_counts().to_dict()

    # Check pairwise standardized distances for near-duplicates
    X_std = StandardScaler().fit_transform(df[features].values)
    dist_mat = np.sqrt(((X_std[:, None, :] - X_std[None, :, :]) ** 2).sum(axis=-1))
    np.fill_diagonal(dist_mat, np.inf)
    min_pairwise_dist = float(dist_mat.min())
    median_pairwise_dist = float(np.median(dist_mat[np.triu_indices(n_rows, k=1)]))

    # 2. Per-feature audit & synthetic distribution checks
    audit_rows = []
    for col in features:
        vals = df[col].values
        v0 = df.loc[df["renal"] == 0, col].values
        v1 = df.loc[df["renal"] == 1, col].values
        en_name, unit, susp_bounds = FEATURE_META[col]

        # IQR & Z-score outliers
        q25, q75 = np.percentile(vals, [25, 75])
        iqr = q75 - q25
        iqr_outliers = int(np.sum((vals < q25 - 1.5 * iqr) | (vals > q75 + 1.5 * iqr)))
        z_scores = np.abs((vals - np.mean(vals)) / (np.std(vals, ddof=1) + 1e-12))
        z_outliers = int(np.sum(z_scores > 3.0))

        # Statistical tests between class 1 and class 0
        u_stat, mw_p = stats.mannwhitneyu(v1, v0, alternative="two-sided")
        t_stat, welch_p = stats.ttest_ind(v1, v0, equal_var=False)
        d_val = cohens_d(v1, v0)
        r_pb, r_p = stats.pointbiserialr(y, vals)
        rho_sp, rho_p = stats.spearmanr(y, vals)

        # Mutual information (averaged across 20 seeds for stability)
        mi_vals = [
            mutual_info_classif(vals.reshape(-1, 1), y, discrete_features=False, random_state=s)[0]
            for s in range(20)
        ]
        mi_mean = float(np.mean(mi_vals))

        # Univariate AUROC
        raw_auc = roc_auc_score(y, vals)
        dir_auc = max(raw_auc, 1.0 - raw_auc)
        polarity = "+1" if raw_auc >= 0.5 else "-1"
        score_for_ci = vals if raw_auc >= 0.5 else -vals
        ci_low, ci_high = bootstrap_auroc_ci(y, score_for_ci, n_boot=2000, seed=42)

        # Uniformity vs Normality tests (Synthetic Data Forensics)
        # Test against observed [min, max] uniform and suspected generator bounds [a, b]
        a_obs, b_obs = np.min(vals), np.max(vals)
        ks_unif_obs, p_unif_obs = stats.kstest(vals, "uniform", args=(a_obs, b_obs - a_obs))
        a_sus, b_sus = susp_bounds
        ks_unif_sus, p_unif_sus = stats.kstest(vals, "uniform", args=(a_sus, b_sus - a_sus))
        shapiro_stat, p_shapiro = stats.shapiro(vals)

        # Decimal places inspection
        str_vals = [str(v).split(".")[1] if "." in str(v) else "" for v in vals]
        max_decimals = max(len(s) for s in str_vals)

        audit_rows.append({
            "feature": col,
            "english_name": en_name,
            "unit": unit,
            "dtype": str(df[col].dtype),
            "missing": int(df[col].isna().sum()),
            "n_unique": int(df[col].nunique()),
            "max_decimals": max_decimals,
            "min": float(np.min(vals)),
            "max": float(np.max(vals)),
            "Suspected_Bounds": f"[{a_sus}, {b_sus}]",
            "mean_all": float(np.mean(vals)),
            "std_all": float(np.std(vals, ddof=1)),
            "median_all": float(np.median(vals)),
            "iqr_all": float(iqr),
            "mean_class0": float(np.mean(v0)),
            "std_class0": float(np.std(v0, ddof=1)),
            "min_class0": float(np.min(v0)),
            "max_class0": float(np.max(v0)),
            "mean_class1": float(np.mean(v1)),
            "std_class1": float(np.std(v1, ddof=1)),
            "min_class1": float(np.min(v1)),
            "max_class1": float(np.max(v1)),
            "iqr_outliers": iqr_outliers,
            "z3_outliers": z_outliers,
            "cohens_d": float(d_val),
            "point_biserial_r": float(r_pb),
            "spearman_rho": float(rho_sp),
            "mannwhitney_p": float(mw_p),
            "welch_p": float(welch_p),
            "mutual_info": mi_mean,
            "auroc_raw": float(raw_auc),
            "auroc_aligned": float(dir_auc),
            "auroc_polarity": polarity,
            "auroc_ci95_low": float(ci_low),
            "auroc_ci95_high": float(ci_high),
            "ks_uniform_p": float(p_unif_sus),
            "shapiro_normal_p": float(p_shapiro),
        })

    audit_df = pd.DataFrame(audit_rows)
    # Benjamini-Hochberg FDR correction for Mann-Whitney p-values
    pvals = audit_df["mannwhitney_p"].values
    order = np.argsort(pvals)
    ranks = np.empty_like(order)
    ranks[order] = np.arange(1, len(pvals) + 1)
    fdr_q = np.minimum(1.0, pvals * len(pvals) / ranks)
    audit_df["mannwhitney_fdr_q"] = fdr_q
    audit_df.to_csv(os.path.join(results_dir, "phase1_feature_audit.csv"), index=False)

    # 3. Correlation Matrix (Pearson & Spearman) and p-values
    corr_pearson = df[features + ["renal"]].corr(method="pearson")
    corr_spearman = df[features + ["renal"]].corr(method="spearman")
    corr_pearson.to_csv(os.path.join(results_dir, "phase1_correlation_pearson.csv"))
    corr_spearman.to_csv(os.path.join(results_dir, "phase1_correlation_spearman.csv"))

    # Pairwise correlation p-values among the 9 features
    feat_corr_pairs = []
    for i in range(len(features)):
        for j in range(i + 1, len(features)):
            f1, f2 = features[i], features[j]
            r_val, p_val = stats.pearsonr(df[f1], df[f2])
            rho_val, sp_pval = stats.spearmanr(df[f1], df[f2])
            feat_corr_pairs.append({
                "feature_1": f1,
                "feature_2": f2,
                "pearson_r": float(r_val),
                "pearson_p": float(p_val),
                "spearman_rho": float(rho_val),
                "spearman_p": float(sp_pval),
            })
    feat_corr_df = pd.DataFrame(feat_corr_pairs)
    feat_corr_df.to_csv(os.path.join(results_dir, "phase1_interfeature_correlations.csv"), index=False)

    # 4. Forensic Rule Discovery: How was `renal` generated?
    # Check 1D and 2D threshold rules and decision trees of depth 1, 2, 3
    dt1 = DecisionTreeClassifier(max_depth=1, random_state=42).fit(df[features], y)
    dt2 = DecisionTreeClassifier(max_depth=2, random_state=42).fit(df[features], y)
    dt3 = DecisionTreeClassifier(max_depth=3, random_state=42).fit(df[features], y)

    dt1_acc = accuracy_score(y, dt1.predict(df[features]))
    dt2_acc = accuracy_score(y, dt2.predict(df[features]))
    dt3_acc = accuracy_score(y, dt3.predict(df[features]))

    dt2_rules_text = export_text(dt2, feature_names=features)
    dt3_rules_text = export_text(dt3, feature_names=features)

    # Test explicit logical rules on creatinina, urea, acetona, amoniaco, etc.
    # Let's check exact ranges of class 0 vs class 1
    c0_df = df[df["renal"] == 0]
    c1_df = df[df["renal"] == 1]

    # Search all 1D thresholds and all 2D OR/AND threshold rules across all features
    best_1d_rules = []
    for col in features:
        vals = df[col].values
        thresholds = np.unique(vals)
        best_acc = 0.0
        best_th = None
        best_dir = None
        best_bacc = 0.0
        for th in thresholds:
            for direction in [">", "<="]:
                pred = (vals > th).astype(int) if direction == ">" else (vals <= th).astype(int)
                acc = accuracy_score(y, pred)
                bacc = balanced_accuracy_score(y, pred)
                if bacc > best_bacc or (bacc == best_bacc and acc > best_acc):
                    best_acc = acc
                    best_bacc = bacc
                    best_th = th
                    best_dir = direction
        best_1d_rules.append({
            "mode": "1D",
            "features": col,
            "rule": f"{col} {best_dir} {best_th}",
            "accuracy": float(best_acc),
            "balanced_accuracy": float(best_bacc),
        })

    # Search 2D threshold rules (OR / AND combinations)
    best_2d_rules = []
    for i in range(len(features)):
        for j in range(i + 1, len(features)):
            f1, f2 = features[i], features[j]
            dt_pair = DecisionTreeClassifier(max_depth=2, random_state=42).fit(df[[f1, f2]], y)
            pred_pair = dt_pair.predict(df[[f1, f2]])
            acc_pair = accuracy_score(y, pred_pair)
            bacc_pair = balanced_accuracy_score(y, pred_pair)
            auc_pair = roc_auc_score(y, dt_pair.predict_proba(df[[f1, f2]])[:, 1])

            # Cross-validated (5x5 CV) Logistic Regression & SVM-RBF on this pair
            rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=42)
            lr_aucs, svm_aucs = [], []
            X_pair = df[[f1, f2]].values
            for tr_idx, te_idx in rskf.split(X_pair, y):
                sc = StandardScaler().fit(X_pair[tr_idx])
                X_tr, X_te = sc.transform(X_pair[tr_idx]), sc.transform(X_pair[te_idx])
                lr = LogisticRegression(random_state=42).fit(X_tr, y[tr_idx])
                svm = SVC(kernel="rbf", probability=True, random_state=42).fit(X_tr, y[tr_idx])
                lr_aucs.append(roc_auc_score(y[te_idx], lr.predict_proba(X_te)[:, 1]))
                svm_aucs.append(roc_auc_score(y[te_idx], svm.predict_proba(X_te)[:, 1]))

            best_2d_rules.append({
                "feature_1": f1,
                "feature_2": f2,
                "dt_depth2_train_acc": float(acc_pair),
                "dt_depth2_train_bacc": float(bacc_pair),
                "dt_depth2_train_auroc": float(auc_pair),
                "cv_logreg_auroc_mean": float(np.mean(lr_aucs)),
                "cv_logreg_auroc_std": float(np.std(lr_aucs)),
                "cv_svm_rbf_auroc_mean": float(np.mean(svm_aucs)),
                "cv_svm_rbf_auroc_std": float(np.std(svm_aucs)),
            })

    sep_2d_df = pd.DataFrame(best_2d_rules).sort_values("cv_svm_rbf_auroc_mean", ascending=False)
    sep_2d_df.to_csv(os.path.join(results_dir, "phase1_2d_separability.csv"), index=False)
    pd.DataFrame(best_1d_rules).sort_values("balanced_accuracy", ascending=False).to_csv(
        os.path.join(results_dir, "phase1_1d_separability.csv"), index=False
    )

    # 5. Audit of the Original Authors' `algoritmo.py` Train/Test Split
    X_all = df[features].values
    X_tr_orig, X_te_orig, y_tr_orig, y_te_orig = train_test_split(
        X_all, y, test_size=0.2, random_state=42
    )
    # Check exact 3-variable disjunctive rule discovered in forensic audit
    rule_3var = ((df["creatinina"] > 2.0) | (df["urea"] > 60.0) | (df["acetona"] > 1.5)).astype(int)
    rule_2var_serum = ((df["creatinina"] > 2.0) | (df["urea"] > 60.0)).astype(int)
    rule_1var_breath = (df["acetona"] > 1.5).astype(int)

    orig_split_audit = {
        "n_total": int(n_rows),
        "n_features": int(len(features)),
        "n_missing": n_missing,
        "n_exact_duplicates": n_exact_dups,
        "n_feature_duplicates": n_feature_dups,
        "min_pairwise_std_distance": min_pairwise_dist,
        "median_pairwise_std_distance": median_pairwise_dist,
        "class_balance": {str(k): int(v) for k, v in class_counts.items()},
        "authors_split_train_size": int(len(y_tr_orig)),
        "authors_split_test_size": int(len(y_te_orig)),
        "authors_split_train_pos": int(np.sum(y_tr_orig == 1)),
        "authors_split_train_neg": int(np.sum(y_tr_orig == 0)),
        "authors_split_test_pos": int(np.sum(y_te_orig == 1)),
        "authors_split_test_neg": int(np.sum(y_te_orig == 0)),
        "authors_split_majority_baseline_test_acc": float(np.mean(y_te_orig == 1)),
        "dt_depth1_full_acc": float(dt1_acc),
        "dt_depth2_full_acc": float(dt2_acc),
        "dt_depth3_full_acc": float(dt3_acc),
        "synthetic_rule_3var_formula": "renal == ((creatinina > 2.0) | (urea > 60.0) | (acetona > 1.5))",
        "synthetic_rule_3var_accuracy": float(accuracy_score(y, rule_3var)),
        "synthetic_rule_3var_mismatches": int(np.sum(y != rule_3var)),
        "synthetic_rule_serum_only_formula": "renal == ((creatinina > 2.0) | (urea > 60.0))",
        "synthetic_rule_serum_only_accuracy": float(accuracy_score(y, rule_2var_serum)),
        "synthetic_rule_serum_only_bacc": float(balanced_accuracy_score(y, rule_2var_serum)),
        "synthetic_rule_acetone_only_formula": "renal == (acetona > 1.5)",
        "synthetic_rule_acetone_only_accuracy": float(accuracy_score(y, rule_1var_breath)),
        "synthetic_rule_acetone_only_bacc": float(balanced_accuracy_score(y, rule_1var_breath)),
        "dt_depth2_rules": dt2_rules_text,
        "dt_depth3_rules": dt3_rules_text,
    }
    with open(os.path.join(results_dir, "phase1_summary_audit.json"), "w") as f:
        json.dump(orig_split_audit, f, indent=2)

    # 6. Generate Publication-Grade Phase 1 Figures
    # Figure 1: Per-Feature Distributions by Class (Violin + Strip + Boxplot)
    fig, axes = plt.subplots(3, 3, figsize=(13, 10))
    axes = axes.flatten()
    palette = {0: "#1f77b4", 1: "#d62728", "0": "#1f77b4", "1": "#d62728"}
    for idx, col in enumerate(features):
        ax = axes[idx]
        en_name, unit, susp_bounds = FEATURE_META[col]
        row_info = audit_df[audit_df["feature"] == col].iloc[0]

        sns.violinplot(
            data=df, x="renal", y=col, ax=ax, palette=palette,
            inner=None, alpha=0.3, cut=0
        )
        sns.boxplot(
            data=df, x="renal", y=col, ax=ax, width=0.22,
            boxprops=dict(facecolor="none", edgecolor="black", linewidth=1.2),
            whiskerprops=dict(color="black", linewidth=1.2),
            capprops=dict(color="black", linewidth=1.2),
            medianprops=dict(color="black", linewidth=1.8),
            showfliers=False,
        )
        sns.stripplot(
            data=df, x="renal", y=col, ax=ax, palette=palette,
            size=4.5, jitter=0.18, alpha=0.85, edgecolor="white", linewidth=0.4
        )
        ax.set_title(
            f"{en_name} ({col})\nAUROC={row_info['auroc_aligned']:.3f}, p={row_info['mannwhitney_p']:.2e}",
            fontsize=9.5, fontweight="bold"
        )
        ax.set_xlabel("Class (0 = Control, 1 = CKD)")
        ax.set_ylabel(f"{en_name} [{unit}]")
        ax.set_xticklabels(["Control (n=12)", "CKD (n=88)"])
        ax.grid(axis="y", linestyle="--", alpha=0.4)

    plt.suptitle(
        "Phase 1 Data Audit: Feature Distributions Stratified by Renal Status (N = 100)",
        fontsize=13, fontweight="bold", y=1.01
    )
    plt.tight_layout()
    fig.savefig(os.path.join(figures_dir, "fig1_feature_distributions.pdf"))
    fig.savefig(os.path.join(figures_dir, "fig1_feature_distributions.png"), dpi=300)
    plt.close(fig)

    # Figure 2: Correlation Matrix + Univariate AUROC & Mutual Information Barplot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.5), gridspec_kw={"width_ratios": [1.15, 1.0]})

    # Panel A: Pearson correlation heatmap
    short_labels = [f"{c}" for c in features + ["renal"]]
    sns.heatmap(
        corr_pearson, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1,
        cbar_kws={"label": "Pearson r"}, ax=ax1, square=True, linewidths=0.5,
        annot_kws={"size": 8}
    )
    ax1.set_title("(a) Inter-Feature & Label Pearson Correlation Matrix", fontweight="bold")

    # Panel B: Univariate AUROC (with 95% CI) and Mutual Information
    sorted_audit = audit_df.sort_values("auroc_aligned", ascending=True)
    y_pos = np.arange(len(sorted_audit))
    aurocs = sorted_audit["auroc_aligned"].values
    ci_l = aurocs - sorted_audit["auroc_ci95_low"].values
    ci_h = sorted_audit["auroc_ci95_high"].values - aurocs

    bars = ax2.barh(
        y_pos, aurocs, xerr=[ci_l, ci_h], capsize=3,
        color=["#d62728" if a > 0.7 else "#7f7f7f" for a in aurocs],
        alpha=0.85, edgecolor="black", height=0.6
    )
    ax2.axvline(0.5, color="black", linestyle="--", linewidth=1.0, label="Random Chance (0.50)")
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([f"{r['english_name']}\n({r['feature']})" for _, r in sorted_audit.iterrows()])
    ax2.set_xlim(0.35, 1.05)
    ax2.set_xlabel("Polarity-Aligned Univariate AUROC (with 95% Bootstrap CI)")
    ax2.set_title("(b) Univariate Discriminative Power & Mutual Information", fontweight="bold")
    for idx_b, (_, r) in enumerate(sorted_audit.iterrows()):
        ax2.text(
            min(r["auroc_ci95_high"] + 0.015, 0.96), idx_b,
            f"MI={r['mutual_info']:.3f}", va="center", fontsize=8
        )
    ax2.grid(axis="x", linestyle="--", alpha=0.4)
    ax2.legend(loc="lower right")

    plt.tight_layout()
    fig.savefig(os.path.join(figures_dir, "fig2_correlation_and_univariate.pdf"))
    fig.savefig(os.path.join(figures_dir, "fig2_correlation_and_univariate.png"), dpi=300)
    plt.close(fig)

    # Figure 3: 2D Separability & Synthetic Threshold Forensics
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.5))

    # Panel A: Creatinina vs Urea (Diagnostic Circularity / Exact Rule Forensics)
    ax = axes[0]
    for cls, color, marker, lbl in [(0, "#1f77b4", "o", "Control (renal=0, n=12)"), (1, "#d62728", "^", "CKD (renal=1, n=88)")]:
        sub = df[df["renal"] == cls]
        ax.scatter(
            sub["creatinina"], sub["urea"], c=color, marker=marker, s=55,
            alpha=0.85, edgecolors="black", linewidth=0.5, label=lbl
        )
    # Highlight the max creatinina and urea of Class 0
    max_c0_creat = c0_df["creatinina"].max()
    max_c0_urea = c0_df["urea"].max()
    ax.axvline(2.0, color="#2ca02c", linestyle="--", linewidth=1.5, label="Creatinine = 2.0 mg/dL")
    ax.axhline(60.0, color="#ff7f0e", linestyle=":", linewidth=1.5, label="Urea = 60.0 mg/dL")
    ax.fill_between([0, 2.0], 0, 60.0, color="#1f77b4", alpha=0.10)
    ax.set_xlim(0.3, 6.2)
    ax.set_ylim(5, 125)
    ax.set_xlabel("Serum Creatinine (creatinina) [mg/dL]")
    ax.set_ylabel("Blood Urea (urea) [mg/dL]")
    ax.set_title("(a) Serum Markers: Creatinine vs. Urea", fontweight="bold")
    ax.legend(loc="upper left", fontsize=7.8)
    ax.grid(True, linestyle="--", alpha=0.4)

    # Panel B: Creatinina vs Acetona (Check if Acetone adds threshold boundary inside Creat<2 & Urea<60)
    ax = axes[1]
    for cls, color, marker, lbl in [(0, "#1f77b4", "o", "Control (renal=0)"), (1, "#d62728", "^", "CKD (renal=1)")]:
        sub = df[df["renal"] == cls]
        ax.scatter(
            sub["creatinina"], sub["acetona"], c=color, marker=marker, s=55,
            alpha=0.85, edgecolors="black", linewidth=0.5, label=lbl
        )
    ax.axvline(2.0, color="#2ca02c", linestyle="--", linewidth=1.5, label="Creatinine = 2.0 mg/dL")
    ax.axhline(1.5, color="#9467bd", linestyle="-.", linewidth=1.5, label="Acetone = 1.5 ppm")
    ax.set_xlabel("Serum Creatinine (creatinina) [mg/dL]")
    ax.set_ylabel("Breath Acetone (acetona) [ppm]")
    ax.set_title("(b) Creatinine vs. Breath Acetone", fontweight="bold")
    ax.legend(loc="upper right", fontsize=7.8)
    ax.grid(True, linestyle="--", alpha=0.4)

    # Panel C: Breath Biomarkers Only (Acetone vs Ammonia colored by class)
    ax = axes[2]
    for cls, color, marker, lbl in [(0, "#1f77b4", "o", "Control (renal=0)"), (1, "#d62728", "^", "CKD (renal=1)")]:
        sub = df[df["renal"] == cls]
        ax.scatter(
            sub["acetona"], sub["amoniaco"], c=color, marker=marker, s=55,
            alpha=0.85, edgecolors="black", linewidth=0.5, label=lbl
        )
    ax.axvline(1.5, color="#9467bd", linestyle="-.", linewidth=1.5, label="Acetone = 1.5 ppm")
    ax.set_xlabel("Breath Acetone (acetona) [ppm]")
    ax.set_ylabel("Breath Ammonia (amoniaco) [ppm]")
    ax.set_title("(c) Breath Space: Acetone vs. Ammonia", fontweight="bold")
    ax.legend(loc="lower right", fontsize=7.8)
    ax.grid(True, linestyle="--", alpha=0.4)

    plt.tight_layout()
    fig.savefig(os.path.join(figures_dir, "fig3_separability_forensics.pdf"))
    fig.savefig(os.path.join(figures_dir, "fig3_separability_forensics.png"), dpi=300)
    plt.close(fig)

    print("Phase 1 Audit completed successfully.")
    return audit_df, sep_2d_df, orig_split_audit


if __name__ == "__main__":
    run_phase1_audit()
