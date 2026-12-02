"""
Phase 5: Evaluation Metrics, Calibration, Bootstrap Confidence Intervals,
and Non-Parametric / Corrected Parametric Statistical Hypothesis Tests.
"""

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    confusion_matrix,
    matthews_corrcoef,
    brier_score_loss,
)


def compute_ece(y_true, y_prob, n_bins=10):
    """Expected Calibration Error (ECE) with n_bins equal-width probability bins."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for b_idx in range(n_bins):
        low, high = bins[b_idx], bins[b_idx + 1]
        if b_idx == 0:
            mask = (y_prob >= low) & (y_prob <= high)
        else:
            mask = (y_prob > low) & (y_prob <= high)
        if np.any(mask):
            acc_bin = np.mean(y_true[mask])
            conf_bin = np.mean(y_prob[mask])
            ece += (np.sum(mask) / n) * np.abs(acc_bin - conf_bin)
    return float(ece)


def evaluate_predictions(y_true, y_prob, threshold=0.5):
    """Compute all 10 required Phase 5 evaluation metrics on a single fold."""
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.clip(np.nan_to_num(np.asarray(y_prob, dtype=float), nan=0.5), 0.0, 1.0)
    y_pred = (y_prob >= threshold).astype(int)

    if len(np.unique(y_true)) > 1:
        auroc = float(roc_auc_score(y_true, y_prob))
        auprc = float(average_precision_score(y_true, y_prob))
    else:
        auroc = np.nan
        auprc = np.nan

    acc = float(accuracy_score(y_true, y_pred))
    bacc = float(balanced_accuracy_score(y_true, y_pred))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    sens = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    spec = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    mcc = float(matthews_corrcoef(y_true, y_pred))
    brier = float(brier_score_loss(y_true, y_prob))
    ece = compute_ece(y_true, y_prob, n_bins=10)

    return {
        "auroc": auroc,
        "auprc": auprc,
        "accuracy": acc,
        "balanced_accuracy": bacc,
        "f1": f1,
        "sensitivity": sens,
        "specificity": spec,
        "mcc": mcc,
        "brier": brier,
        "ece": ece,
    }


def bootstrap_ci(values, n_boot=1000, seed=42):
    """Compute 95% percentile bootstrap confidence interval for the mean of fold scores."""
    vals = np.asarray(values, dtype=float)
    vals = vals[~np.isnan(vals)]
    if len(vals) == 0:
        return np.nan, np.nan
    rng = np.random.RandomState(seed)
    boot_means = np.mean(rng.choice(vals, size=(n_boot, len(vals)), replace=True), axis=1)
    return float(np.percentile(boot_means, 2.5)), float(np.percentile(boot_means, 97.5))


def cliffs_delta(x, y):
    """Non-parametric Cliff's delta effect size in [-1, 1]."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    diff = x[:, None] - y[None, :]
    n_gt = np.sum(diff > 0)
    n_lt = np.sum(diff < 0)
    return float((n_gt - n_lt) / (len(x) * len(y)))


def nadeau_bengio_ttest(scores_a, scores_b, n_test=10, n_train=90):
    """
    Nadeau & Bengio (2003) variance-corrected resampled paired t-test
    for repeated k-fold cross-validation.
    """
    d = np.asarray(scores_a, dtype=float) - np.asarray(scores_b, dtype=float)
    d = d[~np.isnan(d)]
    J = len(d)
    if J < 2:
        return 0.0, 1.0
    mean_d = float(np.mean(d))
    var_d = float(np.var(d, ddof=1))
    if var_d < 1e-15:
        return 0.0, 1.0
    corr_factor = (1.0 / J) + (float(n_test) / float(n_train))
    se_nb = np.sqrt(corr_factor * var_d)
    t_stat = mean_d / se_nb
    p_val = float(2.0 * stats.t.sf(np.abs(t_stat), df=J - 1))
    return float(t_stat), p_val


def holm_bonferroni(p_values):
    """Holm-Bonferroni step-down multiple-testing correction."""
    p_values = np.asarray(p_values, dtype=float)
    m = len(p_values)
    order = np.argsort(p_values)
    adj_p = np.empty(m, dtype=float)
    running_max = 0.0
    for rank_idx, orig_idx in enumerate(order):
        corrected = p_values[orig_idx] * (m - rank_idx)
        running_max = max(running_max, corrected)
        adj_p[orig_idx] = min(1.0, running_max)
    return adj_p


def run_statistical_comparisons(fold_df, metric="auroc", n_test=10, n_train=90):
    """
    Given fold-level results DataFrame with columns ['scenario', 'protocol', 'model', 'fold', metric],
    computes:
      1. Friedman omnibus test + average ranks + Nemenyi critical difference (CD)
      2. All pairwise comparisons (Wilcoxon signed-rank, Holm-adjusted p, Nadeau-Bengio t-test,
         paired Cohen's d_z, Cliff's delta).
    """
    friedman_rows = []
    pairwise_rows = []

    for (scen, prot), grp in fold_df.groupby(["scenario", "protocol"]):
        piv = grp.pivot(index="fold", columns="model", values=metric).dropna(axis=0, how="any")
        models = list(piv.columns)
        k_models = len(models)
        N_folds = len(piv)
        if k_models < 2 or N_folds < 2:
            continue

        mat = piv.values  # shape (N_folds, k_models)
        # Friedman test
        f_stat, f_pval = stats.friedmanchisquare(*[mat[:, i] for i in range(k_models)])

        # Compute ranks per fold (1 = best/highest for AUROC/acc, lowest for brier/ece)
        higher_is_better = metric not in ("brier", "ece")
        ranks = np.zeros_like(mat)
        for f_i in range(N_folds):
            row_vals = -mat[f_i] if higher_is_better else mat[f_i]
            ranks[f_i] = stats.rankdata(row_vals, method="average")
        avg_ranks = np.mean(ranks, axis=0)

        # Nemenyi Critical Difference at alpha = 0.05
        # q_alpha for studentized range divided by sqrt(2)
        q_alpha = stats.studentized_range.ppf(0.95, k_models, np.inf) / np.sqrt(2.0)
        nemenyi_cd = float(q_alpha * np.sqrt(k_models * (k_models + 1.0) / (6.0 * N_folds)))

        for m_idx, m_name in enumerate(models):
            friedman_rows.append({
                "scenario": scen,
                "protocol": prot,
                "metric": metric,
                "model": m_name,
                "mean_score": float(np.mean(mat[:, m_idx])),
                "std_score": float(np.std(mat[:, m_idx], ddof=1)),
                "avg_rank": float(avg_ranks[m_idx]),
                "friedman_chi2": float(f_stat),
                "friedman_p": float(f_pval),
                "nemenyi_cd_05": nemenyi_cd,
                "n_folds": int(N_folds),
            })

        # Pairwise tests
        scen_pairs = []
        for i in range(k_models):
            for j in range(i + 1, k_models):
                m_a, m_b = models[i], models[j]
                sa, sb = mat[:, i], mat[:, j]
                diff = sa - sb
                mean_diff = float(np.mean(diff))
                std_diff = float(np.std(diff, ddof=1))
                cohen_dz = mean_diff / (std_diff + 1e-12)
                c_delta = cliffs_delta(sa, sb)

                # Wilcoxon signed-rank test
                if np.allclose(diff, 0.0):
                    w_stat, w_pval = 0.0, 1.0
                else:
                    try:
                        res_w = stats.wilcoxon(sa, sb, zero_method="zsplit", alternative="two-sided")
                        w_stat, w_pval = float(res_w.statistic), float(res_w.pvalue)
                    except Exception:
                        w_stat, w_pval = 0.0, 1.0

                # Nadeau-Bengio corrected t-test
                nb_t, nb_p = nadeau_bengio_ttest(sa, sb, n_test=n_test, n_train=n_train)

                # Nemenyi rank difference p-value
                rank_diff = abs(avg_ranks[i] - avg_ranks[j])
                se_rank = np.sqrt(k_models * (k_models + 1.0) / (6.0 * N_folds))
                q_emp = (rank_diff / se_rank) * np.sqrt(2.0)
                nemenyi_p = float(1.0 - stats.studentized_range.cdf(q_emp, k_models, np.inf))

                scen_pairs.append({
                    "scenario": scen,
                    "protocol": prot,
                    "metric": metric,
                    "model_a": m_a,
                    "model_b": m_b,
                    "mean_a": float(np.mean(sa)),
                    "mean_b": float(np.mean(sb)),
                    "mean_diff_a_minus_b": mean_diff,
                    "cohens_dz": float(cohen_dz),
                    "cliffs_delta": float(c_delta),
                    "wilcoxon_stat": w_stat,
                    "wilcoxon_p_raw": w_pval,
                    "nadeau_bengio_t": nb_t,
                    "nadeau_bengio_p_raw": nb_p,
                    "rank_diff": float(rank_diff),
                    "nemenyi_p": nemenyi_p,
                    "nemenyi_sig_05": bool(rank_diff > nemenyi_cd),
                })

        if len(scen_pairs) > 0:
            sp_df = pd.DataFrame(scen_pairs)
            sp_df["wilcoxon_p_holm"] = holm_bonferroni(sp_df["wilcoxon_p_raw"].values)
            sp_df["nadeau_bengio_p_holm"] = holm_bonferroni(sp_df["nadeau_bengio_p_raw"].values)
            pairwise_rows.extend(sp_df.to_dict("records"))

    return pd.DataFrame(friedman_rows), pd.DataFrame(pairwise_rows)
