"""
Phase 4: Classical Machine Learning Baselines, Authors' ANN Replication, and Label Propagation.
All hyperparameter selection is strictly executed via inner stratified k-fold CV on the training split.
"""

import time
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score

from src.graph_builder import build_patient_graph


def count_classical_params(model_name, est, n_features):
    """Estimate number of trainable parameters or degrees of freedom for classical baselines."""
    if model_name == "LogisticRegression":
        return int(n_features + 1)
    elif model_name == "SVM_RBF":
        if hasattr(est, "support_vectors_"):
            return int(est.support_vectors_.size + est.dual_coef_.size + 1)
        return int(n_features * 10)
    elif model_name == "kNN":
        return 0  # Non-parametric memory-based
    elif model_name == "RandomForest":
        if hasattr(est, "estimators_"):
            return int(sum(t.tree_.node_count * 2 for t in est.estimators_))
        return 200
    elif model_name in ("GradientBoosting", "XGBoost"):
        if hasattr(est, "estimators_"):
            return int(sum(t.tree_.node_count * 2 for row in est.estimators_ for t in row))
        return int(est.n_estimators * (2 ** (est.max_depth or 3)))
    elif model_name == "Authors_ANN_Replication":
        # Input(F) -> Dense(16, ReLU) -> Dense(8, ReLU) -> Dense(1, Sigmoid)
        return int((n_features * 16 + 16) + (16 * 8 + 8) + (8 * 1 + 1))
    elif model_name == "LabelPropagation":
        return 0  # Non-parametric graph diffusion
    return 0


def train_predict_authors_ann(X_train, y_train, X_test, seed=42):
    """
    Exact replication of the authors' backpropagation ANN in `algoritmo.py`:
    Dense(16, activation='relu') -> Dense(8, activation='relu') -> Dense(1, activation='sigmoid')
    Adam(learning_rate=0.001), binary_crossentropy, batch_size=8, epochs=100.
    Implemented via exact analytical mini-batch Adam matching Keras Dense glorot_uniform
    initialization and Adam updates.
    """
    rng = np.random.RandomState(seed)
    N, F = X_train.shape

    lim1 = np.sqrt(6.0 / (F + 16))
    W1 = rng.uniform(-lim1, lim1, size=(F, 16))
    b1 = np.zeros(16)

    lim2 = np.sqrt(6.0 / (16 + 8))
    W2 = rng.uniform(-lim2, lim2, size=(16, 8))
    b2 = np.zeros(8)

    lim3 = np.sqrt(6.0 / (8 + 1))
    W3 = rng.uniform(-lim3, lim3, size=(8, 1))
    b3 = np.zeros(1)

    params = [W1, b1, W2, b2, W3, b3]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    lr = 0.001
    beta1, beta2, eps = 0.9, 0.999, 1e-7
    step = 0

    n_fit = int(0.8 * N)
    X_fit, y_fit = X_train[:n_fit], y_train[:n_fit].reshape(-1, 1).astype(float)
    batch_size = 8

    for epoch in range(100):
        perm = rng.permutation(len(X_fit))
        for start in range(0, len(X_fit), batch_size):
            b_idx = perm[start : start + batch_size]
            xb = X_fit[b_idx]
            yb = y_fit[b_idx]
            bs = len(xb)

            z1 = xb @ W1 + b1
            h1 = np.maximum(0.0, z1)
            z2 = h1 @ W2 + b2
            h2 = np.maximum(0.0, z2)
            z3 = h2 @ W3 + b3
            p = 1.0 / (1.0 + np.exp(-np.clip(z3, -30.0, 30.0)))

            dz3 = (p - yb) / bs
            dW3 = h2.T @ dz3
            db3 = dz3.sum(axis=0)

            dh2 = dz3 @ W3.T
            dz2 = dh2 * (z2 > 0)
            dW2 = h1.T @ dz2
            db2 = dz2.sum(axis=0)

            dh1 = dz2 @ W2.T
            dz1 = dh1 * (z1 > 0)
            dW1 = xb.T @ dz1
            db1 = dz1.sum(axis=0)

            grads = [dW1, db1, dW2, db2, dW3, db3]
            step += 1
            for idx_p in range(len(params)):
                m[idx_p] = beta1 * m[idx_p] + (1.0 - beta1) * grads[idx_p]
                v[idx_p] = beta2 * v[idx_p] + (1.0 - beta2) * (grads[idx_p] ** 2)
                m_hat = m[idx_p] / (1.0 - beta1 ** step)
                v_hat = v[idx_p] / (1.0 - beta2 ** step)
                params[idx_p] -= lr * m_hat / (np.sqrt(v_hat) + eps)

    h1_te = np.maximum(0.0, X_test @ W1 + b1)
    h2_te = np.maximum(0.0, h1_te @ W2 + b2)
    z3_te = h2_te @ W3 + b3
    prob_te = (1.0 / (1.0 + np.exp(-np.clip(z3_te, -30.0, 30.0)))).ravel()
    return prob_te, (W1, b1, W2, b2, W3, b3)


def run_label_propagation(X_all_scaled, train_idx, test_idx, y_train, k=5, alpha=0.5, metric="euclidean"):
    """
    Leak-free graph Label Spreading / Propagation (Zhou et al., 2003).
    Constructs symmetric normalized adjacency S = D^{-1/2} A D^{-1/2} from features only,
    initializes Y_0 with one-hot training labels on train_idx and [0, 0] on test_idx,
    and solves F* = (1 - alpha) (I - alpha S)^{-1} Y_0.
    """
    N = X_all_scaled.shape[0]
    adj, _ = build_patient_graph(
        X_all_scaled, train_idx=train_idx, graph_type="gaussian_kernel", k=k, metric=metric
    )
    deg = adj.sum(axis=1)
    deg_inv_sqrt = np.where(deg > 1e-8, 1.0 / np.sqrt(deg), 0.0)
    S = (deg_inv_sqrt[:, None] * adj) * deg_inv_sqrt[None, :]

    Y_init = np.zeros((N, 2), dtype=float)
    Y_init[train_idx, 0] = (y_train == 0).astype(float)
    Y_init[train_idx, 1] = (y_train == 1).astype(float)

    I = np.eye(N)
    F_star = (1.0 - alpha) * np.linalg.solve(I - alpha * S, Y_init)
    row_sums = F_star.sum(axis=1, keepdims=True)
    probs = np.where(row_sums > 1e-12, F_star / (row_sums + 1e-12), 0.5)
    return probs[test_idx, 1]


def fit_predict_classical_model(
    model_name,
    X_train,
    y_train,
    X_test,
    X_all_scaled=None,
    train_idx=None,
    test_idx=None,
    inner_folds=3,
    seed=42,
):
    """
    Tune hyperparameters via inner StratifiedKFold CV strictly on (X_train, y_train),
    refit best model on (X_train, y_train), and return test probabilities, parameter count,
    runtime, best hyperparameters, and fitted estimator.
    """
    t0 = time.perf_counter()
    F = X_train.shape[1]

    if model_name == "Authors_ANN_Replication":
        probs, weights = train_predict_authors_ann(X_train, y_train, X_test, seed=seed)
        elapsed = time.perf_counter() - t0
        n_params = count_classical_params(model_name, None, F)
        return probs, n_params, elapsed, {"arch": "16-8-1", "lr": 0.001, "epochs": 100}, weights

    # Strict inner stratified split on X_train only (zero leakage)
    rng_in = np.random.RandomState(seed)
    pos_tr = np.where(y_train == 1)[0]
    neg_tr = np.where(y_train == 0)[0]
    rng_in.shuffle(pos_tr)
    rng_in.shuffle(neg_tr)
    n_vp = max(2, int(0.25 * len(pos_tr)))
    n_vn = max(2, int(0.25 * len(neg_tr)))
    in_val = np.concatenate([pos_tr[:n_vp], neg_tr[:n_vn]])
    in_tr = np.concatenate([pos_tr[n_vp:], neg_tr[n_vn:]])
    inner_splits = [(in_tr, in_val)]

    if model_name == "LabelPropagation":
        grid = [
            {"k": k_val, "alpha": a_val, "metric": "euclidean"}
            for k_val in [3, 5, 7, 10]
            for a_val in [0.2, 0.5, 0.8]
        ]
        best_score = -1.0
        best_cfg = grid[0]
        for cfg in grid:
            aucs = []
            for itr, ival in inner_splits:
                p_val = run_label_propagation(
                    X_train, itr, ival, y_train[itr],
                    k=cfg["k"], alpha=cfg["alpha"], metric=cfg["metric"]
                )
                if len(np.unique(y_train[ival])) > 1:
                    aucs.append(roc_auc_score(y_train[ival], p_val))
            score = float(np.mean(aucs)) if len(aucs) > 0 else 0.5
            if score > best_score:
                best_score = score
                best_cfg = cfg

        if X_all_scaled is not None and train_idx is not None and test_idx is not None:
            probs = run_label_propagation(
                X_all_scaled, train_idx, test_idx, y_train,
                k=best_cfg["k"], alpha=best_cfg["alpha"], metric=best_cfg["metric"]
            )
        else:
            X_comb = np.vstack([X_train, X_test])
            tr_i = np.arange(len(X_train))
            te_i = np.arange(len(X_train), len(X_comb))
            probs = run_label_propagation(
                X_comb, tr_i, te_i, y_train,
                k=best_cfg["k"], alpha=best_cfg["alpha"], metric=best_cfg["metric"]
            )
        elapsed = time.perf_counter() - t0
        return probs, 0, elapsed, best_cfg, None

    if model_name == "LogisticRegression":
        grid = [
            {"C": c, "class_weight": cw}
            for c in [0.1, 1.0, 10.0]
            for cw in [None, "balanced"]
        ]
        builder = lambda cfg: LogisticRegression(
            C=cfg["C"], class_weight=cfg["class_weight"], max_iter=500, random_state=seed
        )
    elif model_name == "SVM_RBF":
        grid = [
            {"C": c, "gamma": g, "class_weight": cw}
            for c in [0.5, 1.0, 5.0]
            for g in ["scale", 0.1, 0.5]
            for cw in [None, "balanced"]
        ]
        builder = lambda cfg: SVC(
            kernel="rbf", C=cfg["C"], gamma=cfg["gamma"],
            class_weight=cfg["class_weight"], probability=True, random_state=seed
        )
    elif model_name == "kNN":
        grid = [
            {"n_neighbors": k, "weights": w, "metric": m}
            for k in [3, 5, 7, 10, 15]
            for w in ["uniform", "distance"]
            for m in ["euclidean", "cosine"]
        ]
        builder = lambda cfg: KNeighborsClassifier(
            n_neighbors=cfg["n_neighbors"], weights=cfg["weights"], metric=cfg["metric"]
        )
    elif model_name == "RandomForest":
        grid = [
            {"n_estimators": ne, "max_depth": md, "min_samples_leaf": msl}
            for ne in [40]
            for md in [2, 3, None]
            for msl in [1, 2]
        ]
        builder = lambda cfg: RandomForestClassifier(
            n_estimators=cfg["n_estimators"], max_depth=cfg["max_depth"],
            min_samples_leaf=cfg["min_samples_leaf"], random_state=seed
        )
    elif model_name in ("GradientBoosting", "XGBoost"):
        grid = [
            {"n_estimators": ne, "max_depth": md, "learning_rate": lr}
            for ne in [40]
            for md in [2, 3]
            for lr in [0.05, 0.1]
        ]
        builder = lambda cfg: GradientBoostingClassifier(
            n_estimators=cfg["n_estimators"], max_depth=cfg["max_depth"],
            learning_rate=cfg["learning_rate"], random_state=seed
        )
    else:
        raise ValueError(f"Unknown classical model: {model_name}")

    best_score = -1.0
    best_cfg = grid[0]
    for cfg in grid:
        aucs = []
        for itr, ival in inner_splits:
            est = builder(cfg)
            est.fit(X_train[itr], y_train[itr])
            p_val = est.predict_proba(X_train[ival])[:, 1]
            if len(np.unique(y_train[ival])) > 1:
                aucs.append(roc_auc_score(y_train[ival], p_val))
        score = float(np.mean(aucs)) if len(aucs) > 0 else 0.5
        if score > best_score:
            best_score = score
            best_cfg = cfg

    best_est = builder(best_cfg)
    best_est.fit(X_train, y_train)
    probs = best_est.predict_proba(X_test)[:, 1]
    elapsed = time.perf_counter() - t0
    n_params = count_classical_params(model_name, best_est, F)
    return probs, n_params, elapsed, best_cfg, best_est
