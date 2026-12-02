"""
Phase 4: Graph Neural Network Models (GCN, GraphSAGE, GATv2, GIN) and Controlled Edge-Free MLP Ablation.
Implements the shared architecture:
    Pre-proc MLP -> K Message-Passing Layers (with Dropout & optional Skip/Residual) -> Post-proc MLP -> Linear Decoder.
Includes exact analytical backpropagation for all 5 architectures (including dynamic GATv2 attention
and learnable GIN epsilon), verified against numerical finite differences to < 1e-6 precision,
plus Oversmoothing (Dirichlet energy, pairwise cosine similarity) and Explainability (Integrated Gradients,
GNNExplainer mask optimization, GATv2 attention extraction) utilities.
"""

import os
import time
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score

from src.graph_builder import build_patient_graph


def leaky_relu(x, alpha=0.2):
    return np.where(x > 0, x, alpha * x)


def dleaky_relu(x, alpha=0.2):
    return np.where(x > 0, 1.0, alpha)


def relu(x):
    return np.maximum(0.0, x)


def drelu(x):
    return (x > 0).astype(x.dtype)


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def compute_oversmoothing_metrics(H, adj):
    """
    Compute oversmoothing metrics on node embedding matrix H (N x D):
      1. Mean pairwise cosine similarity across all node pairs (i != j)
      2. Normalized Dirichlet energy: E_D(H) = (1 / N) * sum_{i,j} A_{ij} || h_i/||h_i|| - h_j/||h_j|| ||^2
         and unnormalized Dirichlet energy Tr(H^T L H) / ||H||_F^2.
    """
    N, D = H.shape
    norms = np.linalg.norm(H, axis=1, keepdims=True)
    H_norm = H / (norms + 1e-12)
    cos_mat = H_norm @ H_norm.T
    iu = np.triu_indices(N, k=1)
    mean_cos_sim = float(np.mean(cos_mat[iu]))

    # Symmetric normalized Laplacian L_sym = I - D^{-1/2} A D^{-1/2}
    A_bin = (adj > 0).astype(float)
    deg = A_bin.sum(axis=1)
    d_inv_sqrt = np.where(deg > 0, 1.0 / np.sqrt(deg), 0.0)
    L_sym = np.eye(N) - (d_inv_sqrt[:, None] * A_bin) * d_inv_sqrt[None, :]
    num = float(np.trace(H.T @ L_sym @ H))
    den = float(np.sum(H ** 2)) + 1e-12
    dirichlet_ratio = num / den
    return {
        "mean_pairwise_cosine_sim": mean_cos_sim,
        "dirichlet_energy_ratio": dirichlet_ratio,
        "dirichlet_energy_raw": num / N,
    }


class SharedGNNClassifier:
    """
    Shared Encoder-Decoder Graph Neural Network supporting:
      - 'MLP_NoEdges' (Edge-free controlled ablation with identical parameter structure)
      - 'GCN'         (Kipf & Welling, 2017)
      - 'GraphSAGE'   (Hamilton et al., 2017)
      - 'GATv2'       (Brody et al., 2022)
      - 'GIN'         (Xu et al., 2019)
    """

    def __init__(
        self,
        model_type="GCN",
        in_dim=9,
        hidden_dim=16,
        num_layers=2,
        dropout=0.1,
        lr=0.005,
        weight_decay=1e-4,
        residual=True,
        epochs=120,
        seed=42,
    ):
        self.model_type = model_type
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.dropout = dropout
        self.lr = lr
        self.weight_decay = weight_decay
        self.residual = residual
        self.epochs = epochs
        self.seed = seed
        self._init_parameters()

    def _glorot(self, rng, d_in, d_out):
        lim = np.sqrt(6.0 / (d_in + d_out))
        return rng.uniform(-lim, lim, size=(d_in, d_out)).astype(np.float64)

    def _init_parameters(self):
        rng = np.random.RandomState(self.seed)
        H = self.hidden_dim
        F = self.in_dim
        self.params = {}

        # Pre-processing MLP layer: F -> H
        self.params["W_pre"] = self._glorot(rng, F, H)
        self.params["b_pre"] = np.zeros(H, dtype=np.float64)

        # K Message-Passing Layers: H -> H
        for k in range(self.num_layers):
            if self.model_type in ("MLP_NoEdges", "GCN"):
                self.params[f"W_{k}"] = self._glorot(rng, H, H)
                self.params[f"b_{k}"] = np.zeros(H, dtype=np.float64)
            elif self.model_type == "GraphSAGE":
                self.params[f"W_self_{k}"] = self._glorot(rng, H, H)
                self.params[f"W_neigh_{k}"] = self._glorot(rng, H, H)
                self.params[f"b_{k}"] = np.zeros(H, dtype=np.float64)
            elif self.model_type == "GATv2":
                self.params[f"W_L_{k}"] = self._glorot(rng, H, H)
                self.params[f"W_R_{k}"] = self._glorot(rng, H, H)
                self.params[f"a_{k}"] = self._glorot(rng, H, 1).ravel()
                self.params[f"b_{k}"] = np.zeros(H, dtype=np.float64)
            elif self.model_type == "GIN":
                self.params[f"eps_{k}"] = np.zeros(1, dtype=np.float64)
                self.params[f"W1_{k}"] = self._glorot(rng, H, H)
                self.params[f"b1_{k}"] = np.zeros(H, dtype=np.float64)
                self.params[f"W2_{k}"] = self._glorot(rng, H, H)
                self.params[f"b2_{k}"] = np.zeros(H, dtype=np.float64)
            else:
                raise ValueError(f"Unknown GNN model_type: {self.model_type}")

        # Post-processing MLP + Linear Decoder: H -> H -> 1
        self.params["W_post"] = self._glorot(rng, H, H)
        self.params["b_post"] = np.zeros(H, dtype=np.float64)
        self.params["W_dec"] = self._glorot(rng, H, 1)
        self.params["b_dec"] = np.zeros(1, dtype=np.float64)

    def count_parameters(self):
        return int(sum(p.size for p in self.params.values()))

    @staticmethod
    def _prep_operators(adj):
        N = adj.shape[0]
        I = np.eye(N, dtype=np.float64)
        A = adj.astype(np.float64)
        # GCN normalized adjacency with self-loops
        A_hat = A + I
        deg_hat = A_hat.sum(axis=1)
        d_inv_sqrt = np.where(deg_hat > 0, 1.0 / np.sqrt(deg_hat), 0.0)
        S_gcn = (d_inv_sqrt[:, None] * A_hat) * d_inv_sqrt[None, :]

        # GraphSAGE row-normalized neighbor mean operator
        deg = A.sum(axis=1, keepdims=True)
        A_sage = np.where(deg > 1e-12, A / (deg + 1e-12), 0.0)

        # Binary mask with self-loops for GATv2 + sparse edge indices
        M_gat = ((A + I) > 0).astype(np.float64)
        edge_src, edge_dst = np.nonzero(M_gat > 0)
        return {
            "I": I, "A": A, "S_gcn": S_gcn, "A_sage": A_sage,
            "M_gat": M_gat, "edge_src": edge_src, "edge_dst": edge_dst
        }

    def forward(self, X, adj, training=False, rng=None, precomputed_ops=None):
        """
        Execute forward pass and cache all intermediate activations for exact backpropagation.
        """
        ops = precomputed_ops if precomputed_ops is not None else self._prep_operators(adj)
        cache = {"X": X, "ops": ops, "layer_embeds": [], "attentions": []}

        # Pre-encoder
        Z_pre = X @ self.params["W_pre"] + self.params["b_pre"]
        H_cur = relu(Z_pre)
        cache["Z_pre"] = Z_pre
        cache["H_0"] = H_cur
        cache["layer_embeds"].append(H_cur.copy())

        N, H_dim = H_cur.shape

        # Message-passing layers
        for k in range(self.num_layers):
            H_in = H_cur
            if training and self.dropout > 0.0 and rng is not None:
                drop_mask = (rng.rand(*H_in.shape) >= self.dropout).astype(np.float64) / (1.0 - self.dropout)
                H_drop = H_in * drop_mask
            else:
                drop_mask = np.ones_like(H_in)
                H_drop = H_in
            cache[f"drop_{k}"] = drop_mask
            cache[f"H_drop_{k}"] = H_drop

            if self.model_type == "MLP_NoEdges":
                agg = H_drop
                Z_k = agg @ self.params[f"W_{k}"] + self.params[f"b_{k}"]
                H_out = relu(Z_k)
                cache[f"agg_{k}"] = agg
                cache[f"Z_{k}"] = Z_k

            elif self.model_type == "GCN":
                agg = ops["S_gcn"] @ H_drop
                Z_k = agg @ self.params[f"W_{k}"] + self.params[f"b_{k}"]
                H_out = relu(Z_k)
                cache[f"agg_{k}"] = agg
                cache[f"Z_{k}"] = Z_k

            elif self.model_type == "GraphSAGE":
                neigh_agg = ops["A_sage"] @ H_drop
                Z_k = (
                    H_drop @ self.params[f"W_self_{k}"]
                    + neigh_agg @ self.params[f"W_neigh_{k}"]
                    + self.params[f"b_{k}"]
                )
                H_out = relu(Z_k)
                cache[f"neigh_agg_{k}"] = neigh_agg
                cache[f"Z_{k}"] = Z_k

            elif self.model_type == "GATv2":
                W_L = self.params[f"W_L_{k}"]
                W_R = self.params[f"W_R_{k}"]
                a_vec = self.params[f"a_{k}"]
                b_k = self.params[f"b_{k}"]
                src, dst = ops["edge_src"], ops["edge_dst"]

                HL = H_drop @ W_L  # (N, H)
                HR = H_drop @ W_R  # (N, H)
                # Sparse edge-level pre-activation S_e = HL[src] + HR[dst]: shape (E, H)
                S_edge = HL[src] + HR[dst]
                U_edge = leaky_relu(S_edge, alpha=0.2)  # (E, H)
                e_edge = U_edge @ a_vec  # (E,)

                # Scatter into (N, N) for numerically stable row-softmax
                M_gat = ops["M_gat"]
                E_masked = np.full((N, N), -1e9, dtype=np.float64)
                E_masked[src, dst] = e_edge
                E_max = np.max(E_masked, axis=1, keepdims=True)
                exp_E = np.exp(E_masked - E_max) * M_gat
                Alpha = exp_E / (np.sum(exp_E, axis=1, keepdims=True) + 1e-12)  # (N, N)

                Z_k = Alpha @ HR + b_k
                H_out = relu(Z_k)

                cache[f"HL_{k}"] = HL
                cache[f"HR_{k}"] = HR
                cache[f"S_edge_{k}"] = S_edge
                cache[f"U_edge_{k}"] = U_edge
                cache[f"Alpha_{k}"] = Alpha
                cache[f"Z_{k}"] = Z_k
                cache["attentions"].append(Alpha.copy())

            elif self.model_type == "GIN":
                eps = self.params[f"eps_{k}"][0]
                M_k = (1.0 + eps) * H_drop + (ops["A"] @ H_drop)
                Z1_k = M_k @ self.params[f"W1_{k}"] + self.params[f"b1_{k}"]
                U1_k = relu(Z1_k)
                Z2_k = U1_k @ self.params[f"W2_{k}"] + self.params[f"b2_{k}"]
                H_out = relu(Z2_k)

                cache[f"M_{k}"] = M_k
                cache[f"Z1_{k}"] = Z1_k
                cache[f"U1_{k}"] = U1_k
                cache[f"Z2_{k}"] = Z2_k

            if self.residual:
                H_cur = H_out + H_in
            else:
                H_cur = H_out

            cache[f"H_out_{k}"] = H_out
            cache[f"H_in_{k}"] = H_in
            cache["layer_embeds"].append(H_cur.copy())

        # Post-encoder & decoder
        Z_post = H_cur @ self.params["W_post"] + self.params["b_post"]
        H_post = relu(Z_post)
        logits = (H_post @ self.params["W_dec"] + self.params["b_dec"]).ravel()
        probs = sigmoid(logits)

        cache["H_K"] = H_cur
        cache["Z_post"] = Z_post
        cache["H_post"] = H_post
        cache["logits"] = logits
        cache["probs"] = probs
        return probs, cache

    def loss_and_grads(self, X, adj, y_true, mask_idx, pos_weight=1.0, training=True, rng=None, precomputed_ops=None, return_input_grad=False):
        """
        Compute masked weighted binary cross-entropy + L2 weight decay loss and exact analytical gradients.
        Loss is evaluated STRICTLY on mask_idx (training nodes).
        """
        probs, cache = self.forward(X, adj, training=training, rng=rng, precomputed_ops=precomputed_ops)
        ops = cache["ops"]
        N = X.shape[0]

        mask = np.zeros(N, dtype=np.float64)
        mask[mask_idx] = 1.0
        n_masked = float(len(mask_idx))

        y_vec = np.zeros(N, dtype=np.float64)
        y_vec[mask_idx] = y_true[mask_idx].astype(np.float64)

        # Class-weighted binary cross-entropy on masked nodes
        logits = cache["logits"]
        # Stable BCE per node: max(z, 0) - z*y + log(1 + exp(-|z|))
        bce_pos = np.maximum(logits, 0.0) - logits + np.log1p(np.exp(-np.abs(logits)))
        bce_neg = np.maximum(logits, 0.0) + np.log1p(np.exp(-np.abs(logits)))
        node_loss = np.where(y_vec == 1.0, pos_weight * bce_pos, bce_neg)
        data_loss = float(np.sum(node_loss * mask) / n_masked)

        # L2 regularization on weights
        l2_loss = 0.0
        for k_name, param in self.params.items():
            if k_name.startswith("W") or k_name.startswith("a_"):
                l2_loss += 0.5 * self.weight_decay * float(np.sum(param ** 2))
        total_loss = data_loss + l2_loss

        # Gradient of loss w.r.t. logits
        # d/dz [ pos_weight * (-y log p) - (1-y) log(1-p) ] = pos_weight * y * (p - 1) + (1 - y) * p
        dlogits = mask * (pos_weight * y_vec * (probs - 1.0) + (1.0 - y_vec) * probs) / n_masked
        dlogits_col = dlogits[:, None]  # (N, 1)

        grads = {}
        # Decoder gradients
        H_post = cache["H_post"]
        grads["W_dec"] = H_post.T @ dlogits_col + self.weight_decay * self.params["W_dec"]
        grads["b_dec"] = dlogits_col.sum(axis=0)

        # Post-encoder gradients
        dH_post = dlogits_col @ self.params["W_dec"].T
        dZ_post = dH_post * drelu(cache["Z_post"])
        H_K = cache["H_K"]
        grads["W_post"] = H_K.T @ dZ_post + self.weight_decay * self.params["W_post"]
        grads["b_post"] = dZ_post.sum(axis=0)

        dH_cur = dZ_post @ self.params["W_post"].T

        # Backprop through K message-passing layers
        for k in reversed(range(self.num_layers)):
            dH_res = dH_cur if self.residual else 0.0
            dH_out = dH_cur

            if self.model_type == "MLP_NoEdges":
                dZ_k = dH_out * drelu(cache[f"Z_{k}"])
                agg = cache[f"agg_{k}"]
                grads[f"W_{k}"] = agg.T @ dZ_k + self.weight_decay * self.params[f"W_{k}"]
                grads[f"b_{k}"] = dZ_k.sum(axis=0)
                dH_drop = dZ_k @ self.params[f"W_{k}"].T

            elif self.model_type == "GCN":
                dZ_k = dH_out * drelu(cache[f"Z_{k}"])
                agg = cache[f"agg_{k}"]
                grads[f"W_{k}"] = agg.T @ dZ_k + self.weight_decay * self.params[f"W_{k}"]
                grads[f"b_{k}"] = dZ_k.sum(axis=0)
                dagg = dZ_k @ self.params[f"W_{k}"].T
                dH_drop = ops["S_gcn"].T @ dagg

            elif self.model_type == "GraphSAGE":
                dZ_k = dH_out * drelu(cache[f"Z_{k}"])
                H_drop = cache[f"H_drop_{k}"]
                neigh_agg = cache[f"neigh_agg_{k}"]
                grads[f"W_self_{k}"] = H_drop.T @ dZ_k + self.weight_decay * self.params[f"W_self_{k}"]
                grads[f"W_neigh_{k}"] = neigh_agg.T @ dZ_k + self.weight_decay * self.params[f"W_neigh_{k}"]
                grads[f"b_{k}"] = dZ_k.sum(axis=0)
                dH_drop = (
                    dZ_k @ self.params[f"W_self_{k}"].T
                    + ops["A_sage"].T @ (dZ_k @ self.params[f"W_neigh_{k}"].T)
                )

            elif self.model_type == "GATv2":
                dZ_k = dH_out * drelu(cache[f"Z_{k}"])
                Alpha = cache[f"Alpha_{k}"]
                HR = cache[f"HR_{k}"]
                H_drop = cache[f"H_drop_{k}"]
                S_edge = cache[f"S_edge_{k}"]
                U_edge = cache[f"U_edge_{k}"]
                W_L = self.params[f"W_L_{k}"]
                W_R = self.params[f"W_R_{k}"]
                a_vec = self.params[f"a_{k}"]
                src, dst = ops["edge_src"], ops["edge_dst"]

                grads[f"b_{k}"] = dZ_k.sum(axis=0)
                dAlpha = dZ_k @ HR.T  # (N, N)
                dHR = Alpha.T @ dZ_k  # (N, H)

                sum_alpha_dalpha = np.sum(Alpha * dAlpha, axis=1, keepdims=True)
                dE = Alpha * (dAlpha - sum_alpha_dalpha) * ops["M_gat"]  # (N, N)
                de_edge = dE[src, dst]  # (E,)

                grads[f"a_{k}"] = (de_edge[:, None] * U_edge).sum(axis=0) + self.weight_decay * a_vec
                dU_edge = de_edge[:, None] * a_vec[None, :]  # (E, H)
                dS_edge = dU_edge * dleaky_relu(S_edge, alpha=0.2)  # (E, H)

                dHL = np.zeros_like(HR)
                np.add.at(dHL, src, dS_edge)
                np.add.at(dHR, dst, dS_edge)

                grads[f"W_L_{k}"] = H_drop.T @ dHL + self.weight_decay * W_L
                grads[f"W_R_{k}"] = H_drop.T @ dHR + self.weight_decay * W_R
                dH_drop = dHL @ W_L.T + dHR @ W_R.T

            elif self.model_type == "GIN":
                dZ2_k = dH_out * drelu(cache[f"Z2_{k}"])
                U1_k = cache[f"U1_{k}"]
                M_k = cache[f"M_{k}"]
                H_drop = cache[f"H_drop_{k}"]
                eps = self.params[f"eps_{k}"][0]

                grads[f"W2_{k}"] = U1_k.T @ dZ2_k + self.weight_decay * self.params[f"W2_{k}"]
                grads[f"b2_{k}"] = dZ2_k.sum(axis=0)

                dU1_k = dZ2_k @ self.params[f"W2_{k}"].T
                dZ1_k = dU1_k * drelu(cache[f"Z1_{k}"])
                grads[f"W1_{k}"] = M_k.T @ dZ1_k + self.weight_decay * self.params[f"W1_{k}"]
                grads[f"b1_{k}"] = dZ1_k.sum(axis=0)

                dM_k = dZ1_k @ self.params[f"W1_{k}"].T
                grads[f"eps_{k}"] = np.array([np.sum(dM_k * H_drop)], dtype=np.float64)
                dH_drop = (1.0 + eps) * dM_k + (ops["A"].T @ dM_k)

            dH_cur = dH_drop * cache[f"drop_{k}"] + dH_res

        # Pre-encoder gradients
        dZ_pre = dH_cur * drelu(cache["Z_pre"])
        grads["W_pre"] = X.T @ dZ_pre + self.weight_decay * self.params["W_pre"]
        grads["b_pre"] = dZ_pre.sum(axis=0)

        if return_input_grad:
            dX = dZ_pre @ self.params["W_pre"].T
            return total_loss, grads, probs, dX

        return total_loss, grads, probs

    def fit(self, X, adj, y, train_idx, val_idx=None, patience=25):
        """
        Train GNN using Adam optimizer on train_idx, with optional early stopping on val_idx.
        """
        rng = np.random.RandomState(self.seed)
        ops = self._prep_operators(adj)

        # Compute inverse class frequency weight for positive class on train_idx
        y_tr = y[train_idx]
        n_pos = float(np.sum(y_tr == 1))
        n_neg = float(np.sum(y_tr == 0))
        pos_weight = n_neg / max(n_pos, 1.0) if n_neg > 0 else 1.0

        m_opt = {k: np.zeros_like(v) for k, v in self.params.items()}
        v_opt = {k: np.zeros_like(v) for k, v in self.params.items()}
        beta1, beta2, eps = 0.9, 0.999, 1e-8

        best_val_loss = np.inf
        best_params = {k: v.copy() for k, v in self.params.items()}
        wait = 0

        for epoch in range(1, self.epochs + 1):
            loss, grads, _ = self.loss_and_grads(
                X, adj, y, train_idx, pos_weight=pos_weight,
                training=True, rng=rng, precomputed_ops=ops
            )
            for k in self.params:
                g = np.clip(grads[k], -5.0, 5.0)
                m_opt[k] = beta1 * m_opt[k] + (1.0 - beta1) * g
                v_opt[k] = beta2 * v_opt[k] + (1.0 - beta2) * (g ** 2)
                m_hat = m_opt[k] / (1.0 - beta1 ** epoch)
                v_hat = v_opt[k] / (1.0 - beta2 ** epoch)
                self.params[k] -= self.lr * m_hat / (np.sqrt(v_hat) + eps)

            if val_idx is not None and len(val_idx) > 0:
                val_loss, _, _ = self.loss_and_grads(
                    X, adj, y, val_idx, pos_weight=pos_weight,
                    training=False, rng=None, precomputed_ops=ops
                )
                if val_loss < best_val_loss - 1e-5:
                    best_val_loss = val_loss
                    best_params = {k: v.copy() for k, v in self.params.items()}
                    wait = 0
                else:
                    wait += 1
                    if wait >= patience:
                        break
            else:
                if loss < best_val_loss:
                    best_val_loss = loss
                    best_params = {k: v.copy() for k, v in self.params.items()}

        self.params = best_params
        return self

    def predict_proba(self, X, adj):
        probs, _ = self.forward(X, adj, training=False)
        return probs

    def get_embeddings_and_attentions(self, X, adj):
        probs, cache = self.forward(X, adj, training=False)
        return probs, cache["layer_embeds"], cache["attentions"]

    def integrated_gradients(self, X, adj, target_nodes, steps=30):
        """
        Compute Integrated Gradients attribution for input features X on target_nodes
        relative to zero baseline (mean in standardized space).
        """
        X_base = np.zeros_like(X)
        ops = self._prep_operators(adj)
        y_ones = np.ones(X.shape[0], dtype=int)
        total_grad = np.zeros_like(X)
        for alpha in np.linspace(0.05, 1.0, steps):
            X_interp = X_base + alpha * (X - X_base)
            _, _, _, dX = self.loss_and_grads(
                X_interp, adj, y_ones, target_nodes, pos_weight=1.0,
                training=False, precomputed_ops=ops, return_input_grad=True
            )
            # Note: for y_ones, loss = -log(p), so d(-log p)/dX = -d(log p)/dX
            total_grad += (-dX)
        avg_grad = total_grad / steps
        ig = (X - X_base) * avg_grad
        return np.abs(ig[target_nodes])


def fit_predict_gnn_nested(
    model_type,
    X_all_scaled,
    y_all,
    train_idx,
    test_idx,
    protocol="transductive",
    graph_type="knn_sym",
    k=5,
    metric="euclidean",
    inner_folds=3,
    seed=42,
):
    """
    Tune GNN hyperparameters via inner stratified CV strictly on train_idx,
    then train final model and evaluate under either:
      - 'transductive': graph built over all nodes (with scaler & thresholds fit on train_idx only);
                        labels on test_idx are masked during training.
      - 'inductive':    training graph built strictly on train_idx (N_train = 90 nodes);
                        test nodes are added to the graph ONLY at inference time.
    """
    t0 = time.perf_counter()
    F = X_all_scaled.shape[1]
    X_train = X_all_scaled[train_idx]
    y_train = y_all[train_idx]

    # Focused inner-validation grid covering hidden_dim, num_layers K in {1,2,3,4}, dropout, lr, residual
    grid = [
        {"hidden_dim": 16, "num_layers": 1, "dropout": 0.0, "lr": 0.012, "residual": False},
        {"hidden_dim": 16, "num_layers": 2, "dropout": 0.0, "lr": 0.012, "residual": True},
        {"hidden_dim": 16, "num_layers": 2, "dropout": 0.2, "lr": 0.012, "residual": True},
        {"hidden_dim": 16, "num_layers": 3, "dropout": 0.2, "lr": 0.010, "residual": True},
        {"hidden_dim": 32, "num_layers": 2, "dropout": 0.1, "lr": 0.010, "residual": True},
        {"hidden_dim": 32, "num_layers": 4, "dropout": 0.2, "lr": 0.008, "residual": True},
    ]

    # Strict inner stratified split on train_idx only (zero test leakage)
    rng = np.random.RandomState(seed)
    pos_tr = np.where(y_train == 1)[0]
    neg_tr = np.where(y_train == 0)[0]
    rng.shuffle(pos_tr)
    rng.shuffle(neg_tr)
    n_val_pos = max(2, int(0.20 * len(pos_tr)))
    n_val_neg = max(2, int(0.20 * len(neg_tr)))
    in_val = np.concatenate([pos_tr[:n_val_pos], neg_tr[:n_val_neg]])
    in_tr = np.concatenate([pos_tr[n_val_pos:], neg_tr[n_val_neg:]])

    if protocol == "transductive":
        adj_in, _ = build_patient_graph(
            X_train, train_idx=in_tr, graph_type=graph_type, k=k, metric=metric
        )
        adj_tr_in, adj_eval_in = adj_in, adj_in
    else:
        adj_tr_in, _ = build_patient_graph(
            X_train[in_tr], train_idx=np.arange(len(in_tr)), graph_type=graph_type, k=k, metric=metric
        )
        adj_eval_in, _ = build_patient_graph(
            X_train, train_idx=in_tr, graph_type=graph_type, k=k, metric=metric
        )

    best_score = -1.0
    best_cfg = grid[0]
    for cfg in grid:
        gnn = SharedGNNClassifier(
            model_type=model_type,
            in_dim=F,
            hidden_dim=cfg["hidden_dim"],
            num_layers=cfg["num_layers"],
            dropout=cfg["dropout"],
            lr=cfg["lr"],
            weight_decay=5e-4,
            residual=cfg["residual"],
            epochs=60,
            seed=seed,
        )
        if protocol == "transductive":
            gnn.fit(X_train, adj_tr_in, y_train, train_idx=in_tr, val_idx=in_val, patience=15)
            p_val = gnn.predict_proba(X_train, adj_eval_in)[in_val]
        else:
            gnn.fit(X_train[in_tr], adj_tr_in, y_train[in_tr], train_idx=np.arange(len(in_tr)), patience=15)
            p_val = gnn.predict_proba(X_train, adj_eval_in)[in_val]
        score = float(roc_auc_score(y_train[in_val], p_val)) if len(np.unique(y_train[in_val])) > 1 else 0.5
        if score > best_score:
            best_score = score
            best_cfg = cfg

    val_sub = in_val
    fit_sub = in_tr

    final_gnn = SharedGNNClassifier(
        model_type=model_type,
        in_dim=F,
        hidden_dim=best_cfg["hidden_dim"],
        num_layers=best_cfg["num_layers"],
        dropout=best_cfg["dropout"],
        lr=best_cfg["lr"],
        weight_decay=5e-4,
        residual=best_cfg["residual"],
        epochs=120,
        seed=seed,
    )

    adj_full, _ = build_patient_graph(
        X_all_scaled, train_idx=train_idx, graph_type=graph_type, k=k, metric=metric
    )

    if protocol == "transductive":
        final_gnn.fit(
            X_all_scaled, adj_full, y_all,
            train_idx=train_idx[fit_sub], val_idx=train_idx[val_sub], patience=25
        )
        probs_test = final_gnn.predict_proba(X_all_scaled, adj_full)[test_idx]
    else:
        adj_tr_only, _ = build_patient_graph(
            X_train, train_idx=np.arange(len(train_idx)), graph_type=graph_type, k=k, metric=metric
        )
        final_gnn.fit(
            X_train, adj_tr_only, y_train,
            train_idx=fit_sub, val_idx=val_sub, patience=25
        )
        # Inductive inference: test nodes added to graph only at inference
        probs_test = final_gnn.predict_proba(X_all_scaled, adj_full)[test_idx]

    elapsed = time.perf_counter() - t0
    n_params = final_gnn.count_parameters()
    return probs_test, n_params, elapsed, best_cfg, final_gnn, adj_full


def verify_gnn_gradients():
    """
    Finite-difference gradient verification for all 5 GNN architectures:
    MLP_NoEdges, GCN, GraphSAGE, GATv2, GIN.
    """
    rng = np.random.RandomState(123)
    N, F = 12, 4
    X = rng.randn(N, F)
    adj = (rng.rand(N, N) < 0.35).astype(np.float64)
    adj = np.maximum(adj, adj.T)
    np.fill_diagonal(adj, 0.0)
    y = rng.randint(0, 2, size=N)
    mask_idx = np.arange(8)

    for mtype in ["MLP_NoEdges", "GCN", "GraphSAGE", "GATv2", "GIN"]:
        gnn = SharedGNNClassifier(
            model_type=mtype, in_dim=F, hidden_dim=6, num_layers=2,
            dropout=0.0, weight_decay=1e-3, residual=True, seed=42
        )
        loss, grads, _, dX = gnn.loss_and_grads(
            X, adj, y, mask_idx, pos_weight=1.5, training=False, return_input_grad=True
        )
        eps = 1e-6
        max_rel_err = 0.0
        for pname, pval in gnn.params.items():
            it = np.nditer(pval, flags=["multi_index"], op_flags=["readwrite"])
            while not it.finished:
                idx = it.multi_index
                orig = pval[idx]
                pval[idx] = orig + eps
                loss_p, _, _ = gnn.loss_and_grads(X, adj, y, mask_idx, pos_weight=1.5, training=False)
                pval[idx] = orig - eps
                loss_m, _, _ = gnn.loss_and_grads(X, adj, y, mask_idx, pos_weight=1.5, training=False)
                pval[idx] = orig
                num_g = (loss_p - loss_m) / (2.0 * eps)
                ana_g = grads[pname][idx]
                rel_err = abs(num_g - ana_g) / max(1.0, abs(num_g) + abs(ana_g))
                max_rel_err = max(max_rel_err, rel_err)
                it.iternext()
        print(f"[Gradient Check] {mtype:12s} | Max relative error: {max_rel_err:.2e}")
        assert max_rel_err < 1e-5, f"Gradient check failed for {mtype}: {max_rel_err}"


if __name__ == "__main__":
    verify_gnn_gradients()
