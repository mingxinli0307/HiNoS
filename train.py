import math
import os
from collections import deque
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam
from torch.utils.data import DataLoader
from tqdm import tqdm

from sparsification import (
    build_masked_wncut,
    compute_Pi_cached,
    compute_taps_cached,
    count_static_edges,
    effective_taps_budget,
)
from data_load import (
    TGCDataSet,
    build_static_adj,
    compress_time_indices,
    compute_temporal_total_volume,
    read_labels,
    read_temporal_edges,
)
from metric import binary_clustering_metrics, metric_td_tc
from utils import choose_device, ensure_dir


class LaplaTrainer:
    def __init__(self, args):
        self.args = args
        self.dataset_name = args.dataset
        self.device = choose_device(args.device)

        self.file_path = os.path.join(args.data_root, self.dataset_name, f"{self.dataset_name}.txt")
        self.label_path = os.path.join(args.data_root, self.dataset_name, "node2label.txt")
        self.feature_path = self._resolve_feature_path()
        self.emb_out_dir = os.path.join(args.emb_root, self.dataset_name)
        self.emb_path = os.path.join(self.emb_out_dir, f"{self.dataset_name}_TGC_lapla_{args.epoch}.emb")

        self.data = TGCDataSet(
            self.file_path,
            args.num_negative_samples,
            args.history_length,
            self.feature_path,
            args.directed,
            neg_table_size=args.neg_table_size,
        )
        self.node_dim = self.data.get_node_dim()
        self.edge_num = self.data.get_edge_num()
        self.feature = self.data.get_feature().astype(np.float32)

        self.labels_np = read_labels(self.label_path, self.node_dim)
        self.num_clusters = int(len(np.unique(self.labels_np)))

        edges_uvt = read_temporal_edges(self.file_path)
        self.tadj_list, self.T_total = compress_time_indices(edges_uvt)
        self.static_adj = build_static_adj(self.tadj_list)
        self.static_edge_count = count_static_edges(self.tadj_list)
        self.temporal_total_edges_for_tc = compute_temporal_total_volume(self.tadj_list)
        self.taps_budget = int(effective_taps_budget(5000, self.static_edge_count))

        self.node_emb = torch.nn.Parameter(torch.from_numpy(self.feature).float().to(self.device))
        self.delta = torch.nn.Parameter(torch.ones(self.node_dim, dtype=torch.float32, device=self.device))

        self.cluster_mlp = nn.Sequential(
            nn.Linear(self.feature.shape[1], args.cluster_hidden_dim),
            nn.ReLU(),
            nn.Linear(args.cluster_hidden_dim, self.num_clusters),
        ).to(self.device)

        self.lambda_ncut = float(args.lambda_ncut)
        self.lambda_orth = float(args.lambda_orth)
        self.lambda_rec = float(args.lambda_rec)
        self.eta = float(args.eta)
        self.query_count_limit = 100
        self.topk_factors = [1.0]
        self.query_rng = np.random.RandomState(42)
        self.fixed_eval_q_ids = self._make_fixed_queries()
        self.early_stop_patience = max(0, int(args.early_stop_patience))

        self._build_lapla_graphs(args)

        self.history_length = int(args.history_length)
        self.num_negative_samples = int(args.num_negative_samples)
        self.batch = int(args.batch_size)
        self.epochs = int(args.epoch)
        self.num_workers = int(args.num_workers)
        self.bfs_hops = 6

        self.opt = Adam(list(self.cluster_mlp.parameters()) + [self.node_emb, self.delta], lr=args.learning_rate)
        self.loss = 0.0

    def _resolve_feature_path(self) -> str:
        candidates = [
            os.path.join(self.args.pretrain_emb_dir, f"{self.dataset_name}_feature.emb"),
            os.path.join(self.args.emb_root, f"{self.dataset_name}_feature.emb"),
            os.path.join(self.args.emb_root, self.dataset_name, f"{self.dataset_name}_feature.emb"),
        ]
        return next((path for path in candidates if os.path.exists(path)), candidates[0])

    def _make_fixed_queries(self):
        query_count = min(int(self.query_count_limit), self.node_dim)
        if query_count <= 0:
            return None
        return self.query_rng.choice(np.arange(self.node_dim), size=query_count, replace=False)

    def _build_lapla_graphs(self, args) -> None:
        self.taps_mat = compute_taps_cached(
            self.file_path,
            args,
            self.dataset_name,
            tadj_list=self.tadj_list,
            T_total=self.T_total,
        ).tocsr()
        self.taps_mat.sort_indices()

        self.Pi_mat = compute_Pi_cached(
            self.file_path,
            self.node_dim,
            args,
            self.dataset_name,
            tadj_list=self.tadj_list,
            T_total=self.T_total,
        ).tocsr()
        self.Pi_mat.sort_indices()

        self.W_ncut_csr = build_masked_wncut(self.Pi_mat, self.taps_mat).tocsr()
        self.community_graph_csr = self.W_ncut_csr.tocsr()
        self.community_graph_csr.sort_indices()

        self.K = int(self.num_clusters)
        self.eyeK = torch.eye(self.K, device=self.device)
        self.orth_target = self.eyeK / math.sqrt(float(self.K))
        self.full_ncut_w_sparse = None
        self.full_ncut_nnz = 0
        self.full_ncut_degree = None
        if self.lambda_ncut != 0.0:
            self._prepare_full_ncut_tensors()

    def _prepare_full_ncut_tensors(self) -> None:
        W = 0.5 * (
            self.community_graph_csr.tocsr().astype(np.float64)
            + self.community_graph_csr.T.tocsr().astype(np.float64)
        )
        W = W.tocsr()
        W.sum_duplicates()
        W.setdiag(0.0)
        W.eliminate_zeros()
        self.community_graph_csr = W
        crow = torch.from_numpy(W.indptr.astype(np.int64, copy=False)).to(self.device)
        col = torch.from_numpy(W.indices.astype(np.int64, copy=False)).to(self.device)
        val = torch.from_numpy(W.data.astype(np.float32, copy=False)).to(self.device)
        self.full_ncut_w_sparse = torch.sparse_csr_tensor(crow, col, val, size=W.shape, device=self.device)
        self.full_ncut_nnz = int(W.nnz)
        degree = np.asarray(W.sum(axis=1)).ravel().astype(np.float32)
        self.full_ncut_degree = torch.from_numpy(degree).to(self.device)

    def ncut_loss(self, batch_nodes: torch.Tensor) -> torch.Tensor:
        _ = batch_nodes
        return self.full_ncut_loss()

    def full_ncut_loss(self) -> torch.Tensor:
        if self.full_ncut_w_sparse is None:
            self._prepare_full_ncut_tensors()
        if self.full_ncut_nnz == 0:
            return torch.tensor(0.0, device=self.device)

        H = F.softmax(self.cluster_mlp(self.node_emb), dim=1)
        DH = self.full_ncut_degree.unsqueeze(1) * H
        WH = torch.sparse.mm(self.full_ncut_w_sparse, H)
        L_mat = H.t().mm(DH - WH)
        G = H.t().mm(DH)
        X = torch.linalg.solve(G + 1e-6 * self.eyeK, L_mat)
        cut = torch.trace(X) / (float(self.K) + 1e-12)
        orth = torch.linalg.norm(G / (torch.linalg.norm(G, ord="fro") + 1e-6) - self.orth_target, ord="fro")
        return (cut + self.lambda_orth * orth).squeeze()

    def compute_loss_terms(self, s_nodes, t_nodes, t_times, n_nodes, h_nodes, h_times, h_time_mask):
        batch = s_nodes.size(0)

        s_emb = self.node_emb.index_select(0, s_nodes.view(-1)).view(batch, -1)
        t_emb = self.node_emb.index_select(0, t_nodes.view(-1)).view(batch, -1)
        h_emb = self.node_emb.index_select(0, h_nodes.view(-1)).view(batch, self.history_length, -1)
        n_emb = self.node_emb.index_select(0, n_nodes.view(-1)).view(batch, self.num_negative_samples, -1)

        st = torch.cosine_similarity(s_emb, t_emb)
        sh = torch.cosine_similarity(s_emb.unsqueeze(1), h_emb, dim=2) * h_time_mask
        sn = torch.cosine_similarity(s_emb.unsqueeze(1), n_emb, dim=2)
        rec = (
            torch.norm(1 - st, p=2, dim=0)
            + torch.norm(1 - sh, p=2, dim=0).sum(dim=0)
            + torch.norm(sn, p=2, dim=0).sum(dim=0)
        ) / max(1, batch)

        att = F.softmax(((s_emb.unsqueeze(1) - h_emb) ** 2).sum(dim=2).neg(), dim=1)
        delta = self.delta.index_select(0, s_nodes.view(-1)).unsqueeze(1)
        d_time = torch.abs(t_times.unsqueeze(1) - h_times)

        p_mu = ((s_emb - t_emb) ** 2).sum(dim=1).neg()
        p_alpha = ((h_emb - t_emb.unsqueeze(1)) ** 2).sum(dim=2).neg()
        p_lambda = p_mu + (att * p_alpha * torch.exp(delta * d_time) * h_time_mask).sum(dim=1)

        n_mu = ((s_emb.unsqueeze(1) - n_emb) ** 2).sum(dim=2).neg()
        n_alpha = ((h_emb.unsqueeze(2) - n_emb.unsqueeze(1)) ** 2).sum(dim=3).neg()
        n_lambda = n_mu + (
            att.unsqueeze(2) * n_alpha * torch.exp(delta * d_time).unsqueeze(2) * h_time_mask.unsqueeze(2)
        ).sum(dim=1)

        temporal = -torch.log(p_lambda.sigmoid() + 1e-6) - torch.log(n_lambda.neg().sigmoid() + 1e-6).sum(dim=1)
        temporal = temporal.mean()

        batch_nodes = torch.unique(torch.cat([s_nodes.view(-1), t_nodes.view(-1)], dim=0))
        if self.lambda_ncut == 0.0:
            comm = torch.tensor(0.0, device=self.device)
        else:
            comm = self.ncut_loss(batch_nodes)
        loss = self.lambda_rec * rec + temporal + self.lambda_ncut * comm
        return loss, rec, temporal, comm

    def update(self, *batch_tensors) -> None:
        self.opt.zero_grad()
        loss, _, _, _ = self.compute_loss_terms(*batch_tensors)
        self.loss += float(loss.item())
        loss.backward()
        self.opt.step()

    def bfs_candidates(self, q: int):
        dataset_base_name = self.dataset_name.lower().split("_", 1)[0]
        bfs_max_nodes = 50000 if dataset_base_name in {"arxivai", "arxivcs"} else 10000
        visited = {int(q)}
        dq = deque([(int(q), 0)])
        while dq:
            u, depth = dq.popleft()
            if depth >= self.bfs_hops:
                continue
            for v in self.static_adj.get(u, []):
                v = int(v)
                if v in visited:
                    continue
                visited.add(v)
                if len(visited) >= bfs_max_nodes:
                    return list(visited)
                dq.append((v, depth + 1))
        return list(visited)

    def community_score_candidates(self, q: int, cand: np.ndarray, emb_cpu: np.ndarray, norms: np.ndarray) -> np.ndarray:
        q = int(q)
        cand = np.asarray(cand, dtype=np.int64)
        if cand.size == 0:
            return np.zeros((0,), dtype=np.float32)

        zq = emb_cpu[q]
        cos = (emb_cpu[cand] @ zq) / (norms[cand] * (np.linalg.norm(zq) + 1e-12))
        cmin, cmax = float(cos.min()), float(cos.max())
        cos_norm = (cos - cmin) / (cmax - cmin + 1e-12) if cmax > cmin else cos

        row = self.Pi_mat.getrow(q)
        pos = np.searchsorted(row.indices, cand)
        in_bounds = pos < row.indices.size
        matched = np.zeros_like(in_bounds, dtype=bool)
        if in_bounds.any():
            matched[in_bounds] = row.indices[pos[in_bounds]] == cand[in_bounds]

        pi = np.zeros(cand.shape[0], dtype=np.float32)
        if matched.any():
            pi[matched] = row.data[pos[matched]].astype(np.float32)
        pi_norm = pi / (float(pi.max()) + 1e-12) if pi.size and pi.max() > 0 else pi
        return ((1.0 - self.eta) * cos_norm + self.eta * pi_norm).astype(np.float32)

    def evaluate_community_topk_multi(self):
        query_count = min(self.query_count_limit, self.node_dim)
        if query_count <= 0:
            return {}, 0

        q_ids = self.fixed_eval_q_ids
        if q_ids is None:
            q_ids = self.query_rng.choice(np.arange(self.node_dim), size=query_count, replace=False)

        emb_cpu = self.node_emb.detach().cpu().numpy()
        norms = np.linalg.norm(emb_cpu, axis=1) + 1e-12
        stats = {fac: {"F1": [], "JAC": [], "NMI": [], "TD": [], "TC": []} for fac in self.topk_factors}

        used_q = 0
        for q in q_ids:
            q = int(q)
            label_q = self.labels_np[q]
            gt_nodes = np.where(self.labels_np == label_q)[0]
            if gt_nodes.size == 0:
                continue

            cand = np.asarray(self.bfs_candidates(q), dtype=np.int64)
            if cand.size == 0:
                continue

            score = self.community_score_candidates(q, cand, emb_cpu, norms)
            cand_sorted = cand[np.argsort(-score)]
            gt_set = set(gt_nodes.tolist())

            for fac in self.topk_factors:
                k = max(1, min(int(round(gt_nodes.size * float(fac))), cand_sorted.size))
                pred_set = set(cand_sorted[:k].tolist())
                basic = binary_clustering_metrics(pred_set, gt_set, self.node_dim)
                TD, TC = metric_td_tc(pred_set, self.tadj_list, self.temporal_total_edges_for_tc)
                for key in ["F1", "JAC", "NMI"]:
                    stats[fac][key].append(basic[key])
                stats[fac]["TD"].append(TD)
                stats[fac]["TC"].append(TC)
            used_q += 1

        if used_q == 0:
            return {}, 0
        return {
            fac: {key: float(np.mean(values)) if values else 0.0 for key, values in fac_stats.items()}
            for fac, fac_stats in stats.items()
        }, used_q

    def save_node_embeddings(self, path: str) -> None:
        ensure_dir(os.path.dirname(path))
        emb = self.node_emb.detach().cpu().numpy()
        with open(path, "w", encoding="utf-8") as f:
            f.write(f"{self.node_dim} {emb.shape[1]}\n")
            for i in range(self.node_dim):
                f.write(str(i) + " " + " ".join(map(str, emb[i])) + "\n")

    def train(self) -> Tuple[int, Optional[float], Optional[dict]]:
        best_epoch, best_fac, best_metrics = -1, None, None
        best_f1 = -1.0
        stale_epochs = 0

        with tqdm(range(self.epochs), desc="Training", unit="epoch", dynamic_ncols=True) as pbar:
            for epoch in pbar:
                self.loss = 0.0
                loader = DataLoader(
                    self.data,
                    batch_size=self.batch,
                    shuffle=True,
                    num_workers=self.num_workers,
                )

                num_steps = 0
                for num_steps, sample in enumerate(loader, 1):
                    self.update(
                        sample["source_node"].long().to(self.device),
                        sample["target_node"].long().to(self.device),
                        sample["target_time"].float().to(self.device),
                        sample["neg_nodes"].long().to(self.device),
                        sample["history_nodes"].long().to(self.device),
                        sample["history_times"].float().to(self.device),
                        sample["history_masks"].float().to(self.device),
                    )

                epoch_loss = float(self.loss / max(1, num_steps))
                eval_res, used_q = {}, 0
                if self.query_count_limit > 0:
                    eval_res, used_q = self.evaluate_community_topk_multi()

                improved = False
                for fac, metrics in eval_res.items():
                    if metrics.get("F1", -1.0) > best_f1:
                        best_f1 = float(metrics["F1"])
                        best_epoch = epoch + 1
                        best_fac = fac
                        best_metrics = metrics
                        improved = True

                pbar.set_postfix({"Loss": f"{epoch_loss:.4f}"})
                tqdm.write(f"Epoch: {epoch + 1:03d} | Loss: {epoch_loss:.4f}")

                stale_epochs = 0 if improved else stale_epochs + 1
                if self.early_stop_patience and best_epoch > 0 and stale_epochs >= self.early_stop_patience and epoch > 40:
                    break

        if bool(self.args.save_embeddings):
            self.save_node_embeddings(self.emb_path)

        return best_epoch, best_fac, best_metrics
