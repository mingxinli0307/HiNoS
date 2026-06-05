import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import scipy.sparse as sp
from scipy.sparse import coo_matrix, csr_matrix, diags, load_npz, save_npz

from data_load import TIME_INDEXING, compress_time_indices, read_temporal_edges
from utils import ensure_dir, hash_cfg


EdgePair = Tuple[int, int]


def cache_paths_lapla(base_cache_dir: str, dataset: str, pi_cfg: dict, taps_cfg: dict):
    ensure_dir(base_cache_dir)
    ds_dir = os.path.join(base_cache_dir, dataset)
    ensure_dir(ds_dir)

    taps_hash = hash_cfg(taps_cfg)
    pi_cfg = dict(pi_cfg)
    pi_cfg.update(
        {
            "method": "lapla",
            "laplacian_source": "taps",
            "dinv_source": "original_static_compressed",
            "bxq_source": "original_temporal",
            "taps_hash": taps_hash,
        }
    )
    pi_hash = hash_cfg(pi_cfg)

    return (
        os.path.join(ds_dir, f"taps_lapla_{taps_hash}.npz"),
        os.path.join(ds_dir, f"Pi_lapla_{pi_hash}.npz"),
    )


def count_static_edges(tadj_list: Dict[int, Dict[int, set]]) -> int:
    seen = set()
    for u, nbrs in tadj_list.items():
        for v in nbrs:
            a, b = (u, v) if u < v else (v, u)
            if a != b:
                seen.add((a, b))
    return len(seen)


def build_static_compressed_degree(tadj_list: Dict[int, Dict[int, set]], num_nodes: int) -> np.ndarray:
    degree = np.zeros(int(num_nodes), dtype=np.float64)
    for u, nbrs in tadj_list.items():
        u = int(u)
        if u < 0 or u >= num_nodes:
            continue
        seen = set()
        for v in nbrs:
            v = int(v)
            if v == u or v < 0 or v >= num_nodes:
                continue
            seen.add(v)
        degree[u] = float(len(seen))
    return degree


def effective_taps_budget(_requested_N: int, static_edges: int) -> int:
    if static_edges <= 0:
        return 0
    return max(1, int(static_edges // 2))


def build_B(edges: List[EdgePair], num_nodes: int) -> csr_matrix:
    m = len(edges)
    if m == 0:
        return csr_matrix((0, num_nodes), dtype=np.float32)
    rows = np.arange(m, dtype=np.int32)
    cols = np.fromiter((int(v) for _, v in edges), count=m, dtype=np.int32)
    data = np.ones(m, dtype=np.float32)
    return coo_matrix((data, (rows, cols)), shape=(m, num_nodes), dtype=np.float32).tocsr()


def build_XQ_tilde(edges: List[EdgePair], num_nodes: int) -> csr_matrix:
    m = len(edges)
    if m == 0:
        return csr_matrix((num_nodes, 0), dtype=np.float32)
    src = np.fromiter((int(u) for u, _ in edges), count=m, dtype=np.int32)
    outdeg = np.bincount(src, minlength=num_nodes).astype(np.int64)
    rows = src
    cols = np.arange(m, dtype=np.int32)
    data = np.zeros(m, dtype=np.float32)
    nz = outdeg[rows] > 0
    data[nz] = 1.0 / outdeg[rows[nz]]
    return coo_matrix((data, (rows, cols)), shape=(num_nodes, m), dtype=np.float32).tocsr()


def build_temporal_edge_stream(tadj_list: Dict[int, Dict[int, set]], num_nodes: int) -> List[EdgePair]:
    edges: List[EdgePair] = []
    for u in sorted(tadj_list):
        u = int(u)
        if u < 0 or u >= num_nodes:
            continue
        for v, times in sorted(tadj_list[u].items()):
            v = int(v)
            if u == v or v < 0 or v >= num_nodes:
                continue
            for _ in sorted(times):
                edges.append((u, v))
    return edges


def build_weighted_adjacency(edges: List[EdgePair], num_nodes: int, weights=None) -> csr_matrix:
    m = len(edges)
    if m == 0 or num_nodes <= 0:
        return csr_matrix((num_nodes, num_nodes), dtype=np.float64)
    data = np.ones(m, dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)
    rows = np.fromiter((int(u) for u, _ in edges), count=m, dtype=np.int32)
    cols = np.fromiter((int(v) for _, v in edges), count=m, dtype=np.int32)
    mat = csr_matrix((data, (rows, cols)), shape=(num_nodes, num_nodes), dtype=np.float64)
    mat.sum_duplicates()
    mat.eliminate_zeros()
    return mat


def Pi_laplacian_with_B_XQ(
    A_tilde: csr_matrix,
    B: csr_matrix,
    XQ: csr_matrix,
    alpha: float,
    T: int,
    d_inv_degree: np.ndarray,
) -> csr_matrix:
    A_tilde = A_tilde.tocsr().astype(np.float64)
    A_tilde.sum_duplicates()
    A_tilde.eliminate_zeros()

    laplacian_degree = np.asarray(A_tilde.sum(axis=1)).ravel()
    d_inv_degree = np.asarray(d_inv_degree, dtype=np.float64).ravel()
    inv_degree = np.zeros_like(d_inv_degree, dtype=np.float64)
    mask = d_inv_degree > 0
    inv_degree[mask] = 1.0 / d_inv_degree[mask]

    D_inv = diags(inv_degree, format="csr")
    L_tilde = (diags(laplacian_degree, format="csr") - A_tilde).tocsr()
    S = (XQ @ B).tocsr().astype(np.float64)

    alpha = float(alpha)
    alpha_sum = sum(alpha * ((1.0 - alpha) ** r) for r in range(1, int(T) + 1))
    Pi = (alpha * S + alpha_sum * (S - (S @ D_inv @ L_tilde))).tocsr()
    Pi.sum_duplicates()
    Pi.eliminate_zeros()
    return Pi


class TimeAwarePathSparsifier:
    def __init__(
        self,
        tadj_list: Dict[int, Dict[int, set]],
        num_timestamps: int,
        alpha: float,
        N: int,
        tau_eps: float,
        rng_seed: int,
        T_cap: Optional[int] = None,
    ):
        self.tadj = tadj_list
        self.T = int(num_timestamps)
        if T_cap is not None and int(T_cap) >= 0:
            self.T = min(self.T, int(T_cap))
        self.alpha = float(alpha)
        self.tau_eps = float(tau_eps)
        self.rng = np.random.RandomState(int(rng_seed))

        self.edges_static = []
        seen = set()
        for u, nbrs in self.tadj.items():
            for v in nbrs:
                a, b = (u, v) if u < v else (v, u)
                if a == b or (a, b) in seen:
                    continue
                seen.add((a, b))
                self.edges_static.append((a, b))
        self.m = len(self.edges_static)
        self.N = effective_taps_budget(N, self.m)

        nodes = set(self.tadj.keys())
        for u in self.tadj:
            nodes.update(self.tadj[u].keys())
        self.num_nodes = max(nodes) + 1 if nodes else 0

        if self.T > 0:
            rs = np.arange(1, self.T + 1, dtype=float)
            probs = self.alpha * np.power(1.0 - self.alpha, rs)
            self.r_values = rs.astype(int).tolist()
            self.r_cum = np.cumsum(probs / probs.sum()).tolist()
        else:
            self.r_values, self.r_cum = [1], [1.0]

    def _time_aware_next(self, x: int, t_ref: int):
        nbrs = self.tadj.get(x, {})
        if not nbrs:
            return x, t_ref

        weights, candidates, chosen_tau = [], [], []
        for y, times in nbrs.items():
            tau_star = min(times, key=lambda tau: abs(tau - t_ref))
            weights.append(1.0 / (abs(tau_star - t_ref) + self.tau_eps))
            candidates.append(y)
            chosen_tau.append(tau_star)

        total = sum(weights)
        if total <= 0:
            idx = self.rng.randint(len(candidates))
            return candidates[idx], chosen_tau[idx]

        draw = self.rng.random_sample() * total
        acc = 0.0
        for y, weight, tau_star in zip(candidates, weights, chosen_tau):
            acc += weight
            if draw <= acc:
                return y, tau_star
        return candidates[-1], chosen_tau[-1]

    def _sample_r(self) -> int:
        if self.T <= 1:
            return 1
        draw = self.rng.random_sample()
        lo, hi = 0, len(self.r_cum) - 1
        while lo < hi:
            mid = (lo + hi) // 2
            if draw <= self.r_cum[mid]:
                hi = mid
            else:
                lo = mid + 1
        return int(self.r_values[lo])

    def _path_sampling(self, edge: EdgePair, r: int):
        u, v = edge
        t0 = list(self.tadj[u][v])[self.rng.randint(len(self.tadj[u][v]))]
        j = self.rng.randint(1, r + 1)

        cur_u, t_u = u, t0
        Zp = 0.0
        for _ in range(max(0, j - 1)):
            nxt, t_u = self._time_aware_next(cur_u, t_u)
            temporal_count = len(self.tadj.get(cur_u, {}).get(nxt, []))
            if temporal_count > 0:
                Zp += 2.0 / float(temporal_count)
            cur_u = nxt
        n0 = cur_u

        Zp += 2.0 / float(len(self.tadj[u][v]))

        cur_v, t_v = v, t0
        for _ in range(max(0, r - j)):
            nxt, t_v = self._time_aware_next(cur_v, t_v)
            temporal_count = len(self.tadj.get(cur_v, {}).get(nxt, []))
            if temporal_count > 0:
                Zp += 2.0 / float(temporal_count)
            cur_v = nxt
        return n0, cur_v, max(Zp, 1.0)

    def construct_sparsifier(self) -> csr_matrix:
        if self.m == 0 or self.num_nodes == 0:
            return sp.identity(self.num_nodes, format="csr", dtype=np.float64)

        accum = {}
        for _ in range(self.N):
            edge = self.edges_static[self.rng.randint(self.m)]
            r = self._sample_r()
            n0, nr, Zp = self._path_sampling(edge, r)
            a, b = (n0, nr) if n0 <= nr else (nr, n0)
            accum[(a, b)] = accum.get((a, b), 0.0) + (2.0 * r * self.m) / (self.N * Zp)

        rows, cols, data = [], [], []
        for (a, b), weight in accum.items():
            rows.append(a)
            cols.append(b)
            data.append(weight)
            if a != b:
                rows.append(b)
                cols.append(a)
                data.append(weight)

        mat = coo_matrix((data, (rows, cols)), shape=(self.num_nodes, self.num_nodes), dtype=np.float64).tocsr()
        mat.sum_duplicates()
        mat.eliminate_zeros()
        return mat


def _cache_cfg(args, tadj_list, T_total=None):
    static_edges = count_static_edges(tadj_list)
    taps_budget = effective_taps_budget(5000, static_edges)
    pi_cfg = {"alpha": float(args.alpha), "T": int(args.T)}
    taps_cfg = {
        "alpha": float(args.alpha),
        "N_mode": "half_static_edges",
        "N": int(taps_budget),
        "static_edges": int(static_edges),
        "tau_eps": 1.0,
        "rng": 42,
        "T": int(args.T),
        "T_total": -1 if T_total is None else int(T_total),
        "time_indexing": TIME_INDEXING,
    }
    return pi_cfg, taps_cfg


def compute_taps_cached(file_path: str, args, dataset: str, tadj_list=None, T_total=None) -> csr_matrix:
    if tadj_list is None or T_total is None:
        edges_uvt = read_temporal_edges(file_path)
        tadj_list, T_total = compress_time_indices(edges_uvt)

    pi_cfg, taps_cfg = _cache_cfg(args, tadj_list, T_total)
    taps_path, _ = cache_paths_lapla(args.cache_dir, dataset, pi_cfg, taps_cfg)
    if os.path.exists(taps_path):
        return load_npz(taps_path).tocsr()

    taps = TimeAwarePathSparsifier(
        tadj_list=tadj_list,
        num_timestamps=T_total,
        alpha=args.alpha,
        N=5000,
        tau_eps=1.0,
        rng_seed=42,
        T_cap=args.T,
    ).construct_sparsifier()
    save_npz(taps_path, taps)
    return taps.tocsr()


def compute_Pi_cached(file_path: str, num_nodes: int, args, dataset: str, tadj_list=None, T_total=None) -> csr_matrix:
    if tadj_list is None or T_total is None:
        edges_uvt = read_temporal_edges(file_path)
        tadj_list, T_total = compress_time_indices(edges_uvt)

    pi_cfg, taps_cfg = _cache_cfg(args, tadj_list, T_total)
    taps_path, pi_path = cache_paths_lapla(args.cache_dir, dataset, pi_cfg, taps_cfg)
    if os.path.exists(pi_path):
        return load_npz(pi_path).tocsr()

    A_tilde = load_npz(taps_path).tocsr() if os.path.exists(taps_path) else compute_taps_cached(
        file_path, args, dataset, tadj_list=tadj_list, T_total=T_total
    )
    A_tilde = A_tilde.tocsr()
    A_tilde.eliminate_zeros()

    original_edges = build_temporal_edge_stream(tadj_list, num_nodes)
    B = build_B(original_edges, num_nodes)
    XQ = build_XQ_tilde(original_edges, num_nodes)
    d_inv_degree = build_static_compressed_degree(tadj_list, num_nodes)
    Pi = Pi_laplacian_with_B_XQ(A_tilde, B, XQ, args.alpha, args.T, d_inv_degree)
    save_npz(pi_path, Pi)
    return Pi.tocsr()


def build_symmetric_graph(mat: csr_matrix, remove_diag: bool = True) -> csr_matrix:
    graph = 0.5 * (mat.tocsr().astype(np.float64) + mat.T.tocsr().astype(np.float64))
    graph = graph.tocsr()
    graph.sum_duplicates()
    if remove_diag:
        graph.setdiag(0.0)
    graph.eliminate_zeros()
    return graph


def build_masked_wncut(Pi_mat: csr_matrix, taps_mat: csr_matrix) -> csr_matrix:
    _ = taps_mat
    return build_symmetric_graph(Pi_mat, remove_diag=True)
