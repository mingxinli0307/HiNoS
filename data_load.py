from collections import defaultdict
from typing import Dict, List, Tuple

import numpy as np
from torch.utils.data import Dataset

from utils import DEFAULT_NEG_TABLE_SIZE


TemporalEdge = Tuple[int, int, float]
TIME_INDEXING = "float_ordered_rank_v1"


def read_temporal_edges(txt_path: str) -> List[TemporalEdge]:
    edges_uvt: List[TemporalEdge] = []
    with open(txt_path, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            parts = s.replace(",", " ").split()
            if len(parts) < 3:
                continue
            try:
                u, v, t = int(float(parts[0])), int(float(parts[1])), float(parts[2])
            except Exception:
                continue
            if u == v:
                continue
            edges_uvt.append((u, v, t))
    return edges_uvt


def build_time_index(edges_uvt: List[TemporalEdge], start: int = 1) -> Dict[float, int]:
    """Rank floating-point timestamps by numeric order without truncating them."""
    timestamps = sorted({float(t) for _, _, t in edges_uvt})
    return {t: idx for idx, t in enumerate(timestamps, start=start)}


def compress_time_indices(edges_uvt: List[TemporalEdge]):
    if not edges_uvt:
        return {}, 0
    tmap = build_time_index(edges_uvt)
    tadj_list = defaultdict(lambda: defaultdict(set))
    for u, v, t in edges_uvt:
        ti = tmap[float(t)]
        tadj_list[u][v].add(ti)
        tadj_list[v][u].add(ti)
    return dict(tadj_list), len(tmap)


def read_labels(label_path: str, node_dim: int) -> np.ndarray:
    labels = np.zeros(node_dim, dtype=np.int64)
    with open(label_path, "r", encoding="utf-8") as reader:
        for line in reader:
            line = line.strip()
            if not line:
                continue
            nid_str, lid_str = line.split()
            nid = int(nid_str)
            lid = int(lid_str)
            if 0 <= nid < node_dim:
                labels[nid] = lid
    return labels


def build_static_adj(tadj_list: Dict[int, Dict[int, set]]):
    static_adj = defaultdict(list)
    for u, nbrs in tadj_list.items():
        for v in nbrs.keys():
            static_adj[u].append(v)
    return static_adj


def compute_temporal_total_volume(tadj_list: Dict[int, Dict[int, set]]) -> int:
    total = 0
    for u in tadj_list:
        for _, times in tadj_list[u].items():
            total += len(times)
    return total


class TGCDataSet(Dataset):
    def __init__(
        self,
        file_path: str,
        num_negative_samples: int,
        history_length: int,
        feature_path: str,
        directed: bool,
        transform=None,
        neg_table_size: int = DEFAULT_NEG_TABLE_SIZE,
    ):
        self.num_negative_samples = int(num_negative_samples)
        self.history_length = int(history_length)
        self.directed = bool(directed)
        self.transform = transform
        self.feature_path = feature_path
        self.neg_table_size = int(neg_table_size)

        self.max_d_time = float("-inf")
        self.neg_sampling_power = 0.75

        self.node2hist = {}
        self.node_set = set()
        self.degrees = {}
        self.edge_num = 0

        with open(file_path, "r", encoding="utf-8") as infile:
            for line in infile:
                parts = line.split()
                if len(parts) < 3:
                    continue
                self.edge_num += 1
                s_node = int(float(parts[0]))
                t_node = int(float(parts[1]))
                d_time = float(parts[2])
                self.node_set.update([s_node, t_node])

                if s_node not in self.node2hist:
                    self.node2hist[s_node] = []
                self.node2hist[s_node].append((t_node, d_time))

                if not self.directed:
                    if t_node not in self.node2hist:
                        self.node2hist[t_node] = []
                    self.node2hist[t_node].append((s_node, d_time))

                self.max_d_time = max(self.max_d_time, d_time)

                if s_node not in self.degrees:
                    self.degrees[s_node] = 0
                if t_node not in self.degrees:
                    self.degrees[t_node] = 0
                self.degrees[s_node] += 1
                self.degrees[t_node] += 1

        self.node_dim = len(self.node_set)
        self.data_size = 0
        for s in self.node2hist:
            hist = sorted(self.node2hist[s], key=lambda x: x[1])
            self.node2hist[s] = hist
            self.data_size += len(hist)

        self.idx2source_id = np.zeros((self.data_size,), dtype=np.int32)
        self.idx2target_id = np.zeros((self.data_size,), dtype=np.int32)
        idx = 0
        for s_node in self.node2hist:
            for t_idx in range(len(self.node2hist[s_node])):
                self.idx2source_id[idx] = s_node
                self.idx2target_id[idx] = t_idx
                idx += 1

        self.neg_table = np.zeros((self.neg_table_size,), dtype=np.int32)
        self.init_neg_table()

    def get_node_dim(self) -> int:
        return self.node_dim

    def get_edge_num(self) -> int:
        return self.edge_num

    def get_feature(self) -> np.ndarray:
        node_emb = {}
        with open(self.feature_path, "r", encoding="utf-8") as reader:
            first_line = reader.readline().strip().split()
            has_header = len(first_line) == 2 and all(tok.replace("-", "").isdigit() for tok in first_line)
            if not has_header and first_line:
                embeds = np.fromstring(" ".join(first_line), dtype=float, sep=" ")
                node_id = int(embeds[0])
                node_emb[node_id] = embeds[1:]
            for line in reader:
                line = line.strip()
                if not line:
                    continue
                embeds = np.fromstring(line, dtype=float, sep=" ")
                node_id = int(embeds[0])
                node_emb[node_id] = embeds[1:]

        feature = [node_emb[i] for i in range(len(node_emb))]
        return np.asarray(feature, dtype=np.float32)

    def get_max_d_time(self) -> float:
        return self.max_d_time

    def init_neg_table(self) -> None:
        tot_sum, cur_sum, por = 0.0, 0.0, 0.0
        for k in range(self.node_dim):
            tot_sum += np.power(self.degrees[k], self.neg_sampling_power)

        n_id = 0
        for k in range(self.neg_table_size):
            if (k + 1.0) / self.neg_table_size > por:
                cur_sum += np.power(self.degrees[n_id], self.neg_sampling_power)
                por = cur_sum / tot_sum
                n_id += 1
            self.neg_table[k] = n_id - 1

    def __len__(self) -> int:
        return self.data_size

    def __getitem__(self, idx: int):
        s_node = self.idx2source_id[idx]
        t_idx = self.idx2target_id[idx]
        t_node = self.node2hist[s_node][t_idx][0]
        t_time = self.node2hist[s_node][t_idx][1]

        if t_idx - self.history_length < 0:
            hist = self.node2hist[s_node][0:t_idx]
        else:
            hist = self.node2hist[s_node][t_idx - self.history_length:t_idx]

        hist_nodes = [h[0] for h in hist]
        hist_times = [h[1] for h in hist]

        np_h_nodes = np.zeros((self.history_length,), dtype=np.int64)
        np_h_nodes[:len(hist_nodes)] = hist_nodes
        np_h_times = np.zeros((self.history_length,), dtype=np.float32)
        np_h_times[:len(hist_times)] = hist_times
        np_h_masks = np.zeros((self.history_length,), dtype=np.float32)
        np_h_masks[:len(hist_nodes)] = 1.0

        sample = {
            "source_node": s_node,
            "target_node": t_node,
            "target_time": t_time,
            "history_nodes": np_h_nodes,
            "history_times": np_h_times,
            "history_masks": np_h_masks,
            "neg_nodes": self.negative_sampling(),
        }

        if self.transform:
            sample = self.transform(sample)
        return sample

    def negative_sampling(self) -> np.ndarray:
        rand_idx = np.random.randint(0, self.neg_table_size, (self.num_negative_samples,))
        return self.neg_table[rand_idx]
