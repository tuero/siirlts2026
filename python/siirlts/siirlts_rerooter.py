# Rerooter for SIIRLTS

from enum import Enum, StrEnum

import igraph as ig
import numpy as np
from libpolicyts.algorithm.louvain import apply_leiden, get_cluster_id, num_clusters
from libpolicyts.algorithm.rlts import Node
from libpolicyts.util import logging as logging


# Different rerooting methods
class WeightMode(StrEnum):
    Random = "random"
    AllCount = "all_count"
    AllCountParentIncrement = "all_count_parent_increment"


# Cluster hierarchy level
class ClusterLevel(Enum):
    Max = "max"
    Half = "half"
    Min = "min"


# Robustness on any of the rerooters
class RobustMode(Enum):
    No = "none"
    Cluster = "cluster"
    Heuristic = "heuristic"
    Both = "both"


# Rerooter
class SIIRLTSRerooter:

    _node_ids: set[int]
    _open_node_ids: set[int]
    _closed_node_ids: set[int]
    _node_id_to_cluster: dict[int, int]
    _cluster_id_expansion_count_map: dict[int, int]
    _node_id_to_w: dict[int, float]
    _node_id_to_w_cluster: dict[int, float]
    _node_id_to_w_heuristic: dict[int, float]
    _node_id_to_cw: dict[int, float]
    _node_id_to_cw_cluster: dict[int, float]
    _node_id_to_cw_heuristic: dict[int, float]
    _id_edges: list[tuple[int, int]]
    _base_h: float

    def __init__(
        self,
        robust_mode: RobustMode,
        cluster_level: ClusterLevel,
        weight_mode: WeightMode,
        graph_update_factor: float,
        ua: float,
        ub: float,
        alpha: float,
        seed: int,
    ):
        self._robust_mode = robust_mode
        self._cluster_level = cluster_level
        self._weight_mode = weight_mode
        self._graph_update_factor = graph_update_factor
        self._ua = ua
        self._ub = ub
        self._alpha = alpha
        self._seed = seed

    def reset(self) -> None:
        self._node_ids = set()
        self._open_node_ids = set()
        self._closed_node_ids = set()
        self._node_id_to_cluster = dict()
        self._cluster_id_expansion_count_map = dict()
        self._node_id_to_w = dict()
        self._node_id_to_w_cluster = dict()
        self._node_id_to_w_heuristic = dict()
        self._node_id_to_cw = dict()
        self._node_id_to_cw_cluster = dict()
        self._node_id_to_cw_heuristic = dict()
        self._id_edges = []
        self._base_h = 1.0
        self._cw_cluster = 0.0
        self._cw_heuristic = 0.0
        self._batch_inference_counter = -1
        self._next_graph_update = 1

    def init(self, node: Node) -> None:
        self._node_ids.add(node.id)
        self._open_node_ids.add(node.id)
        self._base_h = max(node.h, 1.0)

    def expanded(self, node: Node) -> None:
        assert node.id in self._open_node_ids
        self._open_node_ids.remove(node.id)
        self._closed_node_ids.add(node.id)

    def generated(self, current_node: Node, child_node: Node) -> None:
        self._node_ids.add(child_node.id)
        self._open_node_ids.add(child_node.id)
        self._id_edges.append((current_node.id, child_node.id))

    def prev_generated(self, current_node: Node, child_node: Node) -> None:
        # If we did previously generate, we have another path through the node,
        # and thus we need to link underlying graph
        self._id_edges.append((current_node.id, child_node.id))

    def _compute_cluster_weight(self, node: Node) -> float:
        assert node.parent is not None
        has_cluster = node.id in self._node_id_to_cluster
        cluster_id = self._node_id_to_cluster[node.id] if has_cluster else -1
        parent_w_cluster = self._node_id_to_w_cluster[node.parent.id]
        if not has_cluster:
            return parent_w_cluster / (parent_w_cluster + 1)
        else:
            self._cluster_id_expansion_count_map[cluster_id] += 1
            return 1.0 / self._cluster_id_expansion_count_map[cluster_id]

    def __call__(self, node: Node) -> float:
        is_root = node.parent == None
        wa = 1.0 if is_root else self._ua * self._compute_cluster_weight(node)
        wb = 1.0 if is_root else self._ub * np.exp(-self._alpha * node.h / self._base_h)
        self._cw_cluster += wa
        self._cw_heuristic += wb

        # Store
        self._node_id_to_w[node.id] = 1.0 if is_root else wa + wb
        self._node_id_to_w_cluster[node.id] = wa
        self._node_id_to_w_heuristic[node.id] = wb
        self._node_id_to_cw[node.id] = (
            1.0 if is_root else self._cw_cluster + self._cw_heuristic
        )
        self._node_id_to_cw_cluster[node.id] = self._cw_cluster
        self._node_id_to_cw_heuristic[node.id] = self._cw_heuristic

        # Robust weighting
        if self._robust_mode == RobustMode.Cluster:
            wa = wa / self._cw_cluster
        elif self._robust_mode == RobustMode.Heuristic:
            wb = wb / self._cw_heuristic
        elif self._robust_mode == RobustMode.Both:
            wa = wa / self._cw_cluster
            wb = wb / self._cw_heuristic

        return 1.0 if is_root else wa + wb

    def batch_inferenced(self) -> None:
        self._batch_inference_counter += 1
        # Check if new graph is to be made
        if self._batch_inference_counter >= self._next_graph_update:
            self._update_cluster_data()
            self._next_graph_update = int(
                np.ceil(self._graph_update_factor * self._next_graph_update)
            )

    def solution_found(self, node: Node) -> None:
        pass

    def _create_graph(self):
        node_ids = [n for n in self._node_ids]
        id_to_idx = {n: i for i, n in enumerate(node_ids)}

        g = ig.Graph()
        g.add_vertices(len(node_ids))
        edges = []
        for id_from, id_to in self._id_edges:
            assert id_from != id_to
            edges.append((id_to_idx[id_from], id_to_idx[id_to]))

        g.add_edges(edges)
        g.simplify(combine_edges="random")
        stg, _ = apply_leiden(g, self._seed, return_aggregate_graphs=True)
        return stg, node_ids

    def _get_cluster_level(self, stg: ig.Graph) -> int:
        max_cluster_level = len(stg.vs.attributes()) - 1
        if self._cluster_level == ClusterLevel.Half:
            return max_cluster_level // 2
        elif self._cluster_level == ClusterLevel.Min:
            return 0
        elif self._cluster_level == ClusterLevel.Max:
            return max_cluster_level
        raise Exception("Unknown cluster level")

    def _update_cluster_data(self):
        # Make Graph
        g, node_ids = self._create_graph()
        cluster_level = self._get_cluster_level(g)

        # Set node cluster color IDs
        self._node_id_to_cluster.clear()
        for i, n in enumerate(node_ids):
            self._node_id_to_cluster[n] = get_cluster_id(g, cluster_level, i)

        # Set color counts
        self._cluster_id_expansion_count_map = {
            c: 0 for c in range(num_clusters(g, cluster_level))
        }
        for n in node_ids:
            self._cluster_id_expansion_count_map[self._node_id_to_cluster[n]] += 1
