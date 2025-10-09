from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Set, Tuple

from ...exception import NetworkXError
from ...graph import DiGraph, MultiDiGraph

Node = Any
NodeMatchFn = Optional[Callable[[Dict[str, Any], Dict[str, Any]], bool]]
EdgeMatchFn = Optional[Callable[[Dict[str, Any], Dict[str, Any]], bool]]


def _node_attrs(G, n: Node) -> Dict[str, Any]:
    if isinstance(G, DiGraph):
        return dict(G._node_attrs.get(n, {}))
    if isinstance(G, MultiDiGraph):
        return dict(G._node_attrs.get(n, {}))
    if hasattr(G, "nodes"):
        data = dict(G.nodes(data=True))  # type: ignore[attr-defined]
        return dict(data.get(n, {}))
    return {}


def _edge_attrs(G, u: Node, v: Node) -> Dict[str, Any]:
    if isinstance(G, DiGraph):
        return dict(G.get_edge_data(u, v, {}) or {})
    if isinstance(G, MultiDiGraph):
        data = G.get_edge_data(u, v)
        if isinstance(data, dict):
            # pick first entry
            for attrs in data.values():
                return dict(attrs)
        return dict(data or {})
    if hasattr(G, "get_edge_data"):
        return dict(G.get_edge_data(u, v, {}) or {})  # type: ignore[attr-defined]
    return {}


class DiGraphMatcher:
    """
    Simplified DiGraph matcher compatible with the subset used in DaCe.
    """

    def __init__(
        self,
        G1,
        G2,
        node_match: NodeMatchFn = None,
        edge_match: EdgeMatchFn = None,
    ):
        self.G1 = G1
        self.G2 = G2
        self.node_match = node_match or (lambda a, b: a == b)
        self.edge_match = edge_match or (lambda a, b: a == b)
        self.mapping: Dict[Node, Node] = {}

    def is_isomorphic(self) -> bool:
        nodes1 = list(self.G1.nodes())  # type: ignore[attr-defined]
        nodes2 = list(self.G2.nodes())  # type: ignore[attr-defined]
        if len(nodes1) != len(nodes2):
            return False
        if getattr(self.G1, "number_of_edges")() != getattr(self.G2, "number_of_edges")():  # type: ignore[attr-defined]
            return False
        candidates = nodes2
        used: Set[Node] = set()
        mapping: Dict[Node, Node] = {}

        def backtrack(idx: int) -> bool:
            if idx == len(nodes1):
                return True
            u = nodes1[idx]
            attrs_u = _node_attrs(self.G1, u)
            for v in candidates:
                if v in used:
                    continue
                attrs_v = _node_attrs(self.G2, v)
                if not self.node_match(attrs_u, attrs_v):
                    continue
                if not self._consistent(u, v, mapping):
                    continue
                mapping[u] = v
                used.add(v)
                if backtrack(idx + 1):
                    return True
                used.remove(v)
                mapping.pop(u, None)
            return False

        if backtrack(0):
            self.mapping = dict(mapping)
            return True
        return False

    def _consistent(self, u: Node, v: Node, mapping: Dict[Node, Node]) -> bool:
        # Check predecessors
        for pred in self.G1.predecessors(u):  # type: ignore[attr-defined]
            if pred in mapping:
                mapped_pred = mapping[pred]
                if not self.G2.has_edge(mapped_pred, v):  # type: ignore[attr-defined]
                    return False
                attrs1 = _edge_attrs(self.G1, pred, u)
                attrs2 = _edge_attrs(self.G2, mapped_pred, v)
                if not self.edge_match(attrs1, attrs2):
                    return False
        for succ in self.G1.successors(u):  # type: ignore[attr-defined]
            if succ in mapping:
                mapped_succ = mapping[succ]
                if not self.G2.has_edge(v, mapped_succ):  # type: ignore[attr-defined]
                    return False
                attrs1 = _edge_attrs(self.G1, u, succ)
                attrs2 = _edge_attrs(self.G2, v, mapped_succ)
                if not self.edge_match(attrs1, attrs2):
                    return False
        return True


__all__ = ["DiGraphMatcher"]
