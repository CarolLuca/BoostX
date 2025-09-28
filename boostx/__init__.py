from __future__ import annotations
from typing import Any, Dict, Iterable, Iterator, List, Tuple, Optional, Union
from ._core import FastDiGraph as _CDiGraph
from ._core import (
    topological_sort as _c_toposort,
    strongly_connected_components as _c_scc,
    is_directed_acyclic_graph as _c_is_dag,
    immediate_dominators as _c_idoms,
    dominance_frontiers as _c_df,
)

Node = Any
Edge = Tuple[Node, Node]
AttrDict = Dict[str, Any]

class DiGraph:
    """
    Python-facing wrapper that mimics a subset of networkx.DiGraph,
    while delegating the heavy lifting to the C++ FastDiGraph that operates on integer node ids.
    """

    def __init__(self):
        self._g = _CDiGraph()
        self._id_of: Dict[Node, int] = {}
        self._key_of: Dict[int, Node] = {}
        self._node_attrs: Dict[Node, AttrDict] = {}
        self._edge_attrs: Dict[Tuple[Node, Node], AttrDict] = {}

    # -- helpers --
    def _ensure_node(self, n: Node, attrs: Optional[AttrDict] = None) -> int:
        if n in self._id_of:
            if attrs:
                self._node_attrs[n].update(attrs)
                self._g.set_node_attrs(self._id_of[n], self._node_attrs[n])
            return self._id_of[n]
        nid = self._g.add_node({})
        self._id_of[n] = nid
        self._key_of[nid] = n
        self._node_attrs[n] = dict(attrs or {})
        if self._node_attrs[n]:
            self._g.set_node_attrs(nid, self._node_attrs[n])
        return nid

    def _id(self, n: Node) -> int:
        if n not in self._id_of:
            raise KeyError(f"Node {n!r} not in graph")
        return self._id_of[n]

    # -- mutation --
    def add_node(self, n: Node, **attrs: Any) -> None:
        self._ensure_node(n, attrs)

    def add_nodes_from(self, nodes: Iterable[Union[Node, Tuple[Node, AttrDict]]]) -> None:
        for it in nodes:
            if isinstance(it, tuple) and len(it) == 2 and isinstance(it[1], dict):
                self.add_node(it[0], **it[1])
            else:
                self.add_node(it)

    def add_edge(self, u: Node, v: Node, **attrs: Any) -> None:
        uid = self._ensure_node(u)
        vid = self._ensure_node(v)
        self._edge_attrs.setdefault((u, v), {}).update(attrs)
        self._g.add_edge(uid, vid, self._edge_attrs[(u, v)])

    def add_edges_from(self, ebunch: Iterable[Union[Tuple[Node, Node], Tuple[Node, Node, AttrDict]]]) -> None:
        batch_u, batch_v, batch_attrs = [], [], []
        for e in ebunch:
            if len(e) == 2:
                u, v = e
                data = {}
            elif len(e) == 3:
                u, v, data = e
                if not isinstance(data, dict):
                    data = dict(data)
            else:
                raise ValueError("Edge tuple must be (u,v) or (u,v,attrs)")
            uid = self._ensure_node(u)
            vid = self._ensure_node(v)
            self._edge_attrs.setdefault((u, v), {}).update(data)
            batch_u.append(uid); batch_v.append(vid); batch_attrs.append(self._edge_attrs[(u, v)])
        if batch_u:
            self._g.add_edges_from(batch_u, batch_v, batch_attrs)

    def remove_node(self, n: Node) -> None:
        nid = self._id(n)
        self._g.remove_node(nid)
        for (u, v) in list(self._edge_attrs.keys()):
            if u == n or v == n:
                self._edge_attrs.pop((u, v), None)
        self._node_attrs.pop(n, None)
        self._key_of.pop(nid, None)
        self._id_of.pop(n, None)

    def remove_nodes_from(self, nodes: Iterable[Node]) -> None:
        for n in list(nodes):
            if n in self._id_of:
                self.remove_node(n)

    def remove_edge(self, u: Node, v: Node) -> None:
        uid, vid = self._id(u), self._id(v)
        self._g.remove_edge(uid, vid)
        self._edge_attrs.pop((u, v), None)

    def remove_edges_from(self, ebunch: Iterable[Tuple[Node, Node]]) -> None:
        for u, v in ebunch:
            if (u, v) in self._edge_attrs:
                self.remove_edge(u, v)

    def clear(self) -> None:
        self._g.clear()
        self._id_of.clear(); self._key_of.clear()
        self._node_attrs.clear(); self._edge_attrs.clear()

    # -- queries --
    def has_node(self, n: Node) -> bool:
        return n in self._id_of and self._g.has_node(self._id_of[n])

    def has_edge(self, u: Node, v: Node) -> bool:
        return (u in self._id_of and v in self._id_of and
                self._g.has_edge(self._id_of[u], self._id_of[v]))

    def number_of_nodes(self) -> int:
        return self._g.number_of_nodes()

    def number_of_edges(self) -> int:
        return self._g.number_of_edges()

    def nodes(self, data: bool=False) -> List[Union[Node, Tuple[Node, AttrDict]]]:
        ids = self._g.nodes()
        result = []
        for nid in ids:
            key = self._key_of[nid]
            if data:
                result.append((key, self._node_attrs.get(key, {})))
            else:
                result.append(key)
        return result

    def edges(self, nbunch: Optional[Iterable[Node]] = None, data: bool=False) -> List:
        if nbunch is None:
            pairs = self._g.edges()
            result = []
            for u_id, v_id in pairs:
                u, v = self._key_of[u_id], self._key_of[v_id]
                if data:
                    result.append((u, v, self._edge_attrs.get((u, v), {})))
                else:
                    result.append((u, v))
            return result
        else:
            ids = [self._id(n) for n in nbunch]
            pairs = self._g.out_edges_from(ids)
            result = []
            for u_id, v_id in pairs:
                u, v = self._key_of[u_id], self._key_of[v_id]
                if data:
                    result.append((u, v, self._edge_attrs.get((u, v), {})))
                else:
                    result.append((u, v))
            return result

    def predecessors(self, n: Node) -> List[Node]:
        nid = self._id(n)
        return [self._key_of[x] for x in self._g.predecessors(nid)]

    def successors(self, n: Node) -> List[Node]:
        nid = self._id(n)
        return [self._key_of[x] for x in self._g.successors(nid)]

    def in_edges(self, n: Optional[Node]=None, data: bool=False):
        if n is None:
            pairs = self._g.all_in_edges()
        else:
            pairs = self._g.in_edges(self._id(n))
        res = []
        for u_id, v_id in pairs:
            u, v = self._key_of[u_id], self._key_of[v_id]
            res.append((u, v, self._edge_attrs.get((u, v), {})) if data else (u, v))
        return res

    def out_edges(self, n: Optional[Node]=None, data: bool=False):
        if n is None:
            pairs = self._g.all_out_edges()
        else:
            pairs = self._g.out_edges(self._id(n))
        res = []
        for u_id, v_id in pairs:
            u, v = self._key_of[u_id], self._key_of[v_id]
            res.append((u, v, self._edge_attrs.get((u, v), {})) if data else (u, v))
        return res

    def in_degree(self, n: Optional[Node]=None):
        if n is None:
            return [(self._key_of[i], d) for i, d in self._g.all_in_degree()]
        else:
            return self._g.in_degree(self._id(n))

    def out_degree(self, n: Optional[Node]=None):
        if n is None:
            return [(self._key_of[i], d) for i, d in self._g.all_out_degree()]
        else:
            return self._g.out_degree(self._id(n))

    def is_directed(self) -> bool:
        return True

    def is_multigraph(self) -> bool:
        return False

    def reverse(self, copy: bool=False) -> "DiGraph":
        H = DiGraph()
        for n in self.nodes():
            H.add_node(n, **self._node_attrs.get(n, {}))
        for u, v in self.edges():
            data = dict(self._edge_attrs.get((u, v), {}))
            H.add_edge(v, u, **data)
        return H

    def subgraph(self, nodes: Iterable[Node]) -> "DiGraph":
        keep = set(nodes)
        H = DiGraph()
        for n in keep:
            if n in self._id_of:
                H.add_node(n, **self._node_attrs.get(n, {}))
        for u, v in self.edges():
            if u in keep and v in keep:
                H.add_edge(u, v, **self._edge_attrs.get((u, v), {}))
        return H

    @property
    def nodes_attrs(self) -> Dict[Node, AttrDict]:
        return self._node_attrs

    @property
    def edges_attrs(self) -> Dict[Tuple[Node, Node], AttrDict]:
        return self._edge_attrs

def _core_graph(obj: Union[DiGraph, _CDiGraph]) -> _CDiGraph:
    if isinstance(obj, DiGraph):
        return obj._g
    return obj

def topological_sort(G: Union[DiGraph, _CDiGraph]) -> List[Node]:
    core = _core_graph(G)
    order_ids = _c_toposort(core)
    if isinstance(G, DiGraph):
        return [G._key_of[i] for i in order_ids]
    return order_ids

def strongly_connected_components(G: Union[DiGraph, _CDiGraph]):
    core = _core_graph(G)
    comps = _c_scc(core)
    if isinstance(G, DiGraph):
        return [[G._key_of[i] for i in comp] for comp in comps]
    return comps

def is_directed_acyclic_graph(G: Union[DiGraph, _CDiGraph]) -> bool:
    return _c_is_dag(_core_graph(G))

def immediate_dominators(G: Union[DiGraph, _CDiGraph], start: Node):
    if isinstance(G, DiGraph):
        sid = G._id(start)
        idoms = _c_idoms(G._g, sid)
        return {G._key_of[k]: G._key_of[v] for k, v in idoms.items()}
    else:
        return _c_idoms(G, start)

def dominance_frontiers(G: Union[DiGraph, _CDiGraph], start: Node):
    if isinstance(G, DiGraph):
        sid = G._id(start)
        df = _c_df(G._g, sid)
        return {G._key_of[k]: [G._key_of[v] for v in vs] for k, vs in df.items()}
    else:
        return _c_df(G, start)
