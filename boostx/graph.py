from __future__ import annotations

from collections import deque
from typing import Any, Dict, Iterable, Iterator, List, Optional, Set, Tuple, Union

from ._core import FastDiGraph as _CDiGraph
from .exception import NetworkXError, NodeNotFound

Node = Any
EdgeKey = Union[str, int]
AttrDict = Dict[str, Any]


def _as_iterable(obj: Optional[Union[Node, Iterable[Node]]]) -> Optional[List[Node]]:
    if obj is None:
        return None
    if isinstance(obj, (str, bytes)):
        return [obj]
    try:
        return list(obj)  # type: ignore[arg-type]
    except TypeError:
        return [obj]  # type: ignore[list-item]


class DiGraph:
    """
    Python-facing wrapper mimicking the essential surface of networkx.DiGraph.
    Heavy operations are delegated to the C++ FastDiGraph, but adjacency
    information is mirrored in Python for quick introspection.
    """

    def __init__(self):
        self._g = _CDiGraph()
        self._id_of: Dict[Node, int] = {}
        self._node_of: Dict[int, Node] = {}
        self._node_attrs: Dict[Node, AttrDict] = {}
        self._edge_attrs: Dict[Tuple[Node, Node], AttrDict] = {}
        self._succ: Dict[Node, Dict[Node, AttrDict]] = {}
        self._pred: Dict[Node, Dict[Node, AttrDict]] = {}

    # ------------------------------------------------------------------ helpers
    def _ensure_node(self, n: Node, attrs: Optional[AttrDict] = None) -> int:
        if n in self._id_of:
            if attrs:
                self._node_attrs.setdefault(n, {}).update(attrs)
                self._g.set_node_attrs(self._id_of[n], self._node_attrs[n])
            return self._id_of[n]
        nid = self._g.add_node({})
        self._id_of[n] = nid
        self._node_of[nid] = n
        self._node_attrs[n] = dict(attrs or {})
        self._succ.setdefault(n, {})
        self._pred.setdefault(n, {})
        if self._node_attrs[n]:
            self._g.set_node_attrs(nid, self._node_attrs[n])
        return nid

    def _id(self, n: Node) -> int:
        if n not in self._id_of:
            raise NodeNotFound(f"Node {n!r} not in graph")
        return self._id_of[n]

    def _edge_attr(self, u: Node, v: Node) -> AttrDict:
        return self._edge_attrs.setdefault((u, v), {})

    # ---------------------------------------------------------------- mutation
    def add_node(self, n: Node, **attrs: Any) -> None:
        self._ensure_node(n, attrs)

    def add_nodes_from(
        self, nodes: Iterable[Union[Node, Tuple[Node, AttrDict]]]
    ) -> None:
        for it in nodes:
            if isinstance(it, tuple) and len(it) == 2 and isinstance(it[1], dict):
                self.add_node(it[0], **it[1])
            else:
                self.add_node(it)  # type: ignore[arg-type]

    def add_edge(self, u: Node, v: Node, **attrs: Any) -> None:
        uid = self._ensure_node(u)
        vid = self._ensure_node(v)
        data = self._edge_attr(u, v)
        data.update(attrs)
        self._succ.setdefault(u, {})[v] = data
        self._pred.setdefault(v, {})[u] = data
        self._g.add_edge(uid, vid, data)

    def add_edges_from(
        self,
        ebunch: Iterable[
            Union[Tuple[Node, Node], Tuple[Node, Node, AttrDict]]
        ],
    ) -> None:
        batch_u: List[int] = []
        batch_v: List[int] = []
        batch_attrs: List[AttrDict] = []
        for edge in ebunch:
            if len(edge) == 2:
                u, v = edge  # type: ignore[misc]
                data: AttrDict = {}
            elif len(edge) == 3:
                u, v, data = edge  # type: ignore[misc]
                if not isinstance(data, dict):
                    data = dict(data)
            else:
                raise NetworkXError("Edge tuple must be (u,v) or (u,v,attrs)")
            uid = self._ensure_node(u)
            vid = self._ensure_node(v)
            store = self._edge_attr(u, v)
            store.update(data)
            self._succ.setdefault(u, {})[v] = store
            self._pred.setdefault(v, {})[u] = store
            batch_u.append(uid)
            batch_v.append(vid)
            batch_attrs.append(store)
        if batch_u:
            self._g.add_edges_from(batch_u, batch_v, batch_attrs)

    def remove_node(self, n: Node) -> None:
        if n not in self._id_of:
            raise NodeNotFound(f"Node {n!r} not in graph")
        for pred in list(self._pred.get(n, {}).keys()):
            self.remove_edge(pred, n)
        for succ in list(self._succ.get(n, {}).keys()):
            self.remove_edge(n, succ)
        nid = self._id_of.pop(n)
        self._g.remove_node(nid)
        self._node_of.pop(nid, None)
        self._node_attrs.pop(n, None)
        self._succ.pop(n, None)
        self._pred.pop(n, None)

    def remove_nodes_from(self, nodes: Iterable[Node]) -> None:
        for n in list(nodes):
            if n in self._id_of:
                self.remove_node(n)

    def remove_edge(self, u: Node, v: Node) -> None:
        if (u, v) not in self._edge_attrs:
            raise NetworkXError(f"Edge ({u!r}, {v!r}) not in graph")
        uid = self._id(u)
        vid = self._id(v)
        self._g.remove_edge(uid, vid)
        self._edge_attrs.pop((u, v), None)
        self._succ.get(u, {}).pop(v, None)
        self._pred.get(v, {}).pop(u, None)

    def remove_edges_from(self, ebunch: Iterable[Tuple[Node, Node]]) -> None:
        for u, v in list(ebunch):
            if (u, v) in self._edge_attrs:
                self.remove_edge(u, v)

    def clear(self) -> None:
        self._g.clear()
        self._id_of.clear()
        self._node_of.clear()
        self._node_attrs.clear()
        self._edge_attrs.clear()
        self._succ.clear()
        self._pred.clear()

    # ---------------------------------------------------------------- queries
    def has_node(self, n: Node) -> bool:
        return n in self._id_of and self._g.has_node(self._id_of[n])

    def has_edge(self, u: Node, v: Node) -> bool:
        if (u, v) not in self._edge_attrs:
            return False
        return self._g.has_edge(self._id_of.get(u, -1), self._id_of.get(v, -1))

    def nodes(self, data: bool = False, default: Optional[Any] = None):
        if not data:
            return list(self._id_of.keys())
        out = []
        for n in self._id_of.keys():
            attrs = self._node_attrs.get(n, {})
            if not attrs and default is not None:
                out.append((n, default))
            else:
                out.append((n, attrs))
        return out

    def edges(
        self,
        nbunch: Optional[Iterable[Node]] = None,
        data: bool = False,
        default: Optional[Any] = None,
    ):
        if nbunch is None:
            iterable = self._edge_attrs.items()
        else:
            nodes = set(_as_iterable(nbunch) or [])
            iterable = []
            for u in nodes:
                for v in self._succ.get(u, {}):
                    attrs = self._edge_attrs.get((u, v))
                    if attrs is not None:
                        iterable.append(((u, v), attrs))
        res = []
        for (u, v), attrs in iterable:
            if data:
                payload = attrs if attrs or default is None else default
                res.append((u, v, payload))
            else:
                res.append((u, v))
        return res

    def out_edges(
        self,
        nbunch: Optional[Iterable[Node]] = None,
        data: bool = False,
        default: Optional[Any] = None,
    ):
        nodes = _as_iterable(nbunch) or list(self._succ.keys())
        res = []
        for u in nodes:
            for v, attrs in self._succ.get(u, {}).items():
                if data:
                    payload = attrs if attrs or default is None else default
                    res.append((u, v, payload))
                else:
                    res.append((u, v))
        return res

    def in_edges(
        self,
        nbunch: Optional[Iterable[Node]] = None,
        data: bool = False,
        default: Optional[Any] = None,
    ):
        nodes = _as_iterable(nbunch) or list(self._pred.keys())
        res = []
        for v in nodes:
            for u, attrs in self._pred.get(v, {}).items():
                if data:
                    payload = attrs if attrs or default is None else default
                    res.append((u, v, payload))
                else:
                    res.append((u, v))
        return res

    def predecessors(self, n: Node) -> List[Node]:
        return list(self._pred.get(n, {}).keys())

    def successors(self, n: Node) -> List[Node]:
        return list(self._succ.get(n, {}).keys())

    def neighbors(self, n: Node) -> List[Node]:
        return self.successors(n)

    def out_degree(self, nbunch: Optional[Iterable[Node]] = None):
        nodes = _as_iterable(nbunch)
        if nodes is None:
            return [(n, len(self._succ.get(n, {}))) for n in self.nodes()]
        if len(nodes) == 1:
            return len(self._succ.get(nodes[0], {}))
        return [(n, len(self._succ.get(n, {}))) for n in nodes]

    def in_degree(self, nbunch: Optional[Iterable[Node]] = None):
        nodes = _as_iterable(nbunch)
        if nodes is None:
            return [(n, len(self._pred.get(n, {}))) for n in self.nodes()]
        if len(nodes) == 1:
            return len(self._pred.get(nodes[0], {}))
        return [(n, len(self._pred.get(n, {}))) for n in nodes]

    def degree(self, nbunch: Optional[Iterable[Node]] = None):
        nodes = _as_iterable(nbunch)
        if nodes is None:
            return [
                (n, len(self._pred.get(n, {})) + len(self._succ.get(n, {})))
                for n in self.nodes()
            ]
        if len(nodes) == 1:
            n = nodes[0]
            return len(self._pred.get(n, {})) + len(self._succ.get(n, {}))
        return [
            (n, len(self._pred.get(n, {})) + len(self._succ.get(n, {})))
            for n in nodes
        ]

    def number_of_nodes(self) -> int:
        return len(self._id_of)

    def number_of_edges(self) -> int:
        return len(self._edge_attrs)

    def get_edge_data(
        self, u: Node, v: Node, default: Optional[Any] = None
    ) -> AttrDict:
        return self._edge_attrs.get((u, v), default)

    def copy(self) -> "DiGraph":
        H = DiGraph()
        for n, attrs in self._node_attrs.items():
            H.add_node(n, **attrs)
        for (u, v), attrs in self._edge_attrs.items():
            H.add_edge(u, v, **attrs)
        return H

    def reverse(self, copy: bool = False) -> "DiGraph":
        H = DiGraph()
        for n, attrs in self._node_attrs.items():
            H.add_node(n, **attrs)
        for (u, v), attrs in self._edge_attrs.items():
            H.add_edge(v, u, **attrs)
        if copy:
            return H
        return H  # identical behaviour; we always return a new graph

    def subgraph(self, nodes: Iterable[Node]) -> "DiGraph":
        keep = set(nodes)
        H = DiGraph()
        for n in keep:
            if n in self._id_of:
                H.add_node(n, **self._node_attrs.get(n, {}))
        for (u, v), attrs in self._edge_attrs.items():
            if u in keep and v in keep:
                H.add_edge(u, v, **attrs)
        return H

    def __contains__(self, n: Node) -> bool:
        return self.has_node(n)

    def __iter__(self) -> Iterator[Node]:
        return iter(self.nodes())

    def __len__(self) -> int:
        return self.number_of_nodes()

    # Convenience views ------------------------------------------------------
    @property
    def succ(self) -> Dict[Node, Dict[Node, AttrDict]]:
        return self._succ

    @property
    def pred(self) -> Dict[Node, Dict[Node, AttrDict]]:
        return self._pred

    @property
    def adj(self) -> Dict[Node, Dict[Node, AttrDict]]:
        return self._succ


class MultiDiGraph:
    """
    Minimal MultiDiGraph implementation compatible with the subset of networkx
    that DaCe requires. Multiple edges are tracked by per-edge keys.
    """

    def __init__(self):
        self._node_attrs: Dict[Node, AttrDict] = {}
        self._succ: Dict[Node, Dict[Node, Dict[EdgeKey, AttrDict]]] = {}
        self._pred: Dict[Node, Dict[Node, Dict[EdgeKey, AttrDict]]] = {}
        self._next_key: Dict[Tuple[Node, Node], int] = {}

    # -- helpers --------------------------------------------------------------
    def _ensure_node(self, n: Node, attrs: Optional[AttrDict] = None) -> None:
        if n not in self._node_attrs:
            self._node_attrs[n] = dict(attrs or {})
            self._succ.setdefault(n, {})
            self._pred.setdefault(n, {})
        elif attrs:
            self._node_attrs[n].update(attrs)

    def add_node(self, n: Node, **attrs: Any) -> None:
        self._ensure_node(n, attrs)

    def add_nodes_from(
        self, nodes: Iterable[Union[Node, Tuple[Node, AttrDict]]]
    ) -> None:
        for it in nodes:
            if isinstance(it, tuple) and len(it) == 2 and isinstance(it[1], dict):
                self.add_node(it[0], **it[1])
            else:
                self.add_node(it)  # type: ignore[arg-type]

    def add_edge(
        self, u: Node, v: Node, key: Optional[EdgeKey] = None, **attrs: Any
    ) -> EdgeKey:
        self._ensure_node(u)
        self._ensure_node(v)
        store = self._succ.setdefault(u, {}).setdefault(v, {})
        if key is None:
            key = self._next_key.get((u, v), 0)
            while key in store:
                key += 1
            self._next_key[(u, v)] = key + 1
        data = store.setdefault(key, {})
        data.update(attrs)
        self._pred.setdefault(v, {}).setdefault(u, {})[key] = data
        return key

    def add_edges_from(
        self,
        ebunch: Iterable[
            Union[Tuple[Node, Node], Tuple[Node, Node, AttrDict], Tuple[Node, Node, EdgeKey, AttrDict]]
        ],
    ) -> None:
        for edge in ebunch:
            if len(edge) == 2:
                u, v = edge  # type: ignore[misc]
                self.add_edge(u, v)
            elif len(edge) == 3:
                u, v, data = edge  # type: ignore[misc]
                if isinstance(data, dict):
                    self.add_edge(u, v, **data)
                else:
                    self.add_edge(u, v, **dict(data))
            elif len(edge) == 4:
                u, v, key, data = edge  # type: ignore[misc]
                if not isinstance(data, dict):
                    data = dict(data)
                self.add_edge(u, v, key, **data)
            else:
                raise NetworkXError("Invalid MultiDiGraph edge tuple")

    def remove_edge(
        self, u: Node, v: Node, key: Optional[EdgeKey] = None
    ) -> None:
        if key is None:
            try:
                key = next(iter(self._succ[u][v]))
            except KeyError as exc:
                raise NetworkXError(f"Edge ({u!r}, {v!r}) not in graph") from exc
        try:
            del self._succ[u][v][key]
            if not self._succ[u][v]:
                del self._succ[u][v]
        except KeyError as exc:
            raise NetworkXError(f"Edge ({u!r}, {v!r}, {key!r}) not in graph") from exc
        try:
            del self._pred[v][u][key]
            if not self._pred[v][u]:
                del self._pred[v][u]
        except KeyError:
            pass

    def remove_node(self, n: Node) -> None:
        if n not in self._node_attrs:
            raise NodeNotFound(f"Node {n!r} not in graph")
        for pred in list(self._pred.get(n, {})):
            for key in list(self._pred[n][pred]):
                self.remove_edge(pred, n, key)
        for succ in list(self._succ.get(n, {})):
            for key in list(self._succ[n][succ]):
                self.remove_edge(n, succ, key)
        self._node_attrs.pop(n, None)
        self._succ.pop(n, None)
        self._pred.pop(n, None)

    def has_node(self, n: Node) -> bool:
        return n in self._node_attrs

    def has_edge(self, u: Node, v: Node, key: Optional[EdgeKey] = None) -> bool:
        if u not in self._succ or v not in self._succ[u]:
            return False
        if key is None:
            return bool(self._succ[u][v])
        return key in self._succ[u][v]

    def nodes(self, data: bool = False, default: Optional[Any] = None):
        if not data:
            return list(self._node_attrs.keys())
        res = []
        for n, attrs in self._node_attrs.items():
            payload = attrs if attrs or default is None else default
            res.append((n, payload))
        return res

    def edges(
        self,
        nbunch: Optional[Iterable[Node]] = None,
        data: bool = False,
        keys: bool = False,
        default: Optional[Any] = None,
    ):
        nodes = _as_iterable(nbunch) or list(self._succ.keys())
        res = []
        for u in nodes:
            for v, keyed in self._succ.get(u, {}).items():
                for key, attrs in keyed.items():
                    payload = attrs if attrs or default is None else default
                    if keys and data:
                        res.append((u, v, key, payload))
                    elif keys:
                        res.append((u, v, key))
                    elif data:
                        res.append((u, v, payload))
                    else:
                        res.append((u, v))
        return res

    def in_edges(
        self,
        nbunch: Optional[Iterable[Node]] = None,
        data: bool = False,
        keys: bool = False,
        default: Optional[Any] = None,
    ):
        nodes = _as_iterable(nbunch) or list(self._pred.keys())
        res = []
        for v in nodes:
            for u, keyed in self._pred.get(v, {}).items():
                for key, attrs in keyed.items():
                    payload = attrs if attrs or default is None else default
                    if keys and data:
                        res.append((u, v, key, payload))
                    elif keys:
                        res.append((u, v, key))
                    elif data:
                        res.append((u, v, payload))
                    else:
                        res.append((u, v))
        return res

    def out_edges(
        self,
        nbunch: Optional[Iterable[Node]] = None,
        data: bool = False,
        keys: bool = False,
        default: Optional[Any] = None,
    ):
        return self.edges(nbunch, data=data, keys=keys, default=default)

    def predecessors(self, n: Node) -> List[Node]:
        return list(self._pred.get(n, {}))

    def successors(self, n: Node) -> List[Node]:
        return list(self._succ.get(n, {}))

    def get_edge_data(
        self, u: Node, v: Node, key: Optional[EdgeKey] = None, default: Optional[Any] = None
    ):
        keyed = self._succ.get(u, {}).get(v)
        if keyed is None:
            return default
        if key is None:
            return {k: attrs for k, attrs in keyed.items()}
        return keyed.get(key, default)

    def number_of_edges(self) -> int:
        total = 0
        for keyed in self._succ.values():
            for edges in keyed.values():
                total += len(edges)
        return total

    def out_degree(self, nbunch: Optional[Iterable[Node]] = None):
        nodes = _as_iterable(nbunch)
        def deg(node: Node) -> int:
            return sum(len(edges) for edges in self._succ.get(node, {}).values())
        if nodes is None:
            return [(n, deg(n)) for n in self.nodes()]
        if len(nodes) == 1:
            return deg(nodes[0])
        return [(n, deg(n)) for n in nodes]

    def in_degree(self, nbunch: Optional[Iterable[Node]] = None):
        nodes = _as_iterable(nbunch)
        def deg(node: Node) -> int:
            return sum(len(edges) for edges in self._pred.get(node, {}).values())
        if nodes is None:
            return [(n, deg(n)) for n in self.nodes()]
        if len(nodes) == 1:
            return deg(nodes[0])
        return [(n, deg(n)) for n in nodes]

    def degree(self, nbunch: Optional[Iterable[Node]] = None):
        nodes = _as_iterable(nbunch)
        def deg(node: Node) -> int:
            return sum(len(edges) for edges in self._succ.get(node, {}).values()) + \
                   sum(len(edges) for edges in self._pred.get(node, {}).values())
        if nodes is None:
            return [(n, deg(n)) for n in self.nodes()]
        if len(nodes) == 1:
            return deg(nodes[0])
        return [(n, deg(n)) for n in nodes]

    def number_of_nodes(self) -> int:
        return len(self._node_attrs)

    def copy(self) -> "MultiDiGraph":
        H = MultiDiGraph()
        for n, attrs in self._node_attrs.items():
            H.add_node(n, **attrs)
        for u, keyed in self._succ.items():
            for v, edges in keyed.items():
                for key, attrs in edges.items():
                    H.add_edge(u, v, key, **attrs)
        return H

    @property
    def succ(self):
        return self._succ

    @property
    def pred(self):
        return self._pred


class MultiGraph(MultiDiGraph):
    """
    Undirected variant sharing the same data structures as MultiDiGraph
    with mirrored adjacency.
    """

    def add_edge(
        self, u: Node, v: Node, key: Optional[EdgeKey] = None, **attrs: Any
    ) -> EdgeKey:
        k = super().add_edge(u, v, key, **attrs)
        # Mirror for undirected behaviour
        if u != v:
            self._succ.setdefault(v, {}).setdefault(u, {})[k] = self._succ[u][v][k]
            self._pred.setdefault(u, {}).setdefault(v, {})[k] = self._pred[v][u][k]
        return k

    def remove_edge(
        self, u: Node, v: Node, key: Optional[EdgeKey] = None
    ) -> None:
        if key is None:
            try:
                key = next(iter(self._succ[u][v]))
            except KeyError as exc:
                raise NetworkXError(f"Edge ({u!r}, {v!r}) not in graph") from exc
        try:
            attrs = self._succ[u][v].pop(key)
            if not self._succ[u][v]:
                del self._succ[u][v]
        except KeyError as exc:
            raise NetworkXError(f"Edge ({u!r}, {v!r}, {key!r}) not in graph") from exc
        try:
            self._pred[v][u].pop(key, None)
            if not self._pred[v][u]:
                del self._pred[v][u]
        except KeyError:
            pass
        if u != v:
            self._succ.get(v, {}).get(u, {}).pop(key, None)
            self._pred.get(u, {}).get(v, {}).pop(key, None)

    def edges(
        self,
        nbunch: Optional[Iterable[Node]] = None,
        data: bool = False,
        keys: bool = False,
        default: Optional[Any] = None,
    ):
        nodes = _as_iterable(nbunch) or list(self._succ.keys())
        seen: Set[Tuple[Node, Node]] = set()
        res = []
        def canon(u: Node, v: Node) -> Tuple[Node, Node]:
            if u == v:
                return (u, v)
            ordered = sorted((u, v), key=lambda x: (repr(x), id(x)))
            return (ordered[0], ordered[1])
        for u in nodes:
            for v, keyed in self._succ.get(u, {}).items():
                pair = canon(u, v)
                if u != v and pair in seen:
                    continue
                for key, attrs in keyed.items():
                    payload = attrs if attrs or default is None else default
                    if keys and data:
                        res.append((u, v, key, payload))
                    elif keys:
                        res.append((u, v, key))
                    elif data:
                        res.append((u, v, payload))
                    else:
                        res.append((u, v))
                seen.add(pair)
        return res

    def out_edges(
        self,
        nbunch: Optional[Iterable[Node]] = None,
        data: bool = False,
        keys: bool = False,
        default: Optional[Any] = None,
    ):
        return self.edges(nbunch, data=data, keys=keys, default=default)

    def in_edges(
        self,
        nbunch: Optional[Iterable[Node]] = None,
        data: bool = False,
        keys: bool = False,
        default: Optional[Any] = None,
    ):
        return self.edges(nbunch, data=data, keys=keys, default=default)

    def number_of_edges(self) -> int:
        seen: Set[Tuple[Node, Node]] = set()
        total = 0
        def canon(u: Node, v: Node) -> Tuple[Node, Node]:
            if u == v:
                return (u, v)
            ordered = sorted((u, v), key=lambda x: (repr(x), id(x)))
            return (ordered[0], ordered[1])
        for u, nbrs in self._succ.items():
            for v, keyed in nbrs.items():
                if u == v:
                    total += len(keyed)
                else:
                    pair = canon(u, v)
                    if pair in seen:
                        continue
                    total += len(keyed)
                    seen.add(pair)
        return total


def ensure_digraph(obj: Union[DiGraph, _CDiGraph]) -> _CDiGraph:
    if isinstance(obj, DiGraph):
        return obj._g
    return obj


__all__ = [
    "DiGraph",
    "MultiDiGraph",
    "MultiGraph",
    "ensure_digraph",
]
