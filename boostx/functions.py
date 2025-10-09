from __future__ import annotations

from collections import deque
import math
import random
from typing import Any, Deque, Dict, Iterable, Iterator, List, Optional, Sequence, Set, Tuple, Union

from ._core import (
    FastDiGraph as _CDiGraph,
    dominance_frontiers as _c_df,
    immediate_dominators as _c_idoms,
    is_directed_acyclic_graph as _c_is_dag,
    strongly_connected_components as _c_scc,
    topological_sort as _c_toposort,
)
from .exception import (
    NetworkXError,
    NetworkXNoCycle,
    NetworkXNoPath,
    NetworkXUnfeasible,
    NodeNotFound,
)
from .graph import DiGraph, MultiDiGraph, MultiGraph, ensure_digraph

Node = Any
GraphLike = Union[DiGraph, MultiDiGraph, MultiGraph, _CDiGraph]


# ---------------------------------------------------------------------------
# Helper utilities
# ---------------------------------------------------------------------------

def _graph_nodes(G: GraphLike) -> List[Node]:
    if isinstance(G, DiGraph):
        return G.nodes()
    if isinstance(G, (MultiDiGraph, MultiGraph)):
        return G.nodes()
    return list(G.nodes())


def _iter_successors(G: GraphLike, node: Node) -> List[Node]:
    if isinstance(G, DiGraph):
        if not G.has_node(node):
            raise NodeNotFound(f"Node {node!r} not in graph")
        return G.successors(node)
    if isinstance(G, (MultiDiGraph, MultiGraph)):
        if not G.has_node(node):
            raise NodeNotFound(f"Node {node!r} not in graph")
        return G.successors(node)
    return G.successors(node)  # type: ignore[attr-defined]


def _iter_predecessors(G: GraphLike, node: Node) -> List[Node]:
    if isinstance(G, DiGraph):
        if not G.has_node(node):
            raise NodeNotFound(f"Node {node!r} not in graph")
        return G.predecessors(node)
    if isinstance(G, MultiDiGraph):
        if not G.has_node(node):
            raise NodeNotFound(f"Node {node!r} not in graph")
        return G.predecessors(node)
    if isinstance(G, MultiGraph):
        return G.predecessors(node)
    return G.predecessors(node)  # type: ignore[attr-defined]


def _ensure_node_exists(G: GraphLike, node: Node) -> None:
    if isinstance(G, (DiGraph, MultiDiGraph, MultiGraph)):
        if not G.has_node(node):
            raise NodeNotFound(f"Node {node!r} not in graph")
    else:
        if not G.has_node(node):  # type: ignore[attr-defined]
            raise NodeNotFound(f"Node {node!r} not in graph")


def _edge_capacity(data: Dict[str, Any], capacity: Optional[str]) -> float:
    if capacity is None:
        return float(data.get("weight", 1))
    return float(data.get(capacity, data.get("weight", 1)))


def _build_capacity_graph(G: GraphLike, capacity: Optional[str]) -> Dict[Node, Dict[Node, float]]:
    cap_graph: Dict[Node, Dict[Node, float]] = {}
    if isinstance(G, DiGraph):
        for (u, v), data in G._edge_attrs.items():
            cap = _edge_capacity(data, capacity)
            cap_graph.setdefault(u, {})[v] = cap
    elif isinstance(G, MultiDiGraph):
        for u, nbrs in G.succ.items():
            for v, keyed in nbrs.items():
                total = 0.0
                for attrs in keyed.values():
                    total += _edge_capacity(attrs, capacity)
                cap_graph.setdefault(u, {})[v] = total
    elif isinstance(G, MultiGraph):
        for u, nbrs in G.succ.items():
            for v, keyed in nbrs.items():
                total = 0.0
                for attrs in keyed.values():
                    total += _edge_capacity(attrs, capacity)
                cap_graph.setdefault(u, {})[v] = total
                cap_graph.setdefault(v, {})[u] = total
    else:
        for u, v in G.edges():  # type: ignore[attr-defined]
            cap_graph.setdefault(u, {})[v] = 1.0
    # Ensure reverse adjacency exists
    for u in list(cap_graph.keys()):
        for v in list(cap_graph[u].keys()):
            cap_graph.setdefault(v, {})
    return cap_graph


# ---------------------------------------------------------------------------
# Simple wrappers mirroring module level functions from networkx
# ---------------------------------------------------------------------------

def add_node(G: GraphLike, n: Node, **attrs: Any) -> None:
    G.add_node(n, **attrs)  # type: ignore[attr-defined]


def add_edge(G: GraphLike, u: Node, v: Node, **attrs: Any) -> None:
    G.add_edge(u, v, **attrs)  # type: ignore[attr-defined]


def remove_node(G: GraphLike, n: Node) -> None:
    G.remove_node(n)  # type: ignore[attr-defined]


def remove_edge(G: GraphLike, u: Node, v: Node) -> None:
    G.remove_edge(u, v)  # type: ignore[attr-defined]


def nodes(G: GraphLike, data: bool = False, default: Optional[Any] = None):
    return G.nodes(data=data, default=default)  # type: ignore[attr-defined]


def edges(
    G: GraphLike,
    nbunch: Optional[Iterable[Node]] = None,
    data: bool = False,
    default: Optional[Any] = None,
    keys: bool = False,
):
    if isinstance(G, (MultiDiGraph, MultiGraph)):
        return G.edges(nbunch, data=data, keys=keys, default=default)
    return G.edges(nbunch, data=data, default=default)  # type: ignore[attr-defined]


def in_edges(
    G: GraphLike,
    nbunch: Optional[Iterable[Node]] = None,
    data: bool = False,
    default: Optional[Any] = None,
    keys: bool = False,
):
    if isinstance(G, (MultiDiGraph, MultiGraph)):
        return G.in_edges(nbunch, data=data, keys=keys, default=default)
    return G.in_edges(nbunch, data=data, default=default)  # type: ignore[attr-defined]


def out_edges(
    G: GraphLike,
    nbunch: Optional[Iterable[Node]] = None,
    data: bool = False,
    default: Optional[Any] = None,
    keys: bool = False,
):
    if isinstance(G, (MultiDiGraph, MultiGraph)):
        return G.out_edges(nbunch, data=data, keys=keys, default=default)
    return G.out_edges(nbunch, data=data, default=default)  # type: ignore[attr-defined]


def number_of_nodes(G: GraphLike) -> int:
    return G.number_of_nodes()  # type: ignore[attr-defined]


def number_of_edges(G: GraphLike) -> int:
    return G.number_of_edges()  # type: ignore[attr-defined]


def in_degree(G: GraphLike, nbunch: Optional[Iterable[Node]] = None):
    return G.in_degree(nbunch)  # type: ignore[attr-defined]


def out_degree(G: GraphLike, nbunch: Optional[Iterable[Node]] = None):
    return G.out_degree(nbunch)  # type: ignore[attr-defined]


def pred(G: GraphLike):
    if isinstance(G, (DiGraph, MultiDiGraph, MultiGraph)):
        return G.pred
    raise NetworkXError("pred is only supported for BoostX graph objects")


def reverse(G: GraphLike, copy: bool = True) -> GraphLike:
    if isinstance(G, DiGraph):
        return G.reverse(copy=copy)
    if isinstance(G, MultiDiGraph):
        H = MultiDiGraph()
        for n, attrs in G.nodes(data=True):
            attrs_dict = dict(attrs) if isinstance(attrs, dict) else dict(attrs or {})
            H.add_node(n, **attrs_dict)
        for u, v, key, data in G.edges(data=True, keys=True):
            data_dict = dict(data) if isinstance(data, dict) else dict(data or {})
            H.add_edge(v, u, key, **data_dict)
        return H
    if isinstance(G, MultiGraph):
        return G.copy()
    raise NetworkXError("reverse not supported for this graph type")


def get_node_attributes(G: GraphLike, name: str) -> Dict[Node, Any]:
    result: Dict[Node, Any] = {}
    if isinstance(G, DiGraph):
        for n, attrs in G._node_attrs.items():
            if name in attrs:
                result[n] = attrs[name]
    elif isinstance(G, (MultiDiGraph, MultiGraph)):
        for n, attrs in G._node_attrs.items():
            if name in attrs:
                result[n] = attrs[name]
    else:
        for n in G.nodes():  # type: ignore[attr-defined]
            data = G.get_node_attrs(n) if hasattr(G, "get_node_attrs") else {}  # type: ignore[attr-defined]
            if name in data:
                result[n] = data[name]
    return result


def to_edgelist(G: GraphLike):
    if isinstance(G, (MultiDiGraph, MultiGraph)):
        return G.edges(data=True, keys=True)
    return G.edges(data=True)  # type: ignore[attr-defined]


# ---------------------------------------------------------------------------
# Traversal and reachability
# ---------------------------------------------------------------------------

def ancestors(G: GraphLike, source: Node) -> Set[Node]:
    _ensure_node_exists(G, source)
    seen: Set[Node] = set()
    queue: Deque[Node] = deque(_iter_predecessors(G, source))
    while queue:
        node = queue.popleft()
        if node in seen:
            continue
        seen.add(node)
        queue.extend(_iter_predecessors(G, node))
    return seen


def descendants(G: GraphLike, source: Node) -> Set[Node]:
    _ensure_node_exists(G, source)
    seen: Set[Node] = set()
    queue: Deque[Node] = deque(_iter_successors(G, source))
    while queue:
        node = queue.popleft()
        if node in seen:
            continue
        seen.add(node)
        queue.extend(_iter_successors(G, node))
    return seen


def dfs_edges(
    G: GraphLike,
    source: Optional[Node] = None,
    depth_limit: Optional[int] = None,
) -> Iterator[Tuple[Node, Node]]:
    if source is None:
        nodes = _graph_nodes(G)
    else:
        nodes = [source]
    visited: Set[Node] = set()
    limit = depth_limit if depth_limit is not None else math.inf
    for start in nodes:
        if start in visited:
            continue
        stack: List[Tuple[Node, Iterator[Node], int]] = []
        visited.add(start)
        stack.append((start, iter(_iter_successors(G, start)), 0))
        while stack:
            parent, children, depth = stack[-1]
            if depth >= limit:
                stack.pop()
                continue
            try:
                child = next(children)
            except StopIteration:
                stack.pop()
                continue
            if child not in visited:
                visited.add(child)
                yield parent, child
                stack.append((child, iter(_iter_successors(G, child)), depth + 1))


def has_path(G: GraphLike, source: Node, target: Node) -> bool:
    _ensure_node_exists(G, source)
    _ensure_node_exists(G, target)
    if source == target:
        return True
    visited: Set[Node] = {source}
    queue: Deque[Node] = deque([source])
    while queue:
        node = queue.popleft()
        for nxt in _iter_successors(G, node):
            if nxt == target:
                return True
            if nxt not in visited:
                visited.add(nxt)
                queue.append(nxt)
    return False


def shortest_path(
    G: GraphLike,
    source: Optional[Node] = None,
    target: Optional[Node] = None,
    weight: Optional[str] = None,
) -> Union[List[Node], Dict[Node, List[Node]]]:
    if weight is not None:
        raise NetworkXUnfeasible("Weighted shortest paths are not implemented")
    if source is None:
        raise NetworkXError("source must be provided")
    _ensure_node_exists(G, source)
    if target is not None:
        _ensure_node_exists(G, target)
    parents: Dict[Node, Node] = {}
    visited: Set[Node] = {source}
    queue: Deque[Node] = deque([source])
    while queue:
        node = queue.popleft()
        if node == target:
            break
        for nxt in _iter_successors(G, node):
            if nxt not in visited:
                visited.add(nxt)
                parents[nxt] = node
                queue.append(nxt)
    if target is None:
        # build tree of shortest paths from source
        paths: Dict[Node, List[Node]] = {source: [source]}
        for node in visited:
            if node == source:
                continue
            path = [node]
            cur = node
            while cur != source:
                cur = parents[cur]
                path.append(cur)
            paths[node] = list(reversed(path))
        return paths
    if target not in visited:
        raise NetworkXNoPath(f"No path between {source!r} and {target!r}")
    path = [target]
    cur = target
    while cur != source:
        cur = parents[cur]
        path.append(cur)
    path.reverse()
    return path


def shortest_path_length(
    G: GraphLike,
    source: Node,
    target: Optional[Node] = None,
    weight: Optional[str] = None,
) -> Union[int, Dict[Node, int]]:
    if weight is not None:
        raise NetworkXUnfeasible("Weighted shortest paths are not implemented")
    _ensure_node_exists(G, source)
    parents: Dict[Node, int] = {source: 0}
    queue: Deque[Node] = deque([source])
    while queue:
        node = queue.popleft()
        if target is not None and node == target:
            return parents[node]
        for nxt in _iter_successors(G, node):
            if nxt not in parents:
                parents[nxt] = parents[node] + 1
                queue.append(nxt)
    if target is None:
        return parents
    raise NetworkXNoPath(f"No path between {source!r} and {target!r}")


def all_simple_paths(
    G: GraphLike,
    source: Node,
    target: Node,
    cutoff: Optional[int] = None,
) -> Iterator[List[Node]]:
    _ensure_node_exists(G, source)
    _ensure_node_exists(G, target)
    if cutoff is not None and cutoff < 0:
        return

    stack: List[Tuple[Node, Iterator[Node], List[Node]]] = []
    stack.append((source, iter(_iter_successors(G, source)), [source]))
    while stack:
        node, children, path = stack[-1]
        try:
            nxt = next(children)
        except StopIteration:
            stack.pop()
            continue
        if nxt in path:
            continue
        new_path = path + [nxt]
        if nxt == target:
            yield new_path
            continue
        if cutoff is not None and len(new_path) > cutoff:
            continue
        stack.append((nxt, iter(_iter_successors(G, nxt)), new_path))


def _canonical_cycle(cycle: Sequence[Node]) -> Tuple[Node, ...]:
    if not cycle:
        return tuple()
    min_index = min(range(len(cycle)), key=lambda i: (repr(cycle[i]), i))
    normalized = cycle[min_index:] + cycle[:min_index]
    return tuple(normalized)


def simple_cycles(G: GraphLike) -> List[List[Node]]:
    nodes = _graph_nodes(G)
    cycles: Set[Tuple[Node, ...]] = set()
    for start in nodes:
        stack: List[Tuple[Node, List[Node]]] = [(start, [start])]
        while stack:
            node, path = stack.pop()
            for nxt in _iter_successors(G, node):
                if nxt == start:
                    cycles.add(_canonical_cycle(path))
                elif nxt not in path:
                    stack.append((nxt, path + [nxt]))
    return [list(c) for c in cycles]


def find_cycle(
    G: GraphLike,
    source: Optional[Node] = None,
    orientation: Optional[str] = None,
) -> List[Tuple[Node, Node]]:
    nodes = _graph_nodes(G) if source is None else [source]
    visited: Set[Node] = set()
    stack: List[Node] = []
    on_stack: Set[Node] = set()

    def dfs(node: Node) -> Optional[List[Tuple[Node, Node]]]:
        visited.add(node)
        stack.append(node)
        on_stack.add(node)
        for nxt in _iter_successors(G, node):
            if nxt not in visited:
                res = dfs(nxt)
                if res:
                    return res
            elif nxt in on_stack:
                cycle: List[Tuple[Node, Node]] = []
                for i in range(len(stack) - 1, -1, -1):
                    u = stack[i]
                    v = stack[i + 1] if i + 1 < len(stack) else nxt
                    cycle.append((u, v))
                    if u == nxt:
                        break
                cycle.reverse()
                return cycle
        stack.pop()
        on_stack.remove(node)
        return None

    for node in nodes:
        if node in visited:
            continue
        cycle = dfs(node)
        if cycle:
            return cycle
    raise NetworkXNoCycle("No cycle found in graph")


# ---------------------------------------------------------------------------
# Connectivity and components
# ---------------------------------------------------------------------------

def strongly_connected_components(G: GraphLike) -> List[Set[Node]]:
    if isinstance(G, DiGraph):
        comps = _c_scc(G._g)
        return [set(G._node_of[i] for i in comp) for comp in comps]
    # Fallback to simple Kosaraju for python graphs
    order: List[Node] = []
    visited: Set[Node] = set()

    def dfs(node: Node) -> None:
        visited.add(node)
        for nxt in _iter_successors(G, node):
            if nxt not in visited:
                dfs(nxt)
        order.append(node)

    for node in _graph_nodes(G):
        if node not in visited:
            dfs(node)

    transposed: Dict[Node, List[Node]] = {n: [] for n in _graph_nodes(G)}
    for u in _graph_nodes(G):
        for v in _iter_successors(G, u):
            transposed.setdefault(v, []).append(u)

    visited.clear()
    comps: List[Set[Node]] = []

    def dfs_rev(node: Node, comp: Set[Node]) -> None:
        visited.add(node)
        comp.add(node)
        for nxt in transposed.get(node, []):
            if nxt not in visited:
                dfs_rev(nxt, comp)

    for node in reversed(order):
        if node not in visited:
            comp: Set[Node] = set()
            dfs_rev(node, comp)
            comps.append(comp)
    return comps


def topological_sort(G: GraphLike) -> List[Node]:
    if isinstance(G, DiGraph):
        order_ids = _c_toposort(G._g)
        if len(order_ids) != G.number_of_nodes() and G.number_of_nodes() > 0:
            raise NetworkXUnfeasible("Graph contains a cycle")
        return [G._node_of[i] for i in order_ids]
    indeg: Dict[Node, int] = {n: 0 for n in _graph_nodes(G)}
    for u in _graph_nodes(G):
        for v in _iter_successors(G, u):
            indeg[v] = indeg.get(v, 0) + 1
    queue: Deque[Node] = deque([n for n, d in indeg.items() if d == 0])
    order: List[Node] = []
    while queue:
        node = queue.popleft()
        order.append(node)
        for nxt in _iter_successors(G, node):
            indeg[nxt] -= 1
            if indeg[nxt] == 0:
                queue.append(nxt)
    if len(order) != len(indeg):
        raise NetworkXUnfeasible("Graph contains a cycle")
    return order


def is_directed_acyclic_graph(G: GraphLike) -> bool:
    if isinstance(G, DiGraph):
        return _c_is_dag(G._g)
    try:
        topological_sort(G)
        return True
    except NetworkXUnfeasible:
        return False


def immediate_dominators(G: GraphLike, start: Node):
    if isinstance(G, DiGraph):
        sid = G._id(start)
        res = _c_idoms(G._g, sid)
        return {G._node_of[v]: G._node_of[d] for v, d in res.items()}
    raise NetworkXError("Immediate dominators require a DiGraph instance")


def dominance_frontiers(G: GraphLike, start: Node):
    if isinstance(G, DiGraph):
        sid = G._id(start)
        res = _c_df(G._g, sid)
        return {
            G._node_of[v]: [G._node_of[d] for d in doms] for v, doms in res.items()
        }
    raise NetworkXError("Dominance frontiers require a DiGraph instance")


def weakly_connected_components(G: GraphLike) -> List[Set[Node]]:
    visited: Set[Node] = set()
    comps: List[Set[Node]] = []
    for node in _graph_nodes(G):
        if node in visited:
            continue
        component: Set[Node] = set()
        queue: Deque[Node] = deque([node])
        visited.add(node)
        while queue:
            cur = queue.popleft()
            component.add(cur)
            neighbors = set(_iter_successors(G, cur))
            neighbors.update(_iter_predecessors(G, cur))
            for nxt in neighbors:
                if nxt not in visited:
                    visited.add(nxt)
                    queue.append(nxt)
        comps.append(component)
    return comps


def number_connected_components(G: GraphLike) -> int:
    return len(weakly_connected_components(G))


def transitive_closure_dag(G: GraphLike) -> DiGraph:
    if not is_directed_acyclic_graph(G):
        raise NetworkXUnfeasible("Graph is not a DAG")
    closure = DiGraph()
    for n, attrs in nodes(G, data=True):
        attrs_dict = dict(attrs) if isinstance(attrs, dict) else dict(attrs or {})
        closure.add_node(n, **attrs_dict)
    for node in _graph_nodes(G):
        visited: Set[Node] = set()
        queue: Deque[Node] = deque(_iter_successors(G, node))
        while queue:
            nxt = queue.popleft()
            if nxt in visited:
                continue
            visited.add(nxt)
            closure.add_edge(node, nxt)
            queue.extend(_iter_successors(G, nxt))
    return closure


# ---------------------------------------------------------------------------
# Flow / cut algorithms
# ---------------------------------------------------------------------------

def edmonds_karp(
    G: GraphLike,
    source: Node,
    target: Node,
    capacity: Optional[str] = "capacity",
) -> Tuple[float, Dict[Node, Dict[Node, float]]]:
    _ensure_node_exists(G, source)
    _ensure_node_exists(G, target)
    if source == target:
        return 0.0, {}
    cap_graph = _build_capacity_graph(G, capacity)
    residual: Dict[Node, Dict[Node, float]] = {
        u: dict(neigh) for u, neigh in cap_graph.items()
    }
    for u in cap_graph:
        for v in cap_graph[u]:
            residual.setdefault(v, {}).setdefault(u, 0.0)
    flow: Dict[Node, Dict[Node, float]] = {}
    max_flow = 0.0
    while True:
        parent: Dict[Node, Optional[Node]] = {source: None}
        queue: Deque[Node] = deque([source])
        found = False
        while queue and not found:
            node = queue.popleft()
            for nxt, cap in residual.get(node, {}).items():
                if cap <= 0:
                    continue
                if nxt in parent:
                    continue
                parent[nxt] = node
                if nxt == target:
                    found = True
                    break
                queue.append(nxt)
        if target not in parent:
            break
        bottleneck = float("inf")
        v = target
        while v != source:
            u = parent[v]
            if u is None:
                break
            bottleneck = min(bottleneck, residual[u][v])
            v = u
        if not math.isfinite(bottleneck) or bottleneck <= 0:
            break
        v = target
        while v != source:
            u = parent[v]
            assert u is not None
            residual[u][v] -= bottleneck
            residual.setdefault(v, {}).setdefault(u, 0.0)
            residual[v][u] += bottleneck
            flow.setdefault(u, {}).setdefault(v, 0.0)
            flow[u][v] += bottleneck
            flow.setdefault(v, {}).setdefault(u, 0.0)
            flow[v][u] -= bottleneck
            v = u
        max_flow += bottleneck
    return max_flow, flow


def minimum_cut(
    G: GraphLike,
    s: Node,
    t: Node,
    capacity: Optional[str] = "capacity",
) -> Tuple[float, Tuple[Set[Node], Set[Node]]]:
    max_flow, residual_flow = edmonds_karp(G, s, t, capacity=capacity)
    # Build residual capacities to find reachable set.
    cap_graph = _build_capacity_graph(G, capacity)
    residual: Dict[Node, Dict[Node, float]] = {
        u: dict(neigh) for u, neigh in cap_graph.items()
    }
    for u, neigh in residual_flow.items():
        for v, flow_uv in neigh.items():
            residual.setdefault(u, {}).setdefault(v, 0.0)
            residual[u][v] -= flow_uv
    reachable: Set[Node] = set()
    queue: Deque[Node] = deque([s])
    reachable.add(s)
    while queue:
        node = queue.popleft()
        for nxt, cap in residual.get(node, {}).items():
            if cap > 1e-9 and nxt not in reachable:
                reachable.add(nxt)
                queue.append(nxt)
    all_nodes = set(_graph_nodes(G))
    return max_flow, (reachable, all_nodes - reachable)


# ---------------------------------------------------------------------------
# Miscellaneous utilities
# ---------------------------------------------------------------------------

def gnm_random_graph(
    n: int,
    m: int,
    seed: Optional[int] = None,
    directed: bool = False,
) -> GraphLike:
    if n < 0:
        raise NetworkXError("n must be >= 0")
    max_edges = n * (n - 1) if directed else n * (n - 1) // 2
    if m < 0 or m > max_edges:
        raise NetworkXError("Invalid number of edges for gnm_random_graph")
    rng = random.Random(seed)
    nodes = list(range(n))
    if directed:
        G: DiGraph = DiGraph()
        G.add_nodes_from(nodes)
        possible = [(u, v) for u in nodes for v in nodes if u != v]
    else:
        G = MultiGraph()
        G.add_nodes_from(nodes)
        possible = [(nodes[i], nodes[j]) for i in range(n) for j in range(i + 1, n)]
    for u, v in rng.sample(possible, m):
        G.add_edge(u, v)
    return G


def to_scipy_sparse_array(
    G: GraphLike,
    nodelist: Optional[List[Node]] = None,
    dtype: Any = float,
    weight: Optional[str] = None,
):
    try:
        import numpy as np  # type: ignore
        from scipy import sparse  # type: ignore
    except Exception as exc:  # pragma: no cover - optional dependency
        raise ImportError("SciPy is required for to_scipy_sparse_array") from exc

    if nodelist is None:
        nodelist = list(_graph_nodes(G))
    index = {node: i for i, node in enumerate(nodelist)}
    data: List[float] = []
    row: List[int] = []
    col: List[int] = []
    seen_pairs: Set[Tuple[Node, Node]] = set()
    for u in nodelist:
        for v in _iter_successors(G, u):
            if v not in index:
                continue
            if isinstance(G, DiGraph):
                attrs: Dict[str, Any] = G.get_edge_data(u, v, {}) or {}
                w = attrs.get(weight, 1) if weight else attrs.get("weight", 1)
            elif isinstance(G, MultiDiGraph):
                keyed = G.succ.get(u, {}).get(v, {})
                w = 0
                for data_dict in keyed.values():
                    w += data_dict.get(weight, 1) if weight else 1
            elif isinstance(G, MultiGraph):
                pair = tuple(sorted((u, v), key=lambda x: (repr(x), id(x))))
                if pair in seen_pairs:
                    continue
                seen_pairs.add(pair)
                keyed = G.succ.get(u, {}).get(v, {})
                w = 0
                for data_dict in keyed.values():
                    w += data_dict.get(weight, 1) if weight else 1
                row.append(index[u])
                col.append(index[v])
                data.append(w)
                if u != v:
                    row.append(index[v])
                    col.append(index[u])
                    data.append(w)
                continue
            else:
                w = 1
            row.append(index[u])
            col.append(index[v])
            data.append(w)
    mat = sparse.coo_matrix((np.array(data, dtype=dtype), (row, col)), shape=(len(nodelist), len(nodelist)))
    return mat


__all__ = [
    "add_node",
    "add_edge",
    "remove_node",
    "remove_edge",
    "nodes",
    "edges",
    "in_edges",
    "out_edges",
    "number_of_nodes",
    "number_of_edges",
    "in_degree",
    "out_degree",
    "pred",
    "reverse",
    "get_node_attributes",
    "to_edgelist",
    "ancestors",
    "descendants",
    "dfs_edges",
    "has_path",
    "shortest_path",
    "shortest_path_length",
    "all_simple_paths",
    "simple_cycles",
    "find_cycle",
    "strongly_connected_components",
    "topological_sort",
    "is_directed_acyclic_graph",
    "immediate_dominators",
    "dominance_frontiers",
    "weakly_connected_components",
    "number_connected_components",
    "transitive_closure_dag",
    "edmonds_karp",
    "minimum_cut",
    "gnm_random_graph",
    "to_scipy_sparse_array",
]
