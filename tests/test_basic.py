import boostx as bx
G = bx.DiGraph()
G.add_edges_from([("A","B"),("B","C"),("C","A"),("C","D")])
print("Nodes:", G.nodes())
print("Edges:", G.edges())
print("Is DAG?", bx.is_directed_acyclic_graph(G))
print("SCCs:", bx.strongly_connected_components(G))
try:
    topo = bx.topological_sort(G)
except bx.NetworkXUnfeasible:
    topo = None
print("Topo (None when cycle):", topo)
