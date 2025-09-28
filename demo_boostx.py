import boostx as bx

def main():
    print("=== Build graph ===")
    G = bx.DiGraph()
    G.add_nodes_from(["A", "B", "C", "D"])
    G.add_edge("A", "B", weight=3, kind="data")
    G.add_edge("B", "C", weight=1)
    G.add_edge("A", "C", weight=2)
    G.add_edge("C", "D")

    print("Nodes:", G.nodes())
    print("Edges (no data):", G.edges())
    print("Edges (with data):", G.edges(data=True))
    print("In-degree:", G.in_degree())
    print("Out-degree:", G.out_degree())

    print("\n=== Algorithms ===")
    print("Is DAG? ", bx.is_directed_acyclic_graph(G))
    print("Topological order:", bx.topological_sort(G))
    print("SCCs:", bx.strongly_connected_components(G))

    print("\n=== Dominators (CFG-style) ===")
    idoms = bx.immediate_dominators(G, "A")
    print("Immediate dominators:", idoms)
    df = bx.dominance_frontiers(G, "A")
    print("Dominance frontiers:", df)

    print("\n=== Reverse & Subgraph ===")
    R = G.reverse()
    print("Reversed edges:", R.edges())
    SG = G.subgraph(["A", "B", "C"])
    print("Subgraph edges (A,B,C):", SG.edges())

    print("\n=== Attribute access ===")
    print("Node attributes map:", G.nodes_attrs)
    print("Edge attributes map:", G.edges_attrs)

if __name__ == "__main__":
    main()
