# boostx

A fast, C++ Boost.Graph–backed directed graph with a NetworkX-like API, exposed to Python via **nanobind**.

This is a pragmatic drop-in for the subset of NetworkX used by DaCe.

## Build

```bash
sudo apt update
sudo apt install -y python3-dev libboost-graph-dev
pip install -U pip build setuptools wheel
pip install -U nanobind scikit-build-core
pip install -e .
```

## Quick start

```python
import boostx as bx

G = bx.DiGraph()
G.add_nodes_from([1,2,3])
G.add_edge(1,2, weight=3)
G.add_edge(2,3)

print(G.nodes())
print(G.edges(data=True))
print(bx.topological_sort(G))
```
