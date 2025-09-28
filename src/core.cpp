#include <nanobind/nanobind.h>
#include <nanobind/stl/vector.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/map.h>
#include <nanobind/stl/unordered_map.h>
#include <nanobind/stl/unordered_set.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/list.h>
#include <nanobind/ndarray.h>

#include <boost/graph/adjacency_list.hpp>
#include <boost/graph/filtered_graph.hpp>
#include <boost/graph/topological_sort.hpp>
#include <boost/graph/strong_components.hpp>

#include <unordered_map>
#include <unordered_set>
#include <vector>
#include <stdexcept>
#include <cstdint>
#include <algorithm>

namespace nb = nanobind;
using nb::arg;

using std::vector;
using std::pair;
using std::size_t;

struct NodeProps {
    nb::dict attrs;
    int id = -1;
    bool alive = true;
    size_t insert_idx = 0;
};

struct EdgeProps {
    nb::dict attrs;
    bool alive = true;
    size_t insert_idx = 0;
};

using Graph = boost::adjacency_list<
    boost::vecS,
    boost::vecS,
    boost::bidirectionalS,
    NodeProps,
    EdgeProps
>;

using V = boost::graph_traits<Graph>::vertex_descriptor;
using E = boost::graph_traits<Graph>::edge_descriptor;

static inline uint64_t key_uv(int u, int v){
    return (uint64_t(uint32_t(u)) << 32) | uint32_t(v);
}

struct FastDiGraph {
    Graph g;
    std::vector<V> v_by_id;
    std::unordered_map<uint64_t, E> edge_uv;
    std::unordered_set<int> dead_nodes;
    std::unordered_set<uint64_t> dead_edges;

    size_t node_counter = 0;
    size_t edge_counter = 0;

    int add_node(nb::dict attrs){
        V v = boost::add_vertex(g);
        int id = int(node_counter++);
        g[v].id = id;
        g[v].attrs = nb::dict(attrs);
        g[v].alive = true;
        g[v].insert_idx = id;
        if ((size_t)id >= v_by_id.size()) v_by_id.resize(id+1);
        v_by_id[id] = v;
        return id;
    }

    bool has_node(int id) const {
        if (id < 0 || (size_t)id >= v_by_id.size()) return false;
        V v = v_by_id[id];
        return g[v].alive;
    }

    void set_node_attrs(int id, nb::dict attrs){
        if (!has_node(id)) throw std::runtime_error("set_node_attrs: unknown node id");
        g[v_by_id[id]].attrs = nb::dict(attrs);
    }

    void remove_node(int id){
        if (!has_node(id)) return;
        V v = v_by_id[id];
        g[v].alive = false;
        dead_nodes.insert(id);
        auto oe = boost::out_edges(v, g);
        for (auto it = oe.first; it != oe.second; ++it){
            V tgt = boost::target(*it, g);
            uint64_t k = key_uv(id, g[tgt].id);
            dead_edges.insert(k);
            g[*it].alive = false;
            edge_uv.erase(k);
        }
        auto ie = boost::in_edges(v, g);
        for (auto it = ie.first; it != ie.second; ++it){
            V src = boost::source(*it, g);
            uint64_t k = key_uv(g[src].id, id);
            dead_edges.insert(k);
            g[*it].alive = false;
            edge_uv.erase(k);
        }
    }

    void clear(){
        g.clear();
        v_by_id.clear();
        edge_uv.clear();
        dead_nodes.clear();
        dead_edges.clear();
        node_counter = 0;
        edge_counter = 0;
    }

    void add_edge(int uid, int vid, nb::dict attrs){
        if (!has_node(uid) || !has_node(vid)) throw std::runtime_error("add_edge: unknown node id");
        uint64_t k = key_uv(uid, vid);
        auto it = edge_uv.find(k);
        if (it != edge_uv.end()){
            g[it->second].attrs = nb::dict(attrs);
            g[it->second].alive = true;
            dead_edges.erase(k);
            return;
        }
        V u = v_by_id[uid], v = v_by_id[vid];
        auto res = boost::add_edge(u, v, g);
        E e = res.first;
        g[e].attrs = nb::dict(attrs);
        g[e].alive = true;
        g[e].insert_idx = edge_counter++;
        edge_uv.emplace(k, e);
    }

    void add_edges_from(const vector<int>& U, const vector<int>& Vv, const vector<nb::dict>& Attrs){
        size_t n = U.size();
        if (Vv.size() != n || Attrs.size() != n) throw std::runtime_error("add_edges_from: length mismatch");
        for (size_t i = 0; i < n; ++i){
            add_edge(U[i], Vv[i], Attrs[i]);
        }
    }

    bool has_edge(int uid, int vid) const {
        uint64_t k = key_uv(uid, vid);
        if (edge_uv.find(k) == edge_uv.end()) return false;
        return dead_edges.find(k) == dead_edges.end();
    }

    void remove_edge(int uid, int vid){
        uint64_t k = key_uv(uid, vid);
        auto it = edge_uv.find(k);
        if (it == edge_uv.end()) return;
        g[it->second].alive = false;
        dead_edges.insert(k);
        edge_uv.erase(it);
    }

    struct VertexAlive {
        const FastDiGraph* self;
        bool operator()(const V& v) const {
            return self->g[v].alive;
        }
    };
    struct EdgeAlive {
        const FastDiGraph* self;
        bool operator()(const E& e) const {
            return self->g[e].alive && self->g[boost::source(e, self->g)].alive && self->g[boost::target(e, self->g)].alive;
        }
    };

    using FGraph = boost::filtered_graph<Graph, EdgeAlive, VertexAlive>;

    FGraph filtered() const {
        return FGraph(g, EdgeAlive{this}, VertexAlive{this});
    }

    vector<int> nodes() const {
        vector<int> out;
        for (auto vp = boost::vertices(g); vp.first != vp.second; ++vp.first){
            V v = *vp.first;
            if (g[v].alive) out.push_back(g[v].id);
        }
        std::sort(out.begin(), out.end());
        return out;
    }

    vector<pair<int,int>> edges() const {
        vector<pair<int,int>> out;
        for (auto ep = boost::edges(g); ep.first != ep.second; ++ep.first){
            E e = *ep.first;
            if (!g[e].alive) continue;
            V u = boost::source(e, g), v = boost::target(e, g);
            out.emplace_back(g[u].id, g[v].id);
        }
        return out;
    }

    vector<pair<int,int>> out_edges(int uid) const {
        vector<pair<int,int>> out;
        if (!has_node(uid)) return out;
        V u = v_by_id[uid];
        for (auto p = boost::out_edges(u, g); p.first != p.second; ++p.first){
            E e = *p.first;
            if (!g[e].alive) continue;
            V v = boost::target(e, g);
            if (g[v].alive) out.emplace_back(uid, g[v].id);
        }
        return out;
    }

    vector<pair<int,int>> in_edges(int vid) const {
        vector<pair<int,int>> out;
        if (!has_node(vid)) return out;
        V v = v_by_id[vid];
        for (auto p = boost::in_edges(v, g); p.first != p.second; ++p.first){
            E e = *p.first;
            if (!g[e].alive) continue;
            V u = boost::source(e, g);
            if (g[u].alive) out.emplace_back(g[u].id, vid);
        }
        return out;
    }

    vector<pair<int,int>> out_edges_from(const vector<int>& uids) const {
        vector<pair<int,int>> out;
        for (int uid : uids){
            auto sub = out_edges(uid);
            out.insert(out.end(), sub.begin(), sub.end());
        }
        return out;
    }

    vector<pair<int,int>> all_out_edges() const {
        vector<pair<int,int>> out;
        for (int uid : nodes()){
            auto sub = out_edges(uid);
            out.insert(out.end(), sub.begin(), sub.end());
        }
        return out;
    }

    vector<pair<int,int>> all_in_edges() const {
        vector<pair<int,int>> out;
        for (int vid : nodes()){
            auto sub = in_edges(vid);
            out.insert(out.end(), sub.begin(), sub.end());
        }
        return out;
    }

    vector<int> predecessors(int vid) const {
        vector<int> out;
        if (!has_node(vid)) return out;
        V v = v_by_id[vid];
        for (auto p = boost::in_edges(v, g); p.first != p.second; ++p.first){
            E e = *p.first;
            if (!g[e].alive) continue;
            V u = boost::source(e, g);
            if (g[u].alive) out.push_back(g[u].id);
        }
        return out;
    }

    vector<int> successors(int uid) const {
        vector<int> out;
        if (!has_node(uid)) return out;
        V u = v_by_id[uid];
        for (auto p = boost::out_edges(u, g); p.first != p.second; ++p.first){
            E e = *p.first;
            if (!g[e].alive) continue;
            V v = boost::target(e, g);
            if (g[v].alive) out.push_back(g[v].id);
        }
        return out;
    }

    int number_of_nodes() const {
        int c = 0;
        for (auto id : nodes()) (void)id, ++c;
        return c;
    }

    int number_of_edges() const {
        int c = 0;
        for (auto ep = boost::edges(g); ep.first != ep.second; ++ep.first){
            if (g[*ep.first].alive){
                V u = boost::source(*ep.first, g), v = boost::target(*ep.first, g);
                if (g[u].alive && g[v].alive) ++c;
            }
        }
        return c;
    }

    int in_degree_one(int vid) const {
        int c = 0;
        if (!has_node(vid)) return 0;
        V v = v_by_id[vid];
        for (auto p = boost::in_edges(v, g); p.first != p.second; ++p.first){
            E e = *p.first;
            if (!g[e].alive) continue;
            if (g[boost::source(e, g)].alive) ++c;
        }
        return c;
    }
    int out_degree_one(int uid) const {
        int c = 0;
        if (!has_node(uid)) return 0;
        V u = v_by_id[uid];
        for (auto p = boost::out_edges(u, g); p.first != p.second; ++p.first){
            E e = *p.first;
            if (!g[e].alive) continue;
            if (g[boost::target(e, g)].alive) ++c;
        }
        return c;
    }
    vector<pair<int,int>> all_in_degree() const {
        vector<pair<int,int>> res;
        for (int id : nodes())
            res.emplace_back(id, in_degree_one(id));
        return res;
    }
    vector<pair<int,int>> all_out_degree() const {
        vector<pair<int,int>> res;
        for (int id : nodes())
            res.emplace_back(id, out_degree_one(id));
        return res;
    }
};

static vector<int> topological_sort_cpp(const FastDiGraph& G){
    auto FG = G.filtered();
    vector<V> order;
    try {
        boost::topological_sort(FG, std::back_inserter(order));
    } catch (const std::exception&){
        return {};
    }
    vector<int> ids;
    ids.reserve(order.size());
    for (auto it = order.rbegin(); it != order.rend(); ++it){
        ids.push_back(G.g[*it].id);
    }
    return ids;
}

static bool is_dag_cpp(const FastDiGraph& G){
    auto order = topological_sort_cpp(G);
    return !order.empty() || G.number_of_nodes() == 0;
}

static vector<vector<int>> scc_cpp(const FastDiGraph& G){
    auto FG = G.filtered();
    std::vector<V> verts;
    for (auto vp = boost::vertices(G.g); vp.first != vp.second; ++vp.first){
        V v = *vp.first;
        if (G.g[v].alive) verts.push_back(v);
    }
    Graph temp;
    std::unordered_map<int, V> id_to_v2;
    for (auto v : verts){
        V v2 = boost::add_vertex(temp);
        temp[v2].id = G.g[v].id;
        temp[v2].alive = true;
        id_to_v2[temp[v2].id] = v2;
    }
    for (auto e = boost::edges(G.g); e.first != e.second; ++e.first){
        if (!G.g[*e.first].alive) continue;
        V u = boost::source(*e.first, G.g), v = boost::target(*e.first, G.g);
        if (!G.g[u].alive || !G.g[v].alive) continue;
        boost::add_edge(id_to_v2[G.g[u].id], id_to_v2[G.g[v].id], temp);
    }
    std::vector<int> comp_of(boost::num_vertices(temp), -1);
    int num = boost::strong_components(temp,
        boost::make_iterator_property_map(comp_of.begin(), get(boost::vertex_index, temp)));

    vector<vector<int>> comps(num);
    int idxv = 0;
    for (auto vp = boost::vertices(temp); vp.first != vp.second; ++vp.first, ++idxv){
        V v = *vp.first;
        int cid = comp_of[idxv];
        int id = temp[v].id;
        if (cid >= 0) comps[cid].push_back(id);
    }
    return comps;
}

// Dominators (Cooper-Harvey-Kennedy style)
static void dfs_postorder_ids(const FastDiGraph& G, int start, std::vector<int>& order, std::unordered_set<int>& seen){
    if (!G.has_node(start) || seen.count(start)) return;
    seen.insert(start);
    for (int v : G.successors(start)){
        dfs_postorder_ids(G, v, order, seen);
    }
    order.push_back(start);
}

static std::unordered_map<int,int> immediate_dominators_cpp(const FastDiGraph& G, int start){
    std::vector<int> post;
    std::unordered_set<int> seen;
    dfs_postorder_ids(G, start, post, seen);
    if (post.empty()){
        throw std::runtime_error("start not reachable or graph empty");
    }
    std::vector<int> rpo = post;
    std::reverse(rpo.begin(), rpo.end());
    std::unordered_map<int,int> rpo_index;
    for (size_t i=0;i<rpo.size();++i) rpo_index[rpo[i]] = int(i);

    std::unordered_map<int,int> idom;
    idom[start] = start;

    bool changed = true;
    int safety = 0;
    while (changed && safety++ < 100000){
        changed = false;
        for (size_t i=1;i<rpo.size();++i){
            int b = rpo[i];
            std::vector<int> preds = G.predecessors(b);
            int new_idom = -1;
            for (int p : preds){
                if (!seen.count(p)) continue;
                if (idom.find(p) != idom.end()){
                    new_idom = p; break;
                }
            }
            if (new_idom == -1) continue;
            for (int p : preds){
                if (idom.find(p) == idom.end() || p == new_idom) continue;
                int finger1 = p, finger2 = new_idom;
                while (finger1 != finger2){
                    while (rpo_index[finger1] > rpo_index[finger2]) finger1 = idom[finger1];
                    while (rpo_index[finger2] > rpo_index[finger1]) finger2 = idom[finger2];
                }
                new_idom = finger1;
            }
            if (idom.find(b) == idom.end() || idom[b] != new_idom){
                idom[b] = new_idom;
                changed = true;
            }
        }
    }
    return idom;
}

static std::unordered_map<int, vector<int>> dominance_frontiers_cpp(const FastDiGraph& G, int start){
    auto idom = immediate_dominators_cpp(G, start);
    std::unordered_map<int, vector<int>> DF;
    for (auto& kv : idom) DF[kv.first] = {};
    for (auto& kv : idom){
        int b = kv.first;
        auto preds = G.predecessors(b);
        if (preds.size() <= 1) continue;
        for (int p : preds){
            if (idom.find(p) == idom.end()) continue;
            int runner = p;
            while (runner != idom[b]){
                auto& vec = DF[runner];
                if (std::find(vec.begin(), vec.end(), b) == vec.end()) vec.push_back(b);
                runner = idom[runner];
            }
        }
    }
    return DF;
}

NB_MODULE(_core, m) {
    nb::class_<FastDiGraph>(m, "FastDiGraph")
        .def(nb::init<>())
        .def("add_node", &FastDiGraph::add_node, arg("attrs"))
        .def("set_node_attrs", &FastDiGraph::set_node_attrs, arg("id"), arg("attrs"))
        .def("remove_node", &FastDiGraph::remove_node, arg("id"))
        .def("clear", &FastDiGraph::clear)
        .def("add_edge", &FastDiGraph::add_edge, arg("u_id"), arg("v_id"), arg("attrs"))
        .def("add_edges_from", &FastDiGraph::add_edges_from, arg("u_ids"), arg("v_ids"), arg("attrs_list"))
        .def("remove_edge", &FastDiGraph::remove_edge, arg("u_id"), arg("v_id"))
        .def("has_node", &FastDiGraph::has_node, arg("id"))
        .def("has_edge", &FastDiGraph::has_edge, arg("u_id"), arg("v_id"))
        .def("nodes", &FastDiGraph::nodes)
        .def("edges", &FastDiGraph::edges)
        .def("out_edges", &FastDiGraph::out_edges, arg("id"))
        .def("in_edges", &FastDiGraph::in_edges, arg("id"))
        .def("out_edges_from", &FastDiGraph::out_edges_from, arg("ids"))
        .def("all_out_edges", &FastDiGraph::all_out_edges)
        .def("all_in_edges", &FastDiGraph::all_in_edges)
        .def("predecessors", &FastDiGraph::predecessors, arg("id"))
        .def("successors", &FastDiGraph::successors, arg("id"))
        .def("number_of_nodes", &FastDiGraph::number_of_nodes)
        .def("number_of_edges", &FastDiGraph::number_of_edges)
        .def("in_degree", &FastDiGraph::in_degree_one, arg("id"))
        .def("out_degree", &FastDiGraph::out_degree_one, arg("id"))
        .def("all_in_degree", &FastDiGraph::all_in_degree)
        .def("all_out_degree", &FastDiGraph::all_out_degree)
        ;

    m.def("topological_sort", &topological_sort_cpp, arg("G"));
    m.def("is_directed_acyclic_graph", &is_dag_cpp, arg("G"));
    m.def("strongly_connected_components", &scc_cpp, arg("G"));
    m.def("immediate_dominators", &immediate_dominators_cpp, arg("G"), arg("start"));
    m.def("dominance_frontiers", &dominance_frontiers_cpp, arg("G"), arg("start"));
}
