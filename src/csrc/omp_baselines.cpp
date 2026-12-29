#include <torch/extension.h>
#include <omp.h>
#include <vector>
#include <queue>
#include <cmath>
#include <algorithm>
#include <numeric>
#include <cstdint>

// ============================================================================
// High-Performance C++17 / 48-Thread OpenMP Baselines:
// 1) CPU / Hybrid Batched Goemans-Williamson Primal-Dual PCST + Tree-DP Pruning
// 2) CPU / Hybrid Batched Andersen-Chung-Lang Forward-Push PPR
// ============================================================================

struct EdgeItem {
    int u, v;
    float cost;
};

static std::pair<std::vector<int>, std::vector<int>> solve_single_gw_pcst_cpu(
    int num_nodes,
    const int32_t* eu,
    const int32_t* ev,
    const float* ecost,
    int num_edges,
    const float* prizes
) {
    // Remap only nodes appearing in active subgraph or with positive prize if sparse,
    // here runs on full or localized graph directly for baseline benchmarking.
    std::vector<int> parent(num_nodes);
    std::iota(parent.begin(), parent.end(), 0);
    auto find_root = [&](int x) {
        while (parent[x] != x) {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        return x;
    };

    std::vector<float> rem_cap(num_nodes, 0.0f);
    std::vector<float> acc_r(num_nodes, 0.0f);
    std::vector<uint8_t> active(num_nodes, 0);
    int num_active = 0;
    for (int i = 0; i < num_nodes; ++i) {
        if (prizes[i] > 0.0f) {
            rem_cap[i] = prizes[i];
            active[i] = 1;
            num_active++;
        }
    }
    if (num_active == 0) return {{}, {}};
    if (num_active == 1) {
        for (int i = 0; i < num_nodes; ++i) {
            if (prizes[i] > 0.0f) return {{i}, {}};
        }
    }

    std::vector<int> forest_edges;
    while (num_active > 0) {
        float best_tight_dt = 1e30f;
        int best_comp = -1;
        for (int i = 0; i < num_nodes; ++i) {
            if (parent[i] == i && active[i]) {
                if (rem_cap[i] < best_tight_dt) {
                    best_tight_dt = rem_cap[i];
                    best_comp = i;
                }
            }
        }
        if (best_comp < 0) break;

        float best_edge_dt = 1e30f;
        int best_e = -1;
        for (int e = 0; e < num_edges; ++e) {
            int u = eu[e], v = ev[e];
            int cu = find_root(u), cv = find_root(v);
            if (cu == cv) continue;
            int act_sum = (int)active[cu] + (int)active[cv];
            if (act_sum == 0) continue;
            float dt = (ecost[e] - acc_r[u] - acc_r[v]) / (float)act_sum;
            if (dt < best_edge_dt) {
                best_edge_dt = dt;
                best_e = e;
            }
        }

        float dt = std::max(0.0f, std::min(best_tight_dt, best_edge_dt));
        for (int i = 0; i < num_nodes; ++i) {
            int r = find_root(i);
            if (active[r]) acc_r[i] += dt;
        }
        for (int i = 0; i < num_nodes; ++i) {
            if (parent[i] == i && active[i]) {
                rem_cap[i] = std::max(0.0f, rem_cap[i] - dt);
            }
        }

        if (best_e >= 0 && best_edge_dt <= best_tight_dt + 1e-7f) {
            int cu = find_root(eu[best_e]);
            int cv = find_root(ev[best_e]);
            if (cu != cv) {
                forest_edges.push_back(best_e);
                parent[cv] = cu;
                rem_cap[cu] += rem_cap[cv];
                int prev_act = (int)active[cu] + (int)active[cv];
                active[cu] = (rem_cap[cu] > 1e-7f) ? 1 : 0;
                active[cv] = 0;
                num_active += (int)active[cu] - prev_act;
            }
        } else {
            active[best_comp] = 0;
            rem_cap[best_comp] = 0.0f;
            num_active--;
        }
    }

    // Exact Optimal Subtree DP on GW Forest F
    std::vector<std::vector<std::pair<int, int>>> adj(num_nodes);
    std::vector<uint8_t> in_forest(num_nodes, 0);
    for (int idx : forest_edges) {
        int u = eu[idx], v = ev[idx];
        adj[u].push_back({v, idx});
        adj[v].push_back({u, idx});
        in_forest[u] = 1;
        in_forest[v] = 1;
    }

    float best_global_val = -1.0f;
    int best_single_node = -1;
    for (int i = 0; i < num_nodes; ++i) {
        if (prizes[i] > best_global_val) {
            best_global_val = prizes[i];
            best_single_node = i;
        }
    }

    std::vector<uint8_t> vis(num_nodes, 0);
    std::vector<int> best_nodes;
    std::vector<int> best_edges;
    if (best_single_node >= 0 && best_global_val > 0.0f) {
        best_nodes = {best_single_node};
    }

    std::vector<int> par_node(num_nodes, -1);
    std::vector<int> par_edge(num_nodes, -1);
    std::vector<float> dp(num_nodes, 0.0f);

    for (int s = 0; s < num_nodes; ++s) {
        if (!in_forest[s] || vis[s]) continue;
        std::vector<int> order;
        order.push_back(s);
        vis[s] = 1;
        par_node[s] = -1;
        for (size_t qi = 0; qi < order.size(); ++qi) {
            int u = order[qi];
            for (auto& nb : adj[u]) {
                int v = nb.first;
                if (!vis[v]) {
                    vis[v] = 1;
                    par_node[v] = u;
                    par_edge[v] = nb.second;
                    order.push_back(v);
                }
            }
        }
        // Bottom-up DP + find best root inside tree component
        int opt_r = s;
        float opt_val = -1e30f;
        for (int idx = (int)order.size() - 1; idx >= 0; --idx) {
            int u = order[idx];
            float val = prizes[u];
            for (auto& nb : adj[u]) {
                int v = nb.first;
                int eidx = nb.second;
                if (par_node[v] == u) {
                    float gain = dp[v] - ecost[eidx];
                    if (gain > 0.0f) val += gain;
                }
            }
            dp[u] = val;
            if (val > opt_val) {
                opt_val = val;
                opt_r = u;
            }
        }

        if (opt_val > best_global_val + 1e-6f) {
            best_global_val = opt_val;
            best_nodes.clear();
            best_edges.clear();
            // Collect positive-gain subtrees beneath opt_r
            std::vector<int> stk = {opt_r};
            while (!stk.empty()) {
                int u = stk.back();
                stk.pop_back();
                best_nodes.push_back(u);
                for (auto& nb : adj[u]) {
                    int v = nb.first;
                    int eidx = nb.second;
                    if (par_node[v] == u && (dp[v] - ecost[eidx] > 0.0f)) {
                        best_edges.push_back(eidx);
                        stk.push_back(v);
                    }
                }
            }
        }
    }
    return {best_nodes, best_edges};
}

// OpenMP Batched Forward-Push PPR (CPU baseline for HippoRAG-style retrieval)
torch::Tensor omp_batched_forward_push_ppr(
    torch::Tensor row_ptr,       // [N+1] int64 CPU
    torch::Tensor col_idx,       // [E] int32 CPU
    torch::Tensor seed_ids,      // [B, K] int32 CPU
    torch::Tensor seed_weights,  // [B, K] float32 CPU
    torch::Tensor seed_counts,   // [B] int32 CPU
    float alpha,
    float eps,
    int topk
) {
    int N = row_ptr.size(0) - 1;
    int B = seed_counts.size(0);
    int Kmax = seed_ids.size(1);

    const int64_t* rp = row_ptr.data_ptr<int64_t>();
    const int32_t* ci = col_idx.data_ptr<int32_t>();
    const int32_t* s_ids = seed_ids.data_ptr<int32_t>();
    const float* s_w = seed_weights.data_ptr<float>();
    const int32_t* s_cnt = seed_counts.data_ptr<int32_t>();

    auto out_topk = torch::full({B, topk}, -1, torch::TensorOptions().dtype(torch::kInt32));
    int32_t* out_ptr = out_topk.data_ptr<int32_t>();

    #pragma omp parallel
    {
        std::vector<float> p(N, 0.0f);
        std::vector<float> r(N, 0.0f);
        std::vector<uint8_t> in_q(N, 0);
        std::vector<int> touched_p;
        std::vector<int> touched_r;
        std::queue<int> q;

        #pragma omp for schedule(dynamic)
        for (int b = 0; b < B; ++b) {
            int cnt = s_cnt[b];
            float wsum = 0.0f;
            for (int k = 0; k < cnt; ++k) wsum += s_w[b * Kmax + k];
            if (wsum <= 0.0f) continue;

            for (int k = 0; k < cnt; ++k) {
                int u = s_ids[b * Kmax + k];
                float w = s_w[b * Kmax + k] / wsum;
                if (r[u] == 0.0f) touched_r.push_back(u);
                r[u] += w;
                int deg = (int)(rp[u + 1] - rp[u]);
                if (!in_q[u] && r[u] > eps * std::max(deg, 1)) {
                    in_q[u] = 1;
                    q.push(u);
                }
            }

            while (!q.empty()) {
                int u = q.front();
                q.pop();
                in_q[u] = 0;
                float ru = r[u];
                int deg = (int)(rp[u + 1] - rp[u]);
                if (ru <= eps * std::max(deg, 1)) continue;

                r[u] = 0.0f;
                if (p[u] == 0.0f) touched_p.push_back(u);
                p[u] += alpha * ru;
                if (deg == 0) continue;

                float inc = (1.0f - alpha) * ru / (float)deg;
                int64_t st = rp[u], en = rp[u + 1];
                for (int64_t e = st; e < en; ++e) {
                    int v = ci[e];
                    if (r[v] == 0.0f) touched_r.push_back(v);
                    r[v] += inc;
                    int dv = (int)(rp[v + 1] - rp[v]);
                    if (!in_q[v] && r[v] > eps * std::max(dv, 1)) {
                        in_q[v] = 1;
                        q.push(v);
                    }
                }
            }

            // Extract top-k from touched_p
            std::vector<std::pair<float, int>> cand;
            cand.reserve(touched_p.size());
            for (int u : touched_p) {
                if (p[u] > 0.0f) cand.push_back({p[u], u});
            }
            int take = std::min<int>(topk, (int)cand.size());
            if (take > 0) {
                std::partial_sort(cand.begin(), cand.begin() + take, cand.end(),
                    [](const auto& a, const auto& b) { return a.first > b.first; });
                for (int j = 0; j < take; ++j) {
                    out_ptr[b * topk + j] = cand[j].second;
                }
            }

            for (int u : touched_p) p[u] = 0.0f;
            for (int u : touched_r) { r[u] = 0.0f; in_q[u] = 0; }
            touched_p.clear();
            touched_r.clear();
        }
    }
    return out_topk;
}

std::vector<torch::Tensor> solve_compact_gw_pcst_cpu(
    int num_nodes,
    torch::Tensor eu,
    torch::Tensor ev,
    torch::Tensor ecost,
    torch::Tensor prizes
) {
    auto res = solve_single_gw_pcst_cpu(
        num_nodes,
        eu.data_ptr<int32_t>(),
        ev.data_ptr<int32_t>(),
        ecost.data_ptr<float>(),
        eu.size(0),
        prizes.data_ptr<float>()
    );
    auto opts = torch::TensorOptions().dtype(torch::kInt32);
    auto t_nodes = torch::empty({(int64_t)res.first.size()}, opts);
    auto t_edges = torch::empty({(int64_t)res.second.size()}, opts);
    if (!res.first.empty()) std::memcpy(t_nodes.data_ptr<int32_t>(), res.first.data(), res.first.size() * sizeof(int32_t));
    if (!res.second.empty()) std::memcpy(t_edges.data_ptr<int32_t>(), res.second.data(), res.second.size() * sizeof(int32_t));
    return {t_nodes, t_edges};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("omp_batched_forward_push_ppr", &omp_batched_forward_push_ppr, "48-thread OpenMP Forward-Push PPR");
    m.def("solve_compact_gw_pcst_cpu", &solve_compact_gw_pcst_cpu, "Compact GW-PCST + Exact Tree-DP");
}
