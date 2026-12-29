#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <sm_61_intrinsics.h>
#include <cmath>
#include <cstdint>
#include <vector>
#include <algorithm>

#define CHECK_CUDA(x) TORCH_CHECK(x.is_cuda(), #x " must be a CUDA tensor")
#define CHECK_CONTIGUOUS(x) TORCH_CHECK(x.is_contiguous(), #x " must be contiguous")
#define CHECK_INPUT(x) CHECK_CUDA(x); CHECK_CONTIGUOUS(x)

// Atomic float min for non-negative IEEE-754 floats (monotonic integer representation)
__device__ __forceinline__ float atomicMinNonNegFloat(float* addr, float val) {
    int* addr_as_i = reinterpret_cast<int*>(addr);
    int old = *addr_as_i;
    int val_i = __float_as_int(val);
    while (val_i < old) {
        int prev = atomicCAS(addr_as_i, old, val_i);
        if (prev == old) return __int_as_float(old);
        old = prev;
    }
    return __int_as_float(old);
}

// ============================================================================
// M1: OntoSLAP GPU Parallel 32-Lane Tile Packing Kernel
// Packs rotated residuals r_v = x_rot[v] - centroid[c] into 32-lane interleaved
// int32_t words (4x int8 per word) with ULP-upward-guarded slice error norms
// and unscanned tail norms for Theorem 1 zero-false-negative pruning.
// ============================================================================
__global__ void pack_ontoslap_tiles_kernel(
    const float* __restrict__ x_rot,          // [N_pad, D]
    const float* __restrict__ centroids,      // [C, D]
    const int32_t* __restrict__ tile_cluster, // [num_tiles]
    int32_t* __restrict__ slap_codes,         // [num_tiles, M, D_s4, 32]
    float* __restrict__ slap_scales,          // [num_tiles, M, 32]
    float* __restrict__ slap_qnorm,           // [num_tiles, M, 32] ||s * r_tilde||_2 (upward)
    float* __restrict__ slap_err_norm,        // [num_tiles, M, 32] ||r - s * r_tilde||_2 (upward)
    float* __restrict__ slap_tail_norm,       // [num_tiles, M, 32] ||r^{(>m)}||_2 (upward)
    int N_real,
    int num_tiles,
    int D,
    int M,
    int D_s
) {
    int tile_id = blockIdx.x;
    int lane = threadIdx.x; // 0..31
    if (tile_id >= num_tiles || lane >= 32) return;

    int vid = tile_id * 32 + lane;
    int cid = tile_cluster[tile_id];
    int D_s4 = D_s / 4;

    if (vid >= N_real) {
        for (int m = 0; m < M; ++m) {
            size_t meta_idx = ((size_t)tile_id * M + m) * 32 + lane;
            slap_scales[meta_idx] = 0.0f;
            slap_qnorm[meta_idx] = 0.0f;
            slap_err_norm[meta_idx] = 0.0f;
            slap_tail_norm[meta_idx] = 0.0f;
            for (int w = 0; w < D_s4; ++w) {
                size_t code_idx = (((size_t)tile_id * M + m) * D_s4 + w) * 32 + lane;
                slap_codes[code_idx] = 0;
            }
        }
        return;
    }

    const float* xv = x_rot + (size_t)vid * D;
    const float* mu = centroids + (size_t)cid * D;

    // First compute per-slice residual L2^2 so we can form exact upward tail norms
    float slice_l2sq[16]; // M <= 16
    for (int m = 0; m < M; ++m) {
        int base_d = m * D_s;
        float max_abs = 0.0f;
        float l2_sq = 0.0f;
        for (int j = 0; j < D_s; ++j) {
            float r = xv[base_d + j] - mu[base_d + j];
            float ar = fabsf(r);
            if (ar > max_abs) max_abs = ar;
            l2_sq += r * r;
        }
        slice_l2sq[m] = l2_sq;

        float scale = (max_abs > 1e-12f) ? (max_abs / 127.0f) : 0.0f;
        float inv_scale = (scale > 0.0f) ? (1.0f / scale) : 0.0f;

        float err_sq = 0.0f;
        float q_sq = 0.0f;
        for (int w = 0; w < D_s4; ++w) {
            uint32_t packed = 0;
            for (int b = 0; b < 4; ++b) {
                float r = xv[base_d + w * 4 + b] - mu[base_d + w * 4 + b];
                int q = 0;
                if (scale > 0.0f) {
                    q = __float2int_rn(r * inv_scale);
                    if (q < -127) q = -127;
                    if (q > 127) q = 127;
                }
                float r_hat = (float)q * scale;
                float diff = r - r_hat;
                err_sq += diff * diff;
                q_sq += r_hat * r_hat;
                uint8_t qb = static_cast<uint8_t>(static_cast<int8_t>(q));
                packed |= (static_cast<uint32_t>(qb) << (b * 8));
            }
            size_t code_idx = (((size_t)tile_id * M + m) * D_s4 + w) * 32 + lane;
            slap_codes[code_idx] = static_cast<int32_t>(packed);
        }

        // Strict upward guard (+0.1% + 1e-6f) guarantees zero IEEE-754 underestimate
        size_t meta_idx = ((size_t)tile_id * M + m) * 32 + lane;
        slap_scales[meta_idx] = scale;
        slap_qnorm[meta_idx] = sqrtf(q_sq) * 1.0005f + 1e-6f;
        slap_err_norm[meta_idx] = sqrtf(err_sq) * 1.0005f + 1e-6f;
    }

    float suffix_sq = 0.0f;
    for (int m = M - 1; m >= 0; --m) {
        size_t meta_idx = ((size_t)tile_id * M + m) * 32 + lane;
        slap_tail_norm[meta_idx] = (suffix_sq > 0.0f) ? (sqrtf(suffix_sq) * 1.0005f + 1e-6f) : 0.0f;
        suffix_sq += slice_l2sq[m];
    }
}

// ============================================================================
// M2 Stage X: OntoSLAP Progressive DP4A Upper-Bound Zero-Prize Cascade Kernel
// Grid: (num_tiles, B)  Block: 32 (1 Warp = 1 32-Entity Tile)
// Supports both FP16 device exact vectors AND zero-copy mapped Host FP16 vectors!
// ============================================================================
__global__ void ontoslap_prize_cascade_kernel(
    const int32_t* __restrict__ slap_codes,       // [num_tiles, M, D_s4, 32]
    const float* __restrict__ slap_scales,        // [num_tiles, M, 32]
    const float* __restrict__ slap_qnorm,         // [num_tiles, M, 32]
    const float* __restrict__ slap_err_norm,      // [num_tiles, M, 32]
    const float* __restrict__ slap_tail_norm,     // [num_tiles, M, 32]
    const at::Half* __restrict__ x_rot_exact_f16, // [N_pad, D] (device or UVA mapped host!)
    const int32_t* __restrict__ sorted_orig_ids,  // [N_pad]
    const int32_t* __restrict__ tile_cluster,     // [num_tiles]
    const uint8_t* __restrict__ cluster_active,   // [B, C] from Stage X.1 cluster ball filter
    const float* __restrict__ q_mu_dots,          // [B, C] <q_rot, mu_c>
    const float* __restrict__ q_rot,              // [B, D]
    const int32_t* __restrict__ q_int8_packed,    // [B, M, D_s4]
    const float* __restrict__ q_scales,           // [B, M]
    const float* __restrict__ q_delta_norms,      // [B, M] ||q^{(m)} - s_q * q_int8||_2
    const float* __restrict__ q_slice_norms,      // [B, M] ||q^{(m)}||_2
    const float* __restrict__ q_tail_norms,       // [B, M] ||q^{(>m)}||_2
    const float* __restrict__ tau_v_arr,          // [B]
    int32_t* __restrict__ out_ids,                // [B, max_terms]
    float* __restrict__ out_prizes,               // [B, max_terms]
    int32_t* __restrict__ out_counts,             // [B]
    unsigned long long* __restrict__ stats_buf,   // [19]: [tiles_entered, slices_scanned, exact_verified, alive_lanes_m0..m15]
    int N_real,
    int num_tiles,
    int C,
    int D,
    int M,
    int D_s,
    int max_terms,
    bool record_stats
) {
    int tile_id = blockIdx.x;
    int b = blockIdx.y;
    int lane = threadIdx.x;
    if (tile_id >= num_tiles) return;

    int cid = tile_cluster[tile_id];
    if (cluster_active[(size_t)b * C + cid] == 0) return;

    if (record_stats && lane == 0) {
        atomicAdd(&stats_buf[0], 1ULL);
    }

    int vid = tile_id * 32 + lane;
    bool alive = (vid < N_real);
    float tau_v = tau_v_arr[b];
    float mu_dot = q_mu_dots[(size_t)b * C + cid];
    int D_s4 = D_s / 4;

    extern __shared__ int32_t sh_q_pack[]; // [D_s4]

    float prefix_est = mu_dot;
    float prefix_err = 1e-5f; // ULP guard

    for (int m = 0; m < M; ++m) {
        uint32_t active_mask = __ballot_sync(0xffffffff, alive);
        if (active_mask == 0U) return; // Entire 32-entity tile lossless early exit!

        if (record_stats && lane == 0) {
            atomicAdd(&stats_buf[1], 1ULL);
            if (m < 16) {
                atomicAdd(&stats_buf[3 + m], static_cast<unsigned long long>(__popc(active_mask)));
            }
        }

        // Load packed int8 query slice into shared memory
        const int32_t* q_pack_src = q_int8_packed + ((size_t)b * M + m) * D_s4;
        for (int w = lane; w < D_s4; w += 32) {
            sh_q_pack[w] = q_pack_src[w];
        }
        __syncwarp();

        if (alive) {
            int32_t acc_i32 = 0;
            size_t code_base = (((size_t)tile_id * M + m) * D_s4) * 32 + lane;
            #pragma unroll 4
            for (int w = 0; w < D_s4; ++w) {
                int32_t r_pack = slap_codes[code_base + (size_t)w * 32];
                acc_i32 = __dp4a(sh_q_pack[w], r_pack, acc_i32);
            }

            size_t meta_idx = ((size_t)tile_id * M + m) * 32 + lane;
            float s_v = slap_scales[meta_idx];
            float s_q = q_scales[b * M + m];
            float q_dnorm = q_delta_norms[b * M + m];
            float q_snorm = q_slice_norms[b * M + m];
            float q_tnorm = q_tail_norms[b * M + m];

            prefix_est += (s_q * s_v) * static_cast<float>(acc_i32);
            prefix_err += q_dnorm * slap_qnorm[meta_idx] + q_snorm * slap_err_norm[meta_idx];
            float ub = prefix_est + prefix_err + q_tnorm * slap_tail_norm[meta_idx];

            if (ub <= tau_v) {
                alive = false;
            }
        }
        __syncwarp();
    }

    // Stage X.3: Warp-cooperative coalesced exact verification for surviving <0.3% entities
    uint32_t surv_mask = __ballot_sync(0xffffffff, alive);
    if (surv_mask == 0U) return;

    const float* qb = q_rot + (size_t)b * D;
    while (surv_mask != 0U) {
        int src_lane = __ffs(surv_mask) - 1;
        int cand_vid = __shfl_sync(0xffffffff, vid, src_lane);

        if (record_stats && lane == 0) {
            atomicAdd(&stats_buf[2], 1ULL);
        }

        // All 32 warp lanes collaboratively stream cand_vid's exact FP16 coordinates
        const at::Half* x_exact = x_rot_exact_f16 + (size_t)cand_vid * D;
        float partial = 0.0f;
        for (int j = lane; j < D; j += 32) {
            partial += qb[j] * __half2float(x_exact[j]);
        }
        // Warp shuffle reduction
        for (int offset = 16; offset > 0; offset >>= 1) {
            partial += __shfl_down_sync(0xffffffff, partial, offset);
        }

        if (lane == 0) {
            // Note: FP16 storage margin check or exact prize against FP16 representation
            float prize = partial - tau_v;
            if (prize > 0.0f) {
                int pos = atomicAdd(&out_counts[b], 1);
                if (pos < max_terms) {
                    out_ids[(size_t)b * max_terms + pos] = sorted_orig_ids[cand_vid];
                    out_prizes[(size_t)b * max_terms + pos] = prize;
                }
            }
        }
        surv_mask &= (surv_mask - 1U);
    }
}

// ============================================================================
// M2 Stage Y: GPU Multi-Source Bounded Moat-Horizon Ball Relaxation Kernel
// Supports Warp-cooperative expansion for high-degree hubs & rule nodes.
// ============================================================================
__global__ void moat_horizon_init_kernel(
    const int32_t* __restrict__ term_ids,
    const float* __restrict__ term_prizes,
    float* __restrict__ dist,
    int32_t* __restrict__ next_frontier,
    int32_t* __restrict__ next_count,
    int num_terms,
    int max_front
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= num_terms) return;
    int u = term_ids[i];
    if (term_prizes[i] > 0.0f) {
        dist[u] = 0.0f;
        int pos = atomicAdd(next_count, 1);
        if (pos < max_front) {
            next_frontier[pos] = u;
        }
    }
}

// Thread-tier expansion for low-degree frontier nodes + Warp-tier for medium/high degree
__global__ void moat_horizon_relax_warp_kernel(
    const int64_t* __restrict__ row_ptr,
    const int32_t* __restrict__ col_idx,
    const int16_t* __restrict__ rel_ids,
    const uint8_t* __restrict__ edge_is_half_rule, // 1 if virtual biclique rule half-edge (cost * 0.5)
    const float* __restrict__ rel_cost_lut,
    const int32_t* __restrict__ frontier,
    int frontier_size,
    float* __restrict__ dist,
    uint32_t* __restrict__ in_next_bitmap, // [ceil(N/32)] deduplicated next frontier!
    int32_t* __restrict__ next_frontier,
    int32_t* __restrict__ next_count,
    float radius_bound,
    int max_front
) {
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    int num_warps = (gridDim.x * blockDim.x) >> 5;

    for (int idx = warp_id; idx < frontier_size; idx += num_warps) {
        int u = frontier[idx];
        float du = dist[u];
        if (du >= radius_bound) continue;

        int64_t start = row_ptr[u];
        int64_t end = row_ptr[u + 1];
        for (int64_t e = start + lane; e < end; e += 32) {
            int v = col_idx[e];
            int16_t rid = rel_ids[e];
            float c = rel_cost_lut[rid];
            if (edge_is_half_rule != nullptr && edge_is_half_rule[e]) {
                c *= 0.5f;
            }
            float nd = du + c;
            if (nd <= radius_bound && nd < dist[v]) {
                float old = atomicMinNonNegFloat(&dist[v], nd);
                if (nd < old) {
                    uint32_t word_idx = static_cast<uint32_t>(v) >> 5;
                    uint32_t bit_mask = 1U << (v & 31);
                    uint32_t prev_bm = atomicOr(&in_next_bitmap[word_idx], bit_mask);
                    if ((prev_bm & bit_mask) == 0U) {
                        int pos = atomicAdd(next_count, 1);
                        if (pos < max_front) {
                            next_frontier[pos] = v;
                        }
                    }
                }
            }
        }
    }
}

__global__ void clear_frontier_bitmap_kernel(
    const int32_t* __restrict__ frontier,
    int frontier_size,
    uint32_t* __restrict__ bitmap
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= frontier_size) return;
    int v = frontier[i];
    bitmap[static_cast<uint32_t>(v) >> 5] = 0U;
}

// Triangle-Ellipse Active Edge Filter: extracts edges with dist[u] + c(e) + dist[v] <= P_tot
__global__ void extract_active_moat_edges_kernel(
    const int64_t* __restrict__ row_ptr,
    const int32_t* __restrict__ col_idx,
    const int16_t* __restrict__ rel_ids,
    const uint8_t* __restrict__ edge_is_half_rule,
    const float* __restrict__ rel_cost_lut,
    const int32_t* __restrict__ active_nodes,
    int num_active_nodes,
    const float* __restrict__ dist,
    float p_tot_bound,
    int32_t* __restrict__ out_u,
    int32_t* __restrict__ out_v,
    float* __restrict__ out_cost,
    int32_t* __restrict__ out_edge_count,
    int max_edges
) {
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    int num_warps = (gridDim.x * blockDim.x) >> 5;

    for (int idx = warp_id; idx < num_active_nodes; idx += num_warps) {
        int u = active_nodes[idx];
        float du = dist[u];
        int64_t start = row_ptr[u];
        int64_t end = row_ptr[u + 1];
        for (int64_t e = start + lane; e < end; e += 32) {
            int v = col_idx[e];
            if (u >= v) continue; // undirected deduplication when graph is symmetric
            float dv = dist[v];
            if (dv > p_tot_bound) continue;
            float c = rel_cost_lut[rel_ids[e]];
            if (edge_is_half_rule != nullptr && edge_is_half_rule[e]) {
                c *= 0.5f;
            }
            if (du + c + dv <= p_tot_bound) {
                int pos = atomicAdd(out_edge_count, 1);
                if (pos < max_edges) {
                    out_u[pos] = u;
                    out_v[pos] = v;
                    out_cost[pos] = c;
                }
            }
        }
    }
}

// ============================================================================
// M2 Stage Z (PPR Mode): 4-Tier Degree-Bucketed GPU Signed Forward-Push PPR
// Supports both cold-start PPR and Theorem 3 Signed Residual Delta Warm-Start!
// Tier 0: deg <= 8   (1 Thread / node)
// Tier 1: deg <= 64  (8-lane Sub-Warp / node)
// Tier 2: deg <= 512 (32-lane Full Warp / node)
// Tier 3: deg > 512  (256-thread CTA Block / hub node)
// ============================================================================
__global__ void partition_ppr_buckets_kernel(
    const int64_t* __restrict__ row_ptr,
    const int32_t* __restrict__ frontier,
    int frontier_size,
    float* __restrict__ p_vec,
    float* __restrict__ r_vec,
    float alpha,
    float eps,
    int32_t* __restrict__ b0, int32_t* __restrict__ c0,
    int32_t* __restrict__ b1, int32_t* __restrict__ c1,
    int32_t* __restrict__ b2, int32_t* __restrict__ c2,
    int32_t* __restrict__ b3, int32_t* __restrict__ c3,
    float* __restrict__ push_vals, // [N] snapshot of residual to push
    uint32_t* __restrict__ active_bm
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= frontier_size) return;
    int u = frontier[i];
    active_bm[static_cast<uint32_t>(u) >> 5] = 0U; // reset bitmap for next iter

    int deg = static_cast<int>(row_ptr[u + 1] - row_ptr[u]);
    float ru = atomicExch(&r_vec[u], 0.0f);
    if (fabsf(ru) <= eps * fmaxf((float)deg, 1.0f)) {
        // Put back if below threshold
        if (ru != 0.0f) atomicAdd(&r_vec[u], ru);
        return;
    }

    atomicAdd(&p_vec[u], alpha * ru);
    if (deg == 0) return;

    push_vals[u] = (1.0f - alpha) * ru / static_cast<float>(deg);
    if (deg <= 8) {
        b0[atomicAdd(c0, 1)] = u;
    } else if (deg <= 64) {
        b1[atomicAdd(c1, 1)] = u;
    } else if (deg <= 512) {
        b2[atomicAdd(c2, 1)] = u;
    } else {
        b3[atomicAdd(c3, 1)] = u;
    }
}

template <int GROUP_SIZE>
__global__ void ppr_push_group_kernel(
    const int64_t* __restrict__ row_ptr,
    const int32_t* __restrict__ col_idx,
    const int32_t* __restrict__ bucket,
    const int32_t* __restrict__ bucket_size_ptr,
    const float* __restrict__ push_vals,
    float* __restrict__ r_vec,
    float eps,
    uint32_t* __restrict__ next_bm,
    int32_t* __restrict__ next_frontier,
    int32_t* __restrict__ next_count,
    int max_front_cap
) {
    int bucket_size = *bucket_size_ptr;
    if (bucket_size <= 0) return;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int total_groups = (gridDim.x * blockDim.x) / GROUP_SIZE;
    int lane = tid % GROUP_SIZE;

    for (int group_id = tid / GROUP_SIZE; group_id < bucket_size; group_id += total_groups) {
        int u = bucket[group_id];
        float inc = push_vals[u];
        int64_t start = row_ptr[u];
        int64_t end = row_ptr[u + 1];

        for (int64_t e = start + lane; e < end; e += GROUP_SIZE) {
            int v = col_idx[e];
            float old_r = atomicAdd(&r_vec[v], inc);
            float new_r = old_r + inc;
            int deg_v = static_cast<int>(row_ptr[v + 1] - row_ptr[v]);
            if (fabsf(new_r) > eps * fmaxf((float)deg_v, 1.0f)) {
                uint32_t widx = static_cast<uint32_t>(v) >> 5;
                uint32_t bmask = 1U << (v & 31);
                if ((atomicOr(&next_bm[widx], bmask) & bmask) == 0U) {
                    int pos = atomicAdd(next_count, 1);
                    if (pos < max_front_cap) {
                        next_frontier[pos] = v;
                    }
                }
            }
        }
    }
}

// Uncompressed naive 1-thread-per-node push kernel (for V0 / Warp divergence comparison)
__global__ void ppr_push_unbucketed_naive_kernel(
    const int64_t* __restrict__ row_ptr,
    const int32_t* __restrict__ col_idx,
    const int32_t* __restrict__ frontier,
    int frontier_size,
    float* __restrict__ p_vec,
    float* __restrict__ r_vec,
    float alpha,
    float eps,
    uint32_t* __restrict__ next_bm,
    int32_t* __restrict__ next_frontier,
    int32_t* __restrict__ next_count,
    int max_front_cap
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= frontier_size) return;
    int u = frontier[i];
    next_bm[static_cast<uint32_t>(u) >> 5] = 0U;
    int deg = static_cast<int>(row_ptr[u + 1] - row_ptr[u]);
    float ru = atomicExch(&r_vec[u], 0.0f);
    if (fabsf(ru) <= eps * fmaxf((float)deg, 1.0f)) {
        if (ru != 0.0f) atomicAdd(&r_vec[u], ru);
        return;
    }
    atomicAdd(&p_vec[u], alpha * ru);
    if (deg == 0) return;
    float inc = (1.0f - alpha) * ru / static_cast<float>(deg);
    int64_t start = row_ptr[u];
    int64_t end = row_ptr[u + 1];
    for (int64_t e = start; e < end; ++e) {
        int v = col_idx[e];
        float new_r = atomicAdd(&r_vec[v], inc) + inc;
        int deg_v = static_cast<int>(row_ptr[v + 1] - row_ptr[v]);
        if (fabsf(new_r) > eps * fmaxf((float)deg_v, 1.0f)) {
            uint32_t widx = static_cast<uint32_t>(v) >> 5;
            uint32_t bmask = 1U << (v & 31);
            if ((atomicOr(&next_bm[widx], bmask) & bmask) == 0U) {
                int pos = atomicAdd(next_count, 1);
                if (pos < max_front_cap) {
                    next_frontier[pos] = v;
                }
            }
        }
    }
}

// ============================================================================
// Host C++ Launch Wrappers
// ============================================================================

std::vector<torch::Tensor> pack_ontoslap_cuda(
    torch::Tensor x_rot,          // [N_pad, D] float32
    torch::Tensor centroids,      // [C, D] float32
    torch::Tensor tile_cluster,   // [num_tiles] int32
    int N_real,
    int M
) {
    CHECK_INPUT(x_rot);
    CHECK_INPUT(centroids);
    CHECK_INPUT(tile_cluster);
    const at::cuda::CUDAGuard device_guard(x_rot.device());
    int N_pad = x_rot.size(0);
    int D = x_rot.size(1);
    int num_tiles = N_pad / 32;
    TORCH_CHECK(D % (M * 4) == 0, "D must be divisible by M * 4");
    int D_s = D / M;
    int D_s4 = D_s / 4;

    auto opts_i32 = torch::TensorOptions().dtype(torch::kInt32).device(x_rot.device());
    auto opts_f32 = torch::TensorOptions().dtype(torch::kFloat32).device(x_rot.device());

    auto slap_codes = torch::empty({num_tiles, M, D_s4, 32}, opts_i32);
    auto slap_scales = torch::empty({num_tiles, M, 32}, opts_f32);
    auto slap_qnorm = torch::empty({num_tiles, M, 32}, opts_f32);
    auto slap_err_norm = torch::empty({num_tiles, M, 32}, opts_f32);
    auto slap_tail_norm = torch::empty({num_tiles, M, 32}, opts_f32);

    pack_ontoslap_tiles_kernel<<<num_tiles, 32>>>(
        x_rot.data_ptr<float>(),
        centroids.data_ptr<float>(),
        tile_cluster.data_ptr<int32_t>(),
        slap_codes.data_ptr<int32_t>(),
        slap_scales.data_ptr<float>(),
        slap_qnorm.data_ptr<float>(),
        slap_err_norm.data_ptr<float>(),
        slap_tail_norm.data_ptr<float>(),
        N_real, num_tiles, D, M, D_s
    );
    return {slap_codes, slap_scales, slap_qnorm, slap_err_norm, slap_tail_norm};
}

// Quantize queries on GPU into packed int32 (4x int8) + exact delta/slice/tail L2 norms
__global__ void quantize_queries_kernel(
    const float* __restrict__ q_rot,        // [B, D]
    int32_t* __restrict__ q_int8_packed,    // [B, M, D_s4]
    float* __restrict__ q_scales,           // [B, M]
    float* __restrict__ q_delta_norms,      // [B, M]
    float* __restrict__ q_slice_norms,      // [B, M]
    float* __restrict__ q_tail_norms,       // [B, M]
    int B, int D, int M, int D_s
) {
    int b = blockIdx.x;
    if (b >= B || threadIdx.x > 0) return;
    const float* qb = q_rot + (size_t)b * D;
    int D_s4 = D_s / 4;
    float sl_sq[16];

    for (int m = 0; m < M; ++m) {
        int base_d = m * D_s;
        float max_abs = 0.0f;
        float l2_sq = 0.0f;
        for (int j = 0; j < D_s; ++j) {
            float v = qb[base_d + j];
            float av = fabsf(v);
            if (av > max_abs) max_abs = av;
            l2_sq += v * v;
        }
        sl_sq[m] = l2_sq;
        float scale = (max_abs > 1e-12f) ? (max_abs / 127.0f) : 0.0f;
        float inv_s = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
        float d_sq = 0.0f;

        for (int w = 0; w < D_s4; ++w) {
            uint32_t packed = 0;
            for (int k = 0; k < 4; ++k) {
                float v = qb[base_d + w * 4 + k];
                int qi = (scale > 0.0f) ? __float2int_rn(v * inv_s) : 0;
                if (qi < -127) qi = -127;
                if (qi > 127) qi = 127;
                float diff = v - (float)qi * scale;
                d_sq += diff * diff;
                uint8_t qb8 = static_cast<uint8_t>(static_cast<int8_t>(qi));
                packed |= (static_cast<uint32_t>(qb8) << (k * 8));
            }
            q_int8_packed[((size_t)b * M + m) * D_s4 + w] = static_cast<int32_t>(packed);
        }
        q_scales[b * M + m] = scale;
        q_delta_norms[b * M + m] = sqrtf(d_sq) * 1.0005f + 1e-7f;
        q_slice_norms[b * M + m] = sqrtf(l2_sq) * 1.0005f + 1e-7f;
    }

    float suf = 0.0f;
    for (int m = M - 1; m >= 0; --m) {
        q_tail_norms[b * M + m] = (suf > 0.0f) ? (sqrtf(suf) * 1.0005f + 1e-7f) : 0.0f;
        suf += sl_sq[m];
    }
}

std::vector<torch::Tensor> ontoslap_prize_cascade_cuda(
    torch::Tensor slap_codes,
    torch::Tensor slap_scales,
    torch::Tensor slap_qnorm,
    torch::Tensor slap_err_norm,
    torch::Tensor slap_tail_norm,
    torch::Tensor x_rot_exact_f16, // can be CUDA or pinned CPU tensor mapped into UVA!
    torch::Tensor sorted_orig_ids,
    torch::Tensor tile_cluster,
    torch::Tensor cluster_active,  // [B, C] uint8
    torch::Tensor q_mu_dots,       // [B, C] float32
    torch::Tensor q_rot,           // [B, D] float32
    torch::Tensor tau_v_arr,       // [B] float32
    int N_real,
    int max_terms,
    bool record_stats
) {
    CHECK_INPUT(slap_codes);
    CHECK_CONTIGUOUS(x_rot_exact_f16);
    const at::cuda::CUDAGuard device_guard(slap_codes.device());
    int num_tiles = slap_codes.size(0);
    int M = slap_codes.size(1);
    int D_s4 = slap_codes.size(2);
    int D_s = D_s4 * 4;
    int D = M * D_s;
    int B = q_rot.size(0);
    int C = q_mu_dots.size(1);

    auto dev = slap_codes.device();
    auto opts_i32 = torch::TensorOptions().dtype(torch::kInt32).device(dev);
    auto opts_f32 = torch::TensorOptions().dtype(torch::kFloat32).device(dev);
    auto opts_u64 = torch::TensorOptions().dtype(torch::kInt64).device(dev);

    auto q_int8_packed = torch::empty({B, M, D_s4}, opts_i32);
    auto q_scales = torch::empty({B, M}, opts_f32);
    auto q_delta_norms = torch::empty({B, M}, opts_f32);
    auto q_slice_norms = torch::empty({B, M}, opts_f32);
    auto q_tail_norms = torch::empty({B, M}, opts_f32);

    quantize_queries_kernel<<<B, 1>>>(
        q_rot.data_ptr<float>(),
        q_int8_packed.data_ptr<int32_t>(),
        q_scales.data_ptr<float>(),
        q_delta_norms.data_ptr<float>(),
        q_slice_norms.data_ptr<float>(),
        q_tail_norms.data_ptr<float>(),
        B, D, M, D_s
    );

    auto out_ids = torch::empty({B, max_terms}, opts_i32);
    auto out_prizes = torch::empty({B, max_terms}, opts_f32);
    auto out_counts = torch::zeros({B}, opts_i32);
    auto stats_buf = torch::zeros({19}, opts_u64);

    // Resolve device pointer for x_rot_exact_f16 (supports both GPU HBM & pinned Host UVA!)
    at::Half* x_exact_ptr = nullptr;
    if (x_rot_exact_f16.is_cuda()) {
        x_exact_ptr = x_rot_exact_f16.data_ptr<at::Half>();
    } else {
        TORCH_CHECK(x_rot_exact_f16.is_pinned(), "Host x_rot_exact_f16 must be pinned memory for UVA access");
        void* dev_ptr = nullptr;
        cudaError_t err = cudaHostGetDevicePointer(&dev_ptr, x_rot_exact_f16.data_ptr(), 0);
        TORCH_CHECK(err == cudaSuccess, "cudaHostGetDevicePointer failed for host exact tensor");
        x_exact_ptr = reinterpret_cast<at::Half*>(dev_ptr);
    }

    dim3 grid(num_tiles, B);
    size_t shmem_bytes = D_s4 * sizeof(int32_t);
    ontoslap_prize_cascade_kernel<<<grid, 32, shmem_bytes>>>(
        slap_codes.data_ptr<int32_t>(),
        slap_scales.data_ptr<float>(),
        slap_qnorm.data_ptr<float>(),
        slap_err_norm.data_ptr<float>(),
        slap_tail_norm.data_ptr<float>(),
        x_exact_ptr,
        sorted_orig_ids.data_ptr<int32_t>(),
        tile_cluster.data_ptr<int32_t>(),
        cluster_active.data_ptr<uint8_t>(),
        q_mu_dots.data_ptr<float>(),
        q_rot.data_ptr<float>(),
        q_int8_packed.data_ptr<int32_t>(),
        q_scales.data_ptr<float>(),
        q_delta_norms.data_ptr<float>(),
        q_slice_norms.data_ptr<float>(),
        q_tail_norms.data_ptr<float>(),
        tau_v_arr.data_ptr<float>(),
        out_ids.data_ptr<int32_t>(),
        out_prizes.data_ptr<float>(),
        out_counts.data_ptr<int32_t>(),
        reinterpret_cast<unsigned long long*>(stats_buf.data_ptr<int64_t>()),
        N_real, num_tiles, C, D, M, D_s, max_terms, record_stats
    );

    return {out_ids, out_prizes, out_counts, stats_buf};
}

// Persistent workspace-friendly Moat-Horizon Localization
std::vector<torch::Tensor> moat_horizon_localize_cuda(
    torch::Tensor row_ptr,           // [N+1] int64
    torch::Tensor col_idx,           // [E] int32
    torch::Tensor rel_ids,           // [E] int16
    torch::Tensor edge_is_half_rule, // [E] uint8 (or empty)
    torch::Tensor rel_cost_lut,      // [R] float32
    torch::Tensor term_ids,          // [K] int32
    torch::Tensor term_prizes,       // [K] float32
    torch::Tensor dist_buf,          // [N] float32 (pre-filled with +inf, reset at end!)
    torch::Tensor bitmap_buf,        // [ceil(N/32)] int32 (zeroed)
    float radius_bound,
    float p_tot_bound,
    int max_active_edges
) {
    CHECK_INPUT(row_ptr);
    CHECK_INPUT(col_idx);
    CHECK_INPUT(rel_ids);
    CHECK_INPUT(rel_cost_lut);
    CHECK_INPUT(term_ids);
    CHECK_INPUT(term_prizes);
    CHECK_INPUT(dist_buf);
    const at::cuda::CUDAGuard device_guard(row_ptr.device());

    int K = term_ids.size(0);
    auto dev = row_ptr.device();
    auto opts_i32 = torch::TensorOptions().dtype(torch::kInt32).device(dev);
    auto opts_f32 = torch::TensorOptions().dtype(torch::kFloat32).device(dev);

    if (K == 0) {
        return {
            torch::empty({0}, opts_i32),
            torch::empty({0}, opts_i32),
            torch::empty({0}, opts_i32),
            torch::empty({0}, opts_f32),
            torch::zeros({1}, opts_i32)
        };
    }

    int N_topo = static_cast<int>(row_ptr.size(0) - 1);
    int max_front = std::max<int>(1, N_topo);
    auto front_a = torch::empty({max_front}, opts_i32);
    auto front_b = torch::empty({max_front}, opts_i32);
    auto visited_all = torch::empty({std::min<int>(std::max<int>(N_topo * 2, 1024), 16777216)}, opts_i32);
    auto cnt_a = torch::zeros({1}, opts_i32);
    auto cnt_b = torch::zeros({1}, opts_i32);

    moat_horizon_init_kernel<<<(K + 127) / 128, 128>>>(
        term_ids.data_ptr<int32_t>(),
        term_prizes.data_ptr<float>(),
        dist_buf.data_ptr<float>(),
        front_a.data_ptr<int32_t>(),
        cnt_a.data_ptr<int32_t>(),
        K,
        max_front
    );

    int fsize = std::min<int>(cnt_a.item<int>(), max_front);
    int total_vis = 0;
    if (fsize > 0 && fsize <= visited_all.size(0)) {
        cudaMemcpyAsync(visited_all.data_ptr<int32_t>(), front_a.data_ptr<int32_t>(),
                        fsize * sizeof(int32_t), cudaMemcpyDeviceToDevice);
        total_vis = fsize;
    }

    const uint8_t* half_rule_ptr = (edge_is_half_rule.numel() > 0) ? edge_is_half_rule.data_ptr<uint8_t>() : nullptr;
    uint32_t* bm_ptr = reinterpret_cast<uint32_t*>(bitmap_buf.data_ptr<int32_t>());

    int iter = 0;
    while (fsize > 0 && iter < 32) {
        cnt_b.zero_();
        int threads = 256; // 8 warps per block
        int blocks = std::min<int>(2048, (fsize * 32 + threads - 1) / threads);
        moat_horizon_relax_warp_kernel<<<blocks, threads>>>(
            row_ptr.data_ptr<int64_t>(),
            col_idx.data_ptr<int32_t>(),
            rel_ids.data_ptr<int16_t>(),
            half_rule_ptr,
            rel_cost_lut.data_ptr<float>(),
            front_a.data_ptr<int32_t>(),
            fsize,
            dist_buf.data_ptr<float>(),
            bm_ptr,
            front_b.data_ptr<int32_t>(),
            cnt_b.data_ptr<int32_t>(),
            radius_bound,
            max_front
        );

        int next_sz = std::min<int>(cnt_b.item<int>(), max_front);
        if (next_sz > 0) {
            clear_frontier_bitmap_kernel<<<(next_sz + 255) / 256, 256>>>(
                front_b.data_ptr<int32_t>(), next_sz, bm_ptr
            );
            if (total_vis + next_sz <= visited_all.size(0)) {
                cudaMemcpyAsync(
                    visited_all.data_ptr<int32_t>() + total_vis,
                    front_b.data_ptr<int32_t>(),
                    next_sz * sizeof(int32_t),
                    cudaMemcpyDeviceToDevice
                );
                total_vis += next_sz;
            }
        }
        std::swap(front_a, front_b);
        fsize = std::min<int>(next_sz, max_front);
        iter++;
    }

    // Deduplicate visited_all using bitmap_buf so each active node is scanned once
    auto active_nodes = visited_all.slice(0, 0, total_vis);
    auto uniq_nodes = std::get<0>(at::_unique(active_nodes));
    int num_act = uniq_nodes.size(0);

    auto out_u = torch::empty({max_active_edges}, opts_i32);
    auto out_v = torch::empty({max_active_edges}, opts_i32);
    auto out_cost = torch::empty({max_active_edges}, opts_f32);
    auto out_ecnt = torch::zeros({1}, opts_i32);

    if (num_act > 0) {
        int threads = 256;
        int blocks = std::min<int>(2048, (num_act * 32 + threads - 1) / threads);
        extract_active_moat_edges_kernel<<<blocks, threads>>>(
            row_ptr.data_ptr<int64_t>(),
            col_idx.data_ptr<int32_t>(),
            rel_ids.data_ptr<int16_t>(),
            half_rule_ptr,
            rel_cost_lut.data_ptr<float>(),
            uniq_nodes.data_ptr<int32_t>(),
            num_act,
            dist_buf.data_ptr<float>(),
            p_tot_bound,
            out_u.data_ptr<int32_t>(),
            out_v.data_ptr<int32_t>(),
            out_cost.data_ptr<float>(),
            out_ecnt.data_ptr<int32_t>(),
            max_active_edges
        );
    }

    return {uniq_nodes, out_u, out_v, out_cost, out_ecnt};
}

__global__ void reset_visited_float_kernel(
    const int32_t* __restrict__ nodes,
    int n,
    float* __restrict__ arr,
    float val
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) arr[nodes[i]] = val;
}

void reset_visited_dist_cuda(torch::Tensor nodes, torch::Tensor dist_buf, float inf_val) {
    const at::cuda::CUDAGuard device_guard(dist_buf.device());
    int n = nodes.size(0);
    if (n == 0) return;
    reset_visited_float_kernel<<<(n + 255) / 256, 256>>>(
        nodes.data_ptr<int32_t>(), n, dist_buf.data_ptr<float>(), inf_val
    );
}

// 4-Tier Bucketed Forward-Push PPR (also supports unbucketed naive mode for ablation/E0!)
int forward_push_ppr_cuda(
    torch::Tensor row_ptr,
    torch::Tensor col_idx,
    torch::Tensor init_frontier, // [K] int32
    torch::Tensor p_vec,         // [N] float32 (modified in-place!)
    torch::Tensor r_vec,         // [N] float32 (modified in-place!)
    torch::Tensor push_vals_buf, // [N] float32
    torch::Tensor bitmap_buf,    // [ceil(N/32)] int32
    float alpha,
    float eps,
    int max_iters,
    bool use_4tier_bucketing
) {
    CHECK_INPUT(row_ptr);
    CHECK_INPUT(col_idx);
    CHECK_INPUT(p_vec);
    CHECK_INPUT(r_vec);
    const at::cuda::CUDAGuard device_guard(row_ptr.device());

    int N = p_vec.size(0);
    int fsize = init_frontier.size(0);
    if (fsize == 0) return 0;

    auto dev = row_ptr.device();
    auto opts_i32 = torch::TensorOptions().dtype(torch::kInt32).device(dev);

    int cap = std::min<int>(N, std::max<int>(fsize * 4096, 262144));
    auto front_a = torch::empty({cap}, opts_i32);
    auto front_b = torch::empty({cap}, opts_i32);
    int init_cp = std::min<int>(fsize, cap);
    cudaMemcpyAsync(front_a.data_ptr<int32_t>(), init_frontier.data_ptr<int32_t>(),
                    init_cp * sizeof(int32_t), cudaMemcpyDeviceToDevice);
    fsize = init_cp;

    auto next_cnt = torch::zeros({1}, opts_i32);
    uint32_t* bm_ptr = reinterpret_cast<uint32_t*>(bitmap_buf.data_ptr<int32_t>());

    torch::Tensor b0, b1, b2, b3, counts;
    if (use_4tier_bucketing) {
        b0 = torch::empty({cap}, opts_i32);
        b1 = torch::empty({cap}, opts_i32);
        b2 = torch::empty({cap}, opts_i32);
        b3 = torch::empty({cap}, opts_i32);
        counts = torch::zeros({4}, opts_i32);
    }

    int total_pushed = 0;
    for (int it = 0; it < max_iters && fsize > 0; ++it) {
        total_pushed += fsize;
        next_cnt.zero_();

        if (!use_4tier_bucketing) {
            ppr_push_unbucketed_naive_kernel<<<(fsize + 255) / 256, 256>>>(
                row_ptr.data_ptr<int64_t>(),
                col_idx.data_ptr<int32_t>(),
                front_a.data_ptr<int32_t>(),
                fsize,
                p_vec.data_ptr<float>(),
                r_vec.data_ptr<float>(),
                alpha, eps, bm_ptr,
                front_b.data_ptr<int32_t>(),
                next_cnt.data_ptr<int32_t>(),
                cap
            );
        } else {
            counts.zero_();
            int32_t* c_ptr = counts.data_ptr<int32_t>();
            partition_ppr_buckets_kernel<<<(fsize + 255) / 256, 256>>>(
                row_ptr.data_ptr<int64_t>(),
                front_a.data_ptr<int32_t>(),
                fsize,
                p_vec.data_ptr<float>(),
                r_vec.data_ptr<float>(),
                alpha, eps,
                b0.data_ptr<int32_t>(), c_ptr,
                b1.data_ptr<int32_t>(), c_ptr + 1,
                b2.data_ptr<int32_t>(), c_ptr + 2,
                b3.data_ptr<int32_t>(), c_ptr + 3,
                push_vals_buf.data_ptr<float>(),
                bm_ptr
            );
            // Zero-host-sync 4-tier launch: blocks read *bucket_size_ptr directly in L2!
            int blk0 = std::min<int>(512, (fsize + 255) / 256);
            int blk1 = std::min<int>(512, (fsize * 8 + 255) / 256);
            int blk2 = std::min<int>(1024, (fsize * 32 + 255) / 256);
            int blk3 = std::min<int>(1024, fsize);
            ppr_push_group_kernel<1><<<blk0, 256>>>(
                row_ptr.data_ptr<int64_t>(), col_idx.data_ptr<int32_t>(),
                b0.data_ptr<int32_t>(), c_ptr, push_vals_buf.data_ptr<float>(),
                r_vec.data_ptr<float>(), eps, bm_ptr,
                front_b.data_ptr<int32_t>(), next_cnt.data_ptr<int32_t>(), cap
            );
            ppr_push_group_kernel<8><<<blk1, 256>>>(
                row_ptr.data_ptr<int64_t>(), col_idx.data_ptr<int32_t>(),
                b1.data_ptr<int32_t>(), c_ptr + 1, push_vals_buf.data_ptr<float>(),
                r_vec.data_ptr<float>(), eps, bm_ptr,
                front_b.data_ptr<int32_t>(), next_cnt.data_ptr<int32_t>(), cap
            );
            ppr_push_group_kernel<32><<<blk2, 256>>>(
                row_ptr.data_ptr<int64_t>(), col_idx.data_ptr<int32_t>(),
                b2.data_ptr<int32_t>(), c_ptr + 2, push_vals_buf.data_ptr<float>(),
                r_vec.data_ptr<float>(), eps, bm_ptr,
                front_b.data_ptr<int32_t>(), next_cnt.data_ptr<int32_t>(), cap
            );
            ppr_push_group_kernel<256><<<blk3, 256>>>(
                row_ptr.data_ptr<int64_t>(), col_idx.data_ptr<int32_t>(),
                b3.data_ptr<int32_t>(), c_ptr + 3, push_vals_buf.data_ptr<float>(),
                r_vec.data_ptr<float>(), eps, bm_ptr,
                front_b.data_ptr<int32_t>(), next_cnt.data_ptr<int32_t>(), cap
            );
        }

        fsize = std::min<int>(next_cnt.item<int>(), cap);
        std::swap(front_a, front_b);
    }
    if (fsize > 0) {
        clear_frontier_bitmap_kernel<<<(fsize + 255) / 256, 256>>>(
            front_a.data_ptr<int32_t>(), fsize, bm_ptr
        );
    }
    return total_pushed;
}

// ============================================================================
// M2 Stage Z (PCST Mode): 100% GPU CTA-Parallel Event-Stepping Goemans-Williamson
// Moat-Growing + Exact Forest Tree-DP Kernel (1 CTA of 256 threads per query!)
// ============================================================================
__global__ void batched_gw_pcst_cta_kernel(
    const int32_t* __restrict__ n_nodes_arr,   // [B]
    const int32_t* __restrict__ n_edges_arr,   // [B]
    const int32_t* __restrict__ eu_batch,      // [B, max_m]
    const int32_t* __restrict__ ev_batch,      // [B, max_m]
    const float* __restrict__ ecost_batch,     // [B, max_m]
    const float* __restrict__ prizes_batch,    // [B, max_n]
    int32_t* __restrict__ ws_parent,           // [B, max_n]
    float* __restrict__ ws_rem_cap,            // [B, max_n]
    float* __restrict__ ws_acc_r,              // [B, max_n]
    uint8_t* __restrict__ ws_active,           // [B, max_n]
    int32_t* __restrict__ ws_forest_e,         // [B, max_n]
    int32_t* __restrict__ ws_to,               // [B, 2 * max_n]
    int32_t* __restrict__ ws_nxt,              // [B, 2 * max_n]
    int32_t* __restrict__ ws_eidx,             // [B, 2 * max_n]
    int32_t* __restrict__ ws_par_u,            // [B, max_n]
    int32_t* __restrict__ ws_par_e,            // [B, max_n]
    int32_t* __restrict__ ws_bfs_q,            // [B, max_n]
    int32_t* __restrict__ out_sel_nodes,       // [B, max_n]
    int32_t* __restrict__ out_sel_node_cnt,    // [B]
    int32_t* __restrict__ out_sel_edges,       // [B, max_n]
    int32_t* __restrict__ out_sel_edge_cnt,    // [B]
    float* __restrict__ out_obj_val,           // [B]
    int max_n,
    int max_m
) {
    int b = blockIdx.x;
    int tid = threadIdx.x; // 0..255
    int n = n_nodes_arr[b];
    int m = n_edges_arr[b];

    const int32_t* eu = eu_batch + (size_t)b * max_m;
    const int32_t* ev = ev_batch + (size_t)b * max_m;
    const float* ecost = ecost_batch + (size_t)b * max_m;
    const float* prizes = prizes_batch + (size_t)b * max_n;

    int32_t* parent = ws_parent + (size_t)b * max_n;
    float* rem_cap = ws_rem_cap + (size_t)b * max_n;
    float* acc_r = ws_acc_r + (size_t)b * max_n;
    uint8_t* active = ws_active + (size_t)b * max_n;
    int32_t* forest_e = ws_forest_e + (size_t)b * max_n;

    __shared__ float sh_val[256];
    __shared__ int sh_idx[256];
    __shared__ int sh_num_active;
    __shared__ int sh_forest_cnt;
    __shared__ float sh_best_tight_dt;
    __shared__ int sh_best_comp;
    __shared__ float sh_best_edge_dt;
    __shared__ int sh_best_e;

    if (tid == 0) {
        sh_num_active = 0;
        sh_forest_cnt = 0;
    }
    __syncthreads();

    int local_act = 0;
    for (int i = tid; i < n; i += 256) {
        parent[i] = i;
        acc_r[i] = 0.0f;
        float p = prizes[i];
        if (p > 0.0f) {
            rem_cap[i] = p;
            active[i] = 1;
            local_act++;
        } else {
            rem_cap[i] = 0.0f;
            active[i] = 0;
        }
    }
    if (local_act > 0) atomicAdd(&sh_num_active, local_act);
    __syncthreads();

    if (sh_num_active == 0) {
        if (tid == 0) {
            out_sel_node_cnt[b] = 0;
            out_sel_edge_cnt[b] = 0;
            out_obj_val[b] = 0.0f;
        }
        return;
    }

    // Phase 1: Parallel Event-Stepping Goemans-Williamson Moat-Growing
    // Flat O(1) root invariant: parent[parent[i]] == parent[i] at start of every step!
    int max_events = 2 * n + 4;
    for (int step = 0; step < max_events; ++step) {
        if (sh_num_active <= 0) break;

        // 1. Parallel reduction for earliest component tightness event
        float my_c_dt = 1e30f;
        int my_c_id = -1;
        for (int i = tid; i < n; i += 256) {
            if (parent[i] == i && active[i]) {
                float rc = rem_cap[i];
                if (rc < my_c_dt || (rc == my_c_dt && (my_c_id < 0 || i < my_c_id))) {
                    my_c_dt = rc;
                    my_c_id = i;
                }
            }
        }
        sh_val[tid] = my_c_dt;
        sh_idx[tid] = my_c_id;
        __syncthreads();
        for (int s = 128; s > 0; s >>= 1) {
            if (tid < s) {
                float v2 = sh_val[tid + s];
                int i2 = sh_idx[tid + s];
                if (i2 >= 0 && (v2 < sh_val[tid] || (v2 == sh_val[tid] && (sh_idx[tid] < 0 || i2 < sh_idx[tid])))) {
                    sh_val[tid] = v2;
                    sh_idx[tid] = i2;
                }
            }
            __syncthreads();
        }
        if (tid == 0) {
            sh_best_tight_dt = sh_val[0];
            sh_best_comp = sh_idx[0];
        }
        __syncthreads();
        if (sh_best_comp < 0) break;

        // 2. Parallel reduction across all m edges for earliest moat collision event
        float my_e_dt = 1e30f;
        int my_e_id = -1;
        for (int e = tid; e < m; e += 256) {
            int u = eu[e];
            int v = ev[e];
            int cu = parent[u]; // O(1) flat direct root!
            int cv = parent[v];
            if (cu == cv) continue;
            int act_sum = static_cast<int>(active[cu]) + static_cast<int>(active[cv]);
            if (act_sum == 0) continue;
            float dt = (ecost[e] - acc_r[u] - acc_r[v]) / static_cast<float>(act_sum);
            if (dt < my_e_dt || (dt == my_e_dt && (my_e_id < 0 || e < my_e_id))) {
                my_e_dt = dt;
                my_e_id = e;
            }
        }
        sh_val[tid] = my_e_dt;
        sh_idx[tid] = my_e_id;
        __syncthreads();
        for (int s = 128; s > 0; s >>= 1) {
            if (tid < s) {
                float v2 = sh_val[tid + s];
                int i2 = sh_idx[tid + s];
                if (i2 >= 0 && (v2 < sh_val[tid] || (v2 == sh_val[tid] && (sh_idx[tid] < 0 || i2 < sh_idx[tid])))) {
                    sh_val[tid] = v2;
                    sh_idx[tid] = i2;
                }
            }
            __syncthreads();
        }
        if (tid == 0) {
            sh_best_edge_dt = sh_val[0];
            sh_best_e = sh_idx[0];
        }
        __syncthreads();

        float dt = fmaxf(0.0f, fminf(sh_best_tight_dt, sh_best_edge_dt));

        // 3. Advance all active moats in parallel
        if (dt > 0.0f) {
            for (int i = tid; i < n; i += 256) {
                int r = parent[i];
                if (active[r]) acc_r[i] += dt;
            }
            __syncthreads();
            for (int i = tid; i < n; i += 256) {
                if (parent[i] == i && active[i]) {
                    rem_cap[i] = fmaxf(0.0f, rem_cap[i] - dt);
                }
            }
            __syncthreads();
        }

        // 4. Execute merge or component deactivation & restore 1-hop flat root invariant
        if (tid == 0) {
            if (sh_best_e >= 0 && sh_best_edge_dt <= sh_best_tight_dt + 1e-7f) {
                int cu = parent[eu[sh_best_e]];
                int cv = parent[ev[sh_best_e]];
                if (cu != cv) {
                    if (sh_forest_cnt < n - 1) {
                        forest_e[sh_forest_cnt++] = sh_best_e;
                    }
                    parent[cv] = cu;
                    rem_cap[cu] += rem_cap[cv];
                    int prev_act = static_cast<int>(active[cu]) + static_cast<int>(active[cv]);
                    active[cu] = (rem_cap[cu] > 1e-7f) ? 1 : 0;
                    active[cv] = 0;
                    sh_num_active += static_cast<int>(active[cu]) - prev_act;
                }
            } else {
                active[sh_best_comp] = 0;
                rem_cap[sh_best_comp] = 0.0f;
                sh_num_active--;
            }
        }
        __syncthreads();

        // 1-cycle pointer jumping keeps parent[i] 100% flat!
        for (int i = tid; i < n; i += 256) {
            parent[i] = parent[parent[i]];
        }
        __syncthreads();
    }

    // Phase 2: Exact Linear-Time Subtree DP on the Selected GW Forest (<= n-1 edges)
    // Reuses workspace arrays cleanly on device without any CPU round-trip!
    if (tid == 0) {
        int fcnt = sh_forest_cnt;
        int32_t* out_n = out_sel_nodes + (size_t)b * max_n;
        int32_t* out_e = out_sel_edges + (size_t)b * max_n;

        float best_val = -1.0f;
        int best_single = -1;
        for (int i = 0; i < n; ++i) {
            active[i] = 0; // vis flag
            rem_cap[i] = prizes[i]; // dp array
            parent[i] = -1; // head of CSR adjacency in forest
            if (prizes[i] > best_val) {
                best_val = prizes[i];
                best_single = i;
            }
        }

        if (fcnt == 0) {
            if (best_single >= 0 && best_val > 0.0f) {
                out_n[0] = best_single;
                out_sel_node_cnt[b] = 1;
                out_obj_val[b] = best_val;
            } else {
                out_sel_node_cnt[b] = 0;
                out_obj_val[b] = 0.0f;
            }
            out_sel_edge_cnt[b] = 0;
            return;
        }

        // Compact linked-list adjacency over 2 * fcnt directed tree arcs using stack/local or small fixed logic:
        // Wait: max_n <= 4096, let's do simple iterative leaf-peeling + component root scan or CSR in small buffer.
        // Even simpler: fcnt <= 512 in practice; let's handle arbitrary fcnt < max_n via iterative BFS using forest_e!
        // Build degree count in acc_r (cast or float) -> let's use simple O(fcnt) linked list in local array up to 2048 edges,
        // or direct scan if fcnt <= 256!
        int32_t* to_arr   = ws_to   + (size_t)b * (2 * max_n);
        int32_t* nxt_arr  = ws_nxt  + (size_t)b * (2 * max_n);
        int32_t* eidx_arr = ws_eidx + (size_t)b * (2 * max_n);
        int32_t* par_u    = ws_par_u + (size_t)b * max_n;
        int32_t* par_e    = ws_par_e + (size_t)b * max_n;
        int32_t* bfs_q    = ws_bfs_q + (size_t)b * max_n;

        int eff_fcnt = (fcnt < n - 1) ? fcnt : (n - 1);
        int arc_ptr = 0;
        for (int k = 0; k < eff_fcnt; ++k) {
            int ei = forest_e[k];
            int u = eu[ei], v = ev[ei];
            to_arr[arc_ptr] = v; eidx_arr[arc_ptr] = ei; nxt_arr[arc_ptr] = parent[u]; parent[u] = arc_ptr++;
            to_arr[arc_ptr] = u; eidx_arr[arc_ptr] = ei; nxt_arr[arc_ptr] = parent[v]; parent[v] = arc_ptr++;
        }

        int best_root = -1;
        for (int s = 0; s < n; ++s) {
            if (parent[s] == -1 || active[s]) continue;
            int q_len = 0;
            bfs_q[q_len++] = s;
            active[s] = 1;
            par_u[s] = -1;
            par_e[s] = -1;

            for (int qi = 0; qi < q_len; ++qi) {
                int u = bfs_q[qi];
                for (int a = parent[u]; a != -1; a = nxt_arr[a]) {
                    int v = to_arr[a];
                    if (!active[v]) {
                        active[v] = 1;
                        par_u[v] = u;
                        par_e[v] = eidx_arr[a];
                        bfs_q[q_len++] = v;
                    }
                }
            }

            for (int qi = q_len - 1; qi >= 0; --qi) {
                int u = bfs_q[qi];
                float val = prizes[u];
                for (int a = parent[u]; a != -1; a = nxt_arr[a]) {
                    int v = to_arr[a];
                    int ei = eidx_arr[a];
                    if (par_u[v] == u) {
                        float gain = rem_cap[v] - ecost[ei];
                        if (gain > 0.0f) val += gain;
                    }
                }
                rem_cap[u] = val;
                if (val > best_val + 1e-6f) {
                    best_val = val;
                    best_root = u;
                }
            }
        }

        if (best_root < 0) {
            if (best_single >= 0 && best_val > 0.0f) {
                out_n[0] = best_single;
                out_sel_node_cnt[b] = 1;
                out_obj_val[b] = best_val;
            } else {
                out_sel_node_cnt[b] = 0;
                out_obj_val[b] = 0.0f;
            }
            out_sel_edge_cnt[b] = 0;
            return;
        }

        // Collect optimal subtree below best_root
        int n_out = 0, e_out = 0;
        int stk_top = 0;
        bfs_q[stk_top++] = best_root;
        while (stk_top > 0) {
            int u = bfs_q[--stk_top];
            out_n[n_out++] = u;
            for (int a = parent[u]; a != -1; a = nxt_arr[a]) {
                int v = to_arr[a];
                int ei = eidx_arr[a];
                if (par_u[v] == u && (rem_cap[v] - ecost[ei] > 0.0f)) {
                    out_e[e_out++] = ei;
                    bfs_q[stk_top++] = v;
                }
            }
        }
        out_sel_node_cnt[b] = n_out;
        out_sel_edge_cnt[b] = e_out;
        out_obj_val[b] = best_val;
    }
}

std::vector<torch::Tensor> batched_gw_pcst_gpu_cuda(
    torch::Tensor n_nodes_arr,
    torch::Tensor n_edges_arr,
    torch::Tensor eu_batch,
    torch::Tensor ev_batch,
    torch::Tensor ecost_batch,
    torch::Tensor prizes_batch
) {
    CHECK_INPUT(eu_batch);
    CHECK_INPUT(prizes_batch);
    const at::cuda::CUDAGuard device_guard(prizes_batch.device());
    int B = prizes_batch.size(0);
    int max_n = prizes_batch.size(1);
    int max_m = eu_batch.size(1);

    auto dev = prizes_batch.device();
    auto opts_i32 = torch::TensorOptions().dtype(torch::kInt32).device(dev);
    auto opts_f32 = torch::TensorOptions().dtype(torch::kFloat32).device(dev);
    auto opts_u8  = torch::TensorOptions().dtype(torch::kUInt8).device(dev);

    auto ws_parent = torch::empty({B, max_n}, opts_i32);
    auto ws_rem_cap = torch::empty({B, max_n}, opts_f32);
    auto ws_acc_r = torch::empty({B, max_n}, opts_f32);
    auto ws_active = torch::empty({B, max_n}, opts_u8);
    auto ws_forest_e = torch::empty({B, max_n}, opts_i32);
    auto ws_to = torch::empty({B, 2 * max_n}, opts_i32);
    auto ws_nxt = torch::empty({B, 2 * max_n}, opts_i32);
    auto ws_eidx = torch::empty({B, 2 * max_n}, opts_i32);
    auto ws_par_u = torch::empty({B, max_n}, opts_i32);
    auto ws_par_e = torch::empty({B, max_n}, opts_i32);
    auto ws_bfs_q = torch::empty({B, max_n}, opts_i32);

    auto out_sel_nodes = torch::empty({B, max_n}, opts_i32);
    auto out_sel_node_cnt = torch::zeros({B}, opts_i32);
    auto out_sel_edges = torch::empty({B, max_n}, opts_i32);
    auto out_sel_edge_cnt = torch::zeros({B}, opts_i32);
    auto out_obj_val = torch::zeros({B}, opts_f32);

    if (B > 0 && max_n > 0) {
        batched_gw_pcst_cta_kernel<<<B, 256>>>(
            n_nodes_arr.data_ptr<int32_t>(),
            n_edges_arr.data_ptr<int32_t>(),
            eu_batch.data_ptr<int32_t>(),
            ev_batch.data_ptr<int32_t>(),
            ecost_batch.data_ptr<float>(),
            prizes_batch.data_ptr<float>(),
            ws_parent.data_ptr<int32_t>(),
            ws_rem_cap.data_ptr<float>(),
            ws_acc_r.data_ptr<float>(),
            ws_active.data_ptr<uint8_t>(),
            ws_forest_e.data_ptr<int32_t>(),
            ws_to.data_ptr<int32_t>(),
            ws_nxt.data_ptr<int32_t>(),
            ws_eidx.data_ptr<int32_t>(),
            ws_par_u.data_ptr<int32_t>(),
            ws_par_e.data_ptr<int32_t>(),
            ws_bfs_q.data_ptr<int32_t>(),
            out_sel_nodes.data_ptr<int32_t>(),
            out_sel_node_cnt.data_ptr<int32_t>(),
            out_sel_edges.data_ptr<int32_t>(),
            out_sel_edge_cnt.data_ptr<int32_t>(),
            out_obj_val.data_ptr<float>(),
            max_n, max_m
        );
    }

    return {out_sel_nodes, out_sel_node_cnt, out_sel_edges, out_sel_edge_cnt, out_obj_val};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("pack_ontoslap_cuda", &pack_ontoslap_cuda, "Pack OntoSLAP 32-lane tiles on GPU");
    m.def("ontoslap_prize_cascade_cuda", &ontoslap_prize_cascade_cuda, "OntoSLAP progressive DP4A upper-bound zero-prize cascade");
    m.def("moat_horizon_localize_cuda", &moat_horizon_localize_cuda, "GPU multi-source bounded moat-horizon localization");
    m.def("reset_visited_dist_cuda", &reset_visited_dist_cuda, "Reset visited distances in O(|V_vis|)");
    m.def("forward_push_ppr_cuda", &forward_push_ppr_cuda, "4-tier degree-bucketed GPU signed Forward-Push PPR");
    m.def("batched_gw_pcst_gpu_cuda", &batched_gw_pcst_gpu_cuda, "100% GPU CTA-parallel GW-PCST + Exact Forest Tree-DP");
}
