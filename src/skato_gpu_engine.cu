#include "skato_gpu_engine.cuh"
#include "common.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <thread>
#include <vector>

namespace skato {

namespace {

constexpr int MAX_COV = 16;
constexpr int MAX_GENE_TILE = 64;

// ============================================================================
// Device helpers: exact 2-bit unpack + Lugannani-Rice Bernoulli CGF SPA
// ============================================================================
__device__ __forceinline__ float unpack_geno(const uint32_t* __restrict__ bits,
                                             size_t row_off,
                                             int i,
                                             float maf) {
    uint32_t w = bits[row_off + (i >> 4)];
    uint32_t g = (w >> ((i & 15) << 1)) & 3u;
    return (g < 3u) ? static_cast<float>(g) : (2.0f * maf);
}

__device__ __forceinline__ double warp_reduce_sum_d(double val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xFFFFFFFFu, val, offset);
    }
    return val;
}

__device__ __forceinline__ double block_reduce_sum_d(double val, double* smem) {
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    val = warp_reduce_sum_d(val);
    if (lane == 0) smem[wid] = val;
    __syncthreads();
    val = (threadIdx.x < (blockDim.x >> 5)) ? smem[lane] : 0.0;
    if (wid == 0) val = warp_reduce_sum_d(val);
    return val;
}

// ============================================================================
// Pure FP32 Hi-Lo (Double-Single, ~48-bit significand, ZERO .f64 PTX ops!)
// ============================================================================
struct ds { float hi; float lo; };

static inline float2 to_f2(double v) {
    float hi = static_cast<float>(v);
    float lo = static_cast<float>(v - static_cast<double>(hi));
    return make_float2(hi, lo);
}
__device__ __forceinline__ ds quick_two_sum(float a, float b) {
    float s = __fadd_rn(a, b);
    return { s, __fsub_rn(b, __fsub_rn(s, a)) };
}
__device__ __forceinline__ ds two_sum(float a, float b) {
    float s  = __fadd_rn(a, b);
    float bb = __fsub_rn(s, a);
    return { s, __fadd_rn(__fsub_rn(a, __fsub_rn(s, bb)), __fsub_rn(b, bb)) };
}
__device__ __forceinline__ ds two_prod(float a, float b) {
    float p = __fmul_rn(a, b);
    return { p, __fmaf_rn(a, b, -p) };
}
__device__ __forceinline__ ds ds_add(ds a, ds b) {
    ds s = two_sum(a.hi, b.hi);
    return quick_two_sum(s.hi, __fadd_rn(s.lo, __fadd_rn(a.lo, b.lo)));
}
__device__ __forceinline__ ds ds_sub(ds a, ds b) { return ds_add(a, {-b.hi, -b.lo}); }
__device__ __forceinline__ ds ds_add_f(ds a, float b) {
    ds s = two_sum(a.hi, b);
    return quick_two_sum(s.hi, __fadd_rn(s.lo, a.lo));
}
__device__ __forceinline__ ds ds_mul(ds a, ds b) {
    ds p = two_prod(a.hi, b.hi);
    return quick_two_sum(p.hi, __fadd_rn(p.lo, __fmaf_rn(a.hi, b.lo, __fmul_rn(a.lo, b.hi))));
}
__device__ __forceinline__ ds ds_mul_f(ds a, float b) {
    ds p = two_prod(a.hi, b);
    return quick_two_sum(p.hi, __fmaf_rn(a.lo, b, p.lo));
}
__device__ __forceinline__ ds ds_div(ds a, ds b) {
    float q1 = __fdiv_rn(a.hi, b.hi);
    ds r = ds_sub(a, ds_mul_f(b, q1));
    return quick_two_sum(q1, __fdiv_rn(r.hi, b.hi));
}
__device__ __forceinline__ ds ds_sqrt(ds a) {
    if (a.hi <= 0.0f) return {0.0f, 0.0f};
    float y = sqrtf(a.hi);
    return ds_mul_f(ds_add({y, 0.0f}, ds_div(a, {y, 0.0f})), 0.5f);
}
__device__ __forceinline__ ds ds_exp(ds x) {
    if (x.hi < -86.0f) return {0.0f, 0.0f};
    if (x.hi >  86.0f) return {2.235247e37f, 0.0f};
    constexpr float INV_LN2 =  1.442695022f;
    constexpr float LN2_HI  =  6.931471825e-01f;
    constexpr float LN2_LO  = -1.904654212e-09f;
    float kf = rintf(__fmul_rn(x.hi, INV_LN2));
    int k = static_cast<int>(kf);
    ds r = ds_sub(x, ds_mul_f({LN2_HI, LN2_LO}, kf));
    float rf = r.hi;
    float tail = 2.0876757e-9f;
    tail = __fmaf_rn(tail, rf, 2.5052108e-8f);
    tail = __fmaf_rn(tail, rf, 2.7557319e-7f);
    tail = __fmaf_rn(tail, rf, 2.7557319e-6f);
    tail = __fmaf_rn(tail, rf, 2.4801587e-5f);
    tail = __fmaf_rn(tail, rf, 1.9841270e-4f);
    ds p = ds_add_f({1.388888923e-03f, -3.363109444e-11f}, __fmul_rn(rf, tail));
    p = ds_add({8.333333768e-03f, -4.346172033e-10f}, ds_mul(r, p));
    p = ds_add({4.166666791e-02f, -1.241763470e-09f}, ds_mul(r, p));
    p = ds_add({1.666666716e-01f, -4.967053879e-09f}, ds_mul(r, p));
    p = ds_add({5.000000000e-01f,  0.000000000e+00f}, ds_mul(r, p));
    p = ds_add_f(ds_mul(r, p), 1.0f);
    ds ex = ds_add_f(ds_mul(r, p), 1.0f);
    float sc = __int_as_float((k + 127) << 23);
    return { __fmul_rn(ex.hi, sc), __fmul_rn(ex.lo, sc) };
}
__device__ __forceinline__ ds ds_log(ds a) {
    float y0 = logf(a.hi);
    ds e = ds_add_f(ds_mul(a, ds_exp({-y0, 0.0f})), -1.0f);
    ds corr = ds_add_f(e, __fmul_rn(-0.5f, __fmul_rn(e.hi, e.hi)));
    return ds_add_f(corr, y0);
}
__device__ __forceinline__ ds warp_reduce_sum_ds(ds val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        float oh = __shfl_down_sync(0xFFFFFFFFu, val.hi, offset);
        float ol = __shfl_down_sync(0xFFFFFFFFu, val.lo, offset);
        val = ds_add(val, {oh, ol});
    }
    return val;
}
__device__ __forceinline__ ds block_reduce_sum_ds(ds val, float2* smem) {
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    val = warp_reduce_sum_ds(val);
    if (lane == 0) smem[wid] = make_float2(val.hi, val.lo);
    __syncthreads();
    ds v = (threadIdx.x < (blockDim.x >> 5)) ? ds{smem[lane].x, smem[lane].y} : ds{0.0f, 0.0f};
    if (wid == 0) v = warp_reduce_sum_ds(v);
    return v;
}

// ============================================================================
// STEP 1 KERNELS: Matrix-Free 2-Bit GRM Matvec K * v = (1/M_grm) * Z * (Z^T * v)
// Zero O(N^2) dense GRM memory!
// ============================================================================

// Pass 1: u[k] = sum_{i=0}^{N-1} Z_{i,k} * v[i], where Z_{i,k} = (g_{i,k} - 2*p_k) * inv_sd_k
// 1 block of 256 threads per GRM SNP k
__global__ void gpu_grm_ztv_kernel(const uint32_t* __restrict__ d_grm_bits,
                                   const float* __restrict__ d_grm_mean,
                                   const float* __restrict__ d_grm_invsd,
                                   const double* __restrict__ d_v,
                                   double* __restrict__ d_u,
                                   int N,
                                   int words_per_var,
                                   int M_grm) {
    int k = blockIdx.x;
    if (k >= M_grm) return;
    size_t row_off = static_cast<size_t>(k) * words_per_var;
    double mean = static_cast<double>(d_grm_mean[k]);
    double invsd = static_cast<double>(d_grm_invsd[k]);
    float maf = static_cast<float>(0.5 * mean);

    double acc = 0.0;
    for (int i = threadIdx.x; i < N; i += blockDim.x) {
        double g = static_cast<double>(unpack_geno(d_grm_bits, row_off, i, maf));
        acc += (g - mean) * d_v[i];
    }
    __shared__ double smem[16];
    double tot = block_reduce_sum_d(acc, smem);
    if (threadIdx.x == 0) {
        d_u[k] = tot * invsd;
    }
}

// Pass 2: out[i] = (1/W[i]) * v[i] + (tau / M_grm) * sum_{k=0}^{M_grm-1} Z_{i,k} * u[k]
// 1 thread per sample i (coalesced over words!)
__global__ void gpu_grm_sigma_v_kernel(const uint32_t* __restrict__ d_grm_bits,
                                       const float* __restrict__ d_grm_mean,
                                       const float* __restrict__ d_grm_invsd,
                                       const float* __restrict__ d_W,
                                       const double* __restrict__ d_v,
                                       const double* __restrict__ d_u,
                                       double* __restrict__ d_out,
                                       int N,
                                       int words_per_var,
                                       int M_grm,
                                       double tau,
                                       bool include_diag_W_inv) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;

    double kv = 0.0;
    int word_idx = i >> 4;
    int sh = (i & 15) << 1;
    for (int k = 0; k < M_grm; ++k) {
        uint32_t g = (d_grm_bits[static_cast<size_t>(k) * words_per_var + word_idx] >> sh) & 3u;
        double mean = static_cast<double>(d_grm_mean[k]);
        double gf = (g < 3u) ? static_cast<double>(g) : mean;
        kv += (gf - mean) * static_cast<double>(d_grm_invsd[k]) * d_u[k];
    }
    kv /= static_cast<double>(M_grm);
    double res = tau * kv;
    if (include_diag_W_inv) {
        double wi = fmax(static_cast<double>(d_W[i]), 1e-8);
        res += d_v[i] / wi;
    }
    d_out[i] = res;
}

// ============================================================================
// STEP 2A KERNEL: Single-Variant Exact Score + Exact GPU SAIGE-SPA (CGF Newton-Raphson)!
// 1 block of 128 threads per variant j
// ============================================================================
__global__ void gpu_single_var_score_spa_kernel(
    const uint32_t* __restrict__ d_bits,
    const float* __restrict__ d_maf,
    const float* __restrict__ d_X,         // [N * C]
    const float* __restrict__ d_mu,        // [N]
    const float* __restrict__ d_W,         // [N]
    const float* __restrict__ d_res,       // [N]
    const double* __restrict__ d_XtWX_inv, // [C * C]
    const double* __restrict__ d_Xtres,    // [C]
    double* __restrict__ d_out_T,
    double* __restrict__ d_out_V,
    double* __restrict__ d_out_pnorm,
    double* __restrict__ d_out_pspa,
    uint8_t* __restrict__ d_out_spaused,
    int N,
    int C,
    int words_per_var,
    int var_offset,
    int n_vars_chunk,
    double var_ratio) {
    int local_j = blockIdx.x;
    if (local_j >= n_vars_chunk) return;
    int j = var_offset + local_j;
    size_t row_off = static_cast<size_t>(local_j) * words_per_var;
    float maf = d_maf[j];

    // 1. Compute g^T res, g^T W g, and g^T W X[0..C-1] in one coalesced 2-bit pass!
    double acc_T = 0.0;
    double acc_V = 0.0;
    double acc_gWX[MAX_COV];
    for (int c = 0; c < C; ++c) acc_gWX[c] = 0.0;

    for (int i = threadIdx.x; i < N; i += blockDim.x) {
        float gf = unpack_geno(d_bits, row_off, i, maf);
        if (gf != 0.0f) {
            double g = static_cast<double>(gf);
            double wi = static_cast<double>(d_W[i]);
            acc_T += g * static_cast<double>(d_res[i]);
            acc_V += g * g * wi;
            const float* Xi = d_X + static_cast<size_t>(i) * C;
            double gw = g * wi;
            for (int c = 0; c < C; ++c) {
                acc_gWX[c] += gw * static_cast<double>(Xi[c]);
            }
        }
    }

    __shared__ double smem[16];
    __shared__ double s_gWX[MAX_COV];
    __shared__ double s_beta[MAX_COV]; // (X^T W X)^{-1} (X^T W g)
    __shared__ double s_V0;
    __shared__ double s_q;
    __shared__ int s_run_spa;

    double tot_T = block_reduce_sum_d(acc_T, smem);
    double tot_V = block_reduce_sum_d(acc_V, smem);
    for (int c = 0; c < C; ++c) {
        double vc = block_reduce_sum_d(acc_gWX[c], smem);
        if (threadIdx.x == 0) s_gWX[c] = vc;
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        // Covariate projection beta = XtWX_inv * gWX
        double proj_V = 0.0;
        double proj_T = 0.0;
        for (int c = 0; c < C; ++c) {
            double bc = 0.0;
            for (int k = 0; k < C; ++k) {
                bc += d_XtWX_inv[c * C + k] * s_gWX[k];
            }
            s_beta[c] = bc;
            proj_V += s_gWX[c] * bc;
            proj_T += bc * d_Xtres[c];
        }
        double T_adj = tot_T - proj_T;
        double V0 = tot_V - proj_V;
        if (V0 < 1e-12) V0 = 0.0;
        double V = var_ratio * V0;
        s_V0 = V0;

        double p_norm = 1.0;
        double z = 0.0;
        if (V > 1e-12) {
            z = T_adj / sqrt(V);
            p_norm = erfc(fabs(z) * 0.7071067811865475244);
            if (p_norm < 1e-300) p_norm = 1e-300;
        }
        d_out_T[j] = T_adj;
        d_out_V[j] = V;
        d_out_pnorm[j] = p_norm;
        d_out_pspa[j] = p_norm;
        d_out_spaused[j] = 0u;

        // Trigger exact GPU Bernoulli CGF Saddlepoint Approximation whenever |z| > 2.0 (SAIGE default!)
        s_run_spa = (V0 > 1e-12 && fabs(z) > 2.0) ? 1 : 0;
        s_q = (V0 > 1e-12) ? (T_adj / sqrt(var_ratio)) : 0.0;
    }
    __syncthreads();

    if (!s_run_spa) return;

    // 2. Exact Full-Sample Bernoulli CGF Newton-Raphson on GPU (all 128 threads cooperate!)
    //    K(t)  = sum_i [ log(1 - mu_i + mu_i * exp(t * g~_i)) - t * g~_i * mu_i ]
    //    K'(t) = sum_i [ g~_i * (mu_i * exp(t * g~_i) / (1 - mu_i + mu_i * exp(t * g~_i)) - mu_i) ]
    //    K''(t)= sum_i [ g~_i^2 * p_i(t) * (1 - p_i(t)) ]
    double beta_reg[MAX_COV];
    for (int c = 0; c < C; ++c) beta_reg[c] = s_beta[c];

    __shared__ double s_t;
    __shared__ double s_tlo;
    __shared__ double s_thi;
    __shared__ int s_has_lo;
    __shared__ int s_has_hi;
    __shared__ double s_K;
    __shared__ double s_K2;
    __shared__ int s_converged;

    if (threadIdx.x == 0) {
        s_t = s_q / s_V0; // 1st-order saddlepoint start
        if (s_t > 20.0) s_t = 20.0;
        if (s_t < -20.0) s_t = -20.0;
        s_tlo = -50.0;
        s_thi = 50.0;
        s_has_lo = 0;
        s_has_hi = 0;
        s_K = 0.0;
        s_K2 = s_V0;
        s_converged = 0;
    }
    __syncthreads();

    const double q_target = s_q;

    for (int iter = 0; iter < 25; ++iter) {
        double t_cur = s_t;
        double l_K = 0.0, l_K1 = 0.0, l_K2 = 0.0;

        for (int i = threadIdx.x; i < N; i += blockDim.x) {
            double g = static_cast<double>(unpack_geno(d_bits, row_off, i, maf));
            const float* Xi = d_X + static_cast<size_t>(i) * C;
            double xb = 0.0;
            for (int c = 0; c < C; ++c) xb += static_cast<double>(Xi[c]) * beta_reg[c];
            double gt = g - xb;
            double mu_i = static_cast<double>(d_mu[i]);
            double tg = t_cur * gt;

            // Numerically stable log(1 - mu + mu * exp(tg)) and logistic probability p(t)
            double log_term, p_t;
            if (tg >= 0.0) {
                double em = exp(-tg);
                double denom = (1.0 - mu_i) * em + mu_i;
                log_term = tg + log(fmax(denom, 1e-300));
                p_t = mu_i / fmax(denom, 1e-300);
            } else {
                double ep = exp(tg);
                double denom = (1.0 - mu_i) + mu_i * ep;
                log_term = log(fmax(denom, 1e-300));
                p_t = (mu_i * ep) / fmax(denom, 1e-300);
            }
            l_K  += log_term - tg * mu_i;
            l_K1 += gt * (p_t - mu_i);
            l_K2 += gt * gt * p_t * (1.0 - p_t);
        }

        double K_tot  = block_reduce_sum_d(l_K, smem);
        double K1_tot = block_reduce_sum_d(l_K1, smem);
        double K2_tot = block_reduce_sum_d(l_K2, smem);

        if (threadIdx.x == 0) {
            double diff = K1_tot - q_target;
            s_K = K_tot;
            s_K2 = K2_tot;
            if (diff < 0.0) {
                s_tlo = t_cur;
                s_has_lo = 1;
            } else {
                s_thi = t_cur;
                s_has_hi = 1;
            }
            if (fabs(diff) <= 1e-8 * fmax(1.0, fabs(q_target))) {
                s_converged = 1;
            } else {
                double t_new = (K2_tot > 1e-14) ? (t_cur - diff / K2_tot) : (0.5 * (s_tlo + s_thi));
                // Keep safeguarded inside bracket if bracketed
                if (s_has_lo && s_has_hi && (t_new <= s_tlo || t_new >= s_thi)) {
                    t_new = 0.5 * (s_tlo + s_thi);
                }
                if (t_new > 50.0) t_new = 50.0;
                if (t_new < -50.0) t_new = -50.0;
                if (fabs(t_new - t_cur) < 1e-11) s_converged = 1;
                s_t = t_new;
            }
        }
        __syncthreads();
        if (s_converged) break;
    }

    if (threadIdx.x == 0) {
        double t_hat = s_t;
        double arg = 2.0 * (t_hat * q_target - s_K);
        if (arg > 1e-14 && s_K2 > 1e-14 && fabs(t_hat) > 1e-10) {
            double sgn = (t_hat >= 0.0) ? 1.0 : -1.0;
            double w = sgn * sqrt(arg);
            double v = t_hat * sqrt(s_K2);
            double ratio = v / w;
            if (ratio > 1e-12 && ratio < 1e12) {
                double z_spa = w + log(ratio) / w;
                double p_spa = erfc(fabs(z_spa) * 0.7071067811865475244);
                if (p_spa < 1e-300) p_spa = 1e-300;
                if (p_spa > 1.0) p_spa = 1.0;
                d_out_pspa[j] = p_spa;
                d_out_spaused[j] = 1u;
            }
        }
    }
}

// Pure FP32 Hi-Lo Step 2A Single-Variant Score + Exact GPU SAIGE-SPA Kernel (ZERO .f64 PTX ops!)
// Outputs exact z_norm & z_spa (float2) so host computes erfc(|z|/sqrt(2)) down to 1e-300 with zero FP32 underflow!
__global__ void gpu_single_var_score_spa_hilo_kernel(
    const uint32_t* __restrict__ d_bits,
    const float* __restrict__ d_maf,
    const float* __restrict__ d_X,
    const float* __restrict__ d_mu,
    const float* __restrict__ d_W,
    const float* __restrict__ d_res,
    const float2* __restrict__ d_XtWX_inv,
    const float2* __restrict__ d_Xtres,
    float2* __restrict__ d_out_T,
    float2* __restrict__ d_out_V,
    float2* __restrict__ d_out_znorm,
    float2* __restrict__ d_out_zspa,
    uint8_t* __restrict__ d_out_spaused,
    int N,
    int C,
    int words_per_var,
    int var_offset,
    int n_vars_chunk,
    float var_ratio_hi,
    float var_ratio_lo)
{
    int local_j = blockIdx.x;
    if (local_j >= n_vars_chunk) return;
    int j = var_offset + local_j;
    size_t row_off = static_cast<size_t>(local_j) * words_per_var;
    float maf = d_maf[j];

    ds acc_T = {0.0f, 0.0f};
    ds acc_V = {0.0f, 0.0f};
    ds acc_gWX[MAX_COV];
    for (int c = 0; c < C; ++c) acc_gWX[c] = {0.0f, 0.0f};

    for (int i = threadIdx.x; i < N; i += blockDim.x) {
        float gf = unpack_geno(d_bits, row_off, i, maf);
        if (gf != 0.0f) {
            float wi = d_W[i];
            acc_T = ds_add(acc_T, two_prod(gf, d_res[i]));
            ds gw = two_prod(gf, wi);
            acc_V = ds_add(acc_V, ds_mul_f(gw, gf));
            const float* Xi = d_X + static_cast<size_t>(i) * C;
            for (int c = 0; c < C; ++c) {
                acc_gWX[c] = ds_add(acc_gWX[c], ds_mul_f(gw, Xi[c]));
            }
        }
    }

    __shared__ float2 smem[16];
    __shared__ float2 s_gWX[MAX_COV];
    __shared__ float2 s_beta[MAX_COV];
    __shared__ float2 s_V0;
    __shared__ float2 s_q;
    __shared__ int s_run_spa;

    ds tot_T = block_reduce_sum_ds(acc_T, smem);
    ds tot_V = block_reduce_sum_ds(acc_V, smem);
    for (int c = 0; c < C; ++c) {
        ds vc = block_reduce_sum_ds(acc_gWX[c], smem);
        if (threadIdx.x == 0) s_gWX[c] = make_float2(vc.hi, vc.lo);
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        ds vr = {var_ratio_hi, var_ratio_lo};
        ds proj_V = {0.0f, 0.0f};
        ds proj_T = {0.0f, 0.0f};
        for (int c = 0; c < C; ++c) {
            ds bc = {0.0f, 0.0f};
            for (int k = 0; k < C; ++k) {
                float2 iv = d_XtWX_inv[c * C + k];
                float2 gk = s_gWX[k];
                bc = ds_add(bc, ds_mul({iv.x, iv.y}, {gk.x, gk.y}));
            }
            s_beta[c] = make_float2(bc.hi, bc.lo);
            float2 gc = s_gWX[c];
            float2 xr = d_Xtres[c];
            proj_V = ds_add(proj_V, ds_mul({gc.x, gc.y}, bc));
            proj_T = ds_add(proj_T, ds_mul(bc, {xr.x, xr.y}));
        }
        ds T_adj = ds_sub(tot_T, proj_T);
        ds V0 = ds_sub(tot_V, proj_V);
        if (V0.hi < 1e-12f) V0 = {0.0f, 0.0f};
        ds V = ds_mul(vr, V0);
        s_V0 = make_float2(V0.hi, V0.lo);

        ds z = {0.0f, 0.0f};
        if (V.hi > 1e-12f) z = ds_div(T_adj, ds_sqrt(V));
        d_out_T[j] = make_float2(T_adj.hi, T_adj.lo);
        d_out_V[j] = make_float2(V.hi, V.lo);
        d_out_znorm[j] = make_float2(z.hi, z.lo);
        d_out_zspa[j] = make_float2(z.hi, z.lo);
        d_out_spaused[j] = 0u;

        s_run_spa = (V0.hi > 1e-12f && fabsf(z.hi) > 2.0f) ? 1 : 0;
        ds qv = (V0.hi > 1e-12f) ? ds_div(T_adj, ds_sqrt(vr)) : ds{0.0f, 0.0f};
        s_q = make_float2(qv.hi, qv.lo);
    }
    __syncthreads();
    if (!s_run_spa) return;

    ds beta_reg[MAX_COV];
    for (int c = 0; c < C; ++c) beta_reg[c] = {s_beta[c].x, s_beta[c].y};

    __shared__ float2 s_t, s_tlo, s_thi, s_K, s_K2;
    __shared__ int s_has_lo, s_has_hi, s_converged;

    if (threadIdx.x == 0) {
        ds t0 = ds_div({s_q.x, s_q.y}, {s_V0.x, s_V0.y});
        if (t0.hi >  20.0f) t0 = { 20.0f, 0.0f};
        if (t0.hi < -20.0f) t0 = {-20.0f, 0.0f};
        s_t = make_float2(t0.hi, t0.lo);
        s_tlo = make_float2(-50.0f, 0.0f);
        s_thi = make_float2( 50.0f, 0.0f);
        s_has_lo = 0; s_has_hi = 0;
        s_K = make_float2(0.0f, 0.0f);
        s_K2 = s_V0;
        s_converged = 0;
    }
    __syncthreads();

    const ds q_target = {s_q.x, s_q.y};

    for (int iter = 0; iter < 25; ++iter) {
        ds t_cur = {s_t.x, s_t.y};
        ds l_K = {0.0f, 0.0f}, l_K1 = {0.0f, 0.0f}, l_K2 = {0.0f, 0.0f};

        for (int i = threadIdx.x; i < N; i += blockDim.x) {
            float gf = unpack_geno(d_bits, row_off, i, maf);
            const float* Xi = d_X + static_cast<size_t>(i) * C;
            ds xb = {0.0f, 0.0f};
            for (int c = 0; c < C; ++c) xb = ds_add(xb, ds_mul_f(beta_reg[c], Xi[c]));
            ds gt = ds_sub({gf, 0.0f}, xb);
            float mu_f = d_mu[i];
            ds mu_i = {mu_f, 0.0f};
            ds one_m_mu = ds_sub({1.0f, 0.0f}, mu_i);
            ds tg = ds_mul(t_cur, gt);

            ds log_term, p_t;
            if (tg.hi >= 0.0f) {
                ds em = ds_exp({-tg.hi, -tg.lo});
                ds denom = ds_add(ds_mul(one_m_mu, em), mu_i);
                if (denom.hi < 1e-35f) denom = {1e-35f, 0.0f};
                log_term = ds_add(tg, ds_log(denom));
                p_t = ds_div(mu_i, denom);
            } else {
                ds ep = ds_exp(tg);
                ds denom = ds_add(one_m_mu, ds_mul(mu_i, ep));
                if (denom.hi < 1e-35f) denom = {1e-35f, 0.0f};
                log_term = ds_log(denom);
                p_t = ds_div(ds_mul(mu_i, ep), denom);
            }
            l_K  = ds_add(l_K,  ds_sub(log_term, ds_mul_f(tg, mu_f)));
            l_K1 = ds_add(l_K1, ds_mul(gt, ds_sub(p_t, mu_i)));
            l_K2 = ds_add(l_K2, ds_mul(ds_mul(gt, gt), ds_mul(p_t, ds_sub({1.0f, 0.0f}, p_t))));
        }

        ds K_tot  = block_reduce_sum_ds(l_K, smem);
        ds K1_tot = block_reduce_sum_ds(l_K1, smem);
        ds K2_tot = block_reduce_sum_ds(l_K2, smem);

        if (threadIdx.x == 0) {
            ds diff = ds_sub(K1_tot, q_target);
            s_K = make_float2(K_tot.hi, K_tot.lo);
            s_K2 = make_float2(K2_tot.hi, K2_tot.lo);
            if (diff.hi < 0.0f) { s_tlo = make_float2(t_cur.hi, t_cur.lo); s_has_lo = 1; }
            else                { s_thi = make_float2(t_cur.hi, t_cur.lo); s_has_hi = 1; }
            if (fabsf(diff.hi) <= 1e-8f * fmaxf(1.0f, fabsf(q_target.hi))) {
                s_converged = 1;
            } else {
                ds tlo = {s_tlo.x, s_tlo.y}, thi = {s_thi.x, s_thi.y};
                ds t_new = (K2_tot.hi > 1e-14f) ? ds_sub(t_cur, ds_div(diff, K2_tot)) : ds_mul_f(ds_add(tlo, thi), 0.5f);
                if (s_has_lo && s_has_hi && (t_new.hi <= tlo.hi || t_new.hi >= thi.hi)) {
                    t_new = ds_mul_f(ds_add(tlo, thi), 0.5f);
                }
                if (t_new.hi >  50.0f) t_new = { 50.0f, 0.0f};
                if (t_new.hi < -50.0f) t_new = {-50.0f, 0.0f};
                if (fabsf(ds_sub(t_new, t_cur).hi) < 1e-11f) s_converged = 1;
                s_t = make_float2(t_new.hi, t_new.lo);
            }
        }
        __syncthreads();
        if (s_converged) break;
    }

    if (threadIdx.x == 0) {
        ds t_hat = {s_t.x, s_t.y};
        ds K_val = {s_K.x, s_K.y};
        ds K2_val = {s_K2.x, s_K2.y};
        ds arg = ds_mul_f(ds_sub(ds_mul(t_hat, q_target), K_val), 2.0f);
        if (arg.hi > 1e-14f && K2_val.hi > 1e-14f && fabsf(t_hat.hi) > 1e-10f) {
            ds w = ds_sqrt(arg);
            if (t_hat.hi < 0.0f) w = {-w.hi, -w.lo};
            ds v = ds_mul(t_hat, ds_sqrt(K2_val));
            ds ratio = ds_div(v, w);
            if (ratio.hi > 1e-12f && ratio.hi < 1e12f) {
                ds z_spa = ds_add(w, ds_div(ds_log(ratio), w));
                d_out_zspa[j] = make_float2(z_spa.hi, z_spa.lo);
                d_out_spaused[j] = 1u;
            }
        }
    }
}

// ============================================================================
// STEP 2B KERNEL: Gene-Level Exact Sparse-Active Covariate-Projected Covariance Phi!
// 1 block of 128 threads per gene (supports up to m <= 64 variants/gene in shared mem!)
// Exploits rare-variant sparsity: only non-zero carrier pairs update s_GtWG -> 100x+ speedup!
// ============================================================================
__global__ void gpu_gene_cov_kernel(
    const uint32_t* __restrict__ d_bits,
    const float* __restrict__ d_maf,
    const float* __restrict__ d_X,
    const float* __restrict__ d_W,
    const double* __restrict__ d_XtWX_inv,
    const int* __restrict__ d_gene_vstart,
    const int* __restrict__ d_gene_vend,
    const int* __restrict__ d_gene_phi_off,
    double* __restrict__ d_gene_phi,
    int N,
    int C,
    int words_per_var,
    int n_genes,
    double var_ratio) {
    int gid = blockIdx.x;
    if (gid >= n_genes) return;
    int vs = d_gene_vstart[gid];
    int ve = d_gene_vend[gid];
    int m = ve - vs;
    if (m <= 0 || m > MAX_GENE_TILE) return;

    // Shared memory: s_GtWG [m*m] (max 64*64 = 4096 doubles = 32 KB) + s_GtWX [m*C] (max 64*16 = 8 KB) = 40 KB!
    __shared__ double s_GtWG[MAX_GENE_TILE * MAX_GENE_TILE];
    __shared__ double s_GtWX[MAX_GENE_TILE * MAX_COV];
    __shared__ float s_maf[MAX_GENE_TILE];

    for (int idx = threadIdx.x; idx < m * m; idx += blockDim.x) s_GtWG[idx] = 0.0;
    for (int idx = threadIdx.x; idx < m * C; idx += blockDim.x) s_GtWX[idx] = 0.0;
    if (threadIdx.x < m) s_maf[threadIdx.x] = d_maf[vs + threadIdx.x];
    __syncthreads();

    // Stream samples coalesced; collect non-zero variants per sample i (sparse fast path!)
    uint8_t nz_idx[MAX_GENE_TILE];
    float nz_val[MAX_GENE_TILE];

    for (int i = threadIdx.x; i < N; i += blockDim.x) {
        int word_idx = i >> 4;
        int sh = (i & 15) << 1;
        int k_nz = 0;
        for (int a = 0; a < m; ++a) {
            uint32_t g = (d_bits[static_cast<size_t>(vs + a) * words_per_var + word_idx] >> sh) & 3u;
            if (g != 0u) {
                nz_idx[k_nz] = static_cast<uint8_t>(a);
                nz_val[k_nz] = (g < 3u) ? static_cast<float>(g) : (2.0f * s_maf[a]);
                ++k_nz;
            }
        }
        if (k_nz == 0) continue;

        double wi = static_cast<double>(d_W[i]);
        const float* Xi = d_X + static_cast<size_t>(i) * C;
        for (int p = 0; p < k_nz; ++p) {
            int a = nz_idx[p];
            double gwa = static_cast<double>(nz_val[p]) * wi;
            for (int c = 0; c < C; ++c) {
                atomicAdd(&s_GtWX[a * C + c], gwa * static_cast<double>(Xi[c]));
            }
            for (int q = p; q < k_nz; ++q) {
                int b = nz_idx[q];
                atomicAdd(&s_GtWG[a * m + b], gwa * static_cast<double>(nz_val[q]));
            }
        }
    }
    __syncthreads();

    // Apply exact covariate Schur complement: Phi[a,b] = var_ratio * (GtWG[a,b] - GtWX[a] * XtWX_inv * GtWX[b]^T)
    int phi_off = d_gene_phi_off[gid];
    for (int idx = threadIdx.x; idx < m * m; idx += blockDim.x) {
        int a = idx / m;
        int b = idx - a * m;
        int lo = (a <= b) ? a : b;
        int hi = (a <= b) ? b : a;
        double gwg = s_GtWG[lo * m + hi];
        double proj = 0.0;
        for (int c = 0; c < C; ++c) {
            double tmp = 0.0;
            for (int k = 0; k < C; ++k) {
                tmp += d_XtWX_inv[c * C + k] * s_GtWX[b * C + k];
            }
            proj += s_GtWX[a * C + c] * tmp;
        }
        d_gene_phi[phi_off + idx] = var_ratio * (gwg - proj);
    }
}

// ============================================================================
// Host helper: Logistic Regression IRLS Null Fit (fast exact baseline for Step 1)
// ============================================================================
static void fit_logistic_irls(const GenoMatrix& gm, NullModelResult& nm) {
    const int N = gm.n_samples;
    const int C = gm.n_cov;
    nm.n_samples = N;
    nm.n_cov = C;
    nm.alpha.assign(C, 0.0);

    // Initialize intercept to log(p/(1-p))
    double sum_y = 0.0;
    for (int i = 0; i < N; ++i) sum_y += gm.y[i];
    double p0 = std::clamp(sum_y / std::max(1, N), 1e-6, 1.0 - 1e-6);
    nm.alpha[0] = std::log(p0 / (1.0 - p0));

    nm.mu.resize(N);
    nm.W.resize(N);
    nm.res.resize(N);

    for (int it = 0; it < 12; ++it) {
        std::vector<double> XtWX(C * C, 0.0);
        std::vector<double> grad(C, 0.0);
        for (int i = 0; i < N; ++i) {
            const float* Xi = gm.X.data() + static_cast<size_t>(i) * C;
            double eta = 0.0;
            for (int c = 0; c < C; ++c) eta += Xi[c] * nm.alpha[c];
            eta = std::clamp(eta, -20.0, 20.0);
            double mui = 1.0 / (1.0 + std::exp(-eta));
            double wi = std::max(mui * (1.0 - mui), 1e-8);
            double ri = static_cast<double>(gm.y[i]) - mui;
            nm.mu[i] = static_cast<float>(mui);
            nm.W[i] = static_cast<float>(wi);
            nm.res[i] = static_cast<float>(ri);
            for (int c = 0; c < C; ++c) {
                grad[c] += Xi[c] * ri;
                double wxc = wi * Xi[c];
                for (int k = c; k < C; ++k) XtWX[c * C + k] += wxc * Xi[k];
            }
        }
        for (int c = 0; c < C; ++c)
            for (int k = 0; k < c; ++k) XtWX[c * C + k] = XtWX[k * C + c];
        for (int c = 0; c < C; ++c) XtWX[c * C + c] += 1e-9;

        std::vector<double> delta = grad;
        solve_linear_system(C, XtWX, delta);
        double max_d = 0.0;
        for (int c = 0; c < C; ++c) {
            nm.alpha[c] += delta[c];
            max_d = std::max(max_d, std::fabs(delta[c]));
        }
        if (max_d < 1e-8) break;
    }

    // Recompute final mu, W, res, and exact (X^T W X)^{-1}
    std::vector<double> XtWX(C * C, 0.0);
    for (int i = 0; i < N; ++i) {
        const float* Xi = gm.X.data() + static_cast<size_t>(i) * C;
        double eta = 0.0;
        for (int c = 0; c < C; ++c) eta += Xi[c] * nm.alpha[c];
        eta = std::clamp(eta, -20.0, 20.0);
        double mui = 1.0 / (1.0 + std::exp(-eta));
        double wi = std::max(mui * (1.0 - mui), 1e-8);
        nm.mu[i] = static_cast<float>(mui);
        nm.W[i] = static_cast<float>(wi);
        nm.res[i] = static_cast<float>(static_cast<double>(gm.y[i]) - mui);
        for (int c = 0; c < C; ++c) {
            double wxc = wi * Xi[c];
            for (int k = 0; k < C; ++k) XtWX[c * C + k] += wxc * Xi[k];
        }
    }
    for (int c = 0; c < C; ++c) XtWX[c * C + c] += 1e-9;

    nm.XtWX_inv.assign(C * C, 0.0);
    for (int col = 0; col < C; ++col) {
        std::vector<double> e(C, 0.0);
        e[col] = 1.0;
        solve_linear_system(C, XtWX, e);
        for (int row = 0; row < C; ++row) nm.XtWX_inv[row * C + col] = e[row];
    }
}

// GPU PCG Solver for Sigma * x = (W^{-1} + tau * K) * x = b
struct GpuGrmContext {
    int N = 0;
    int words_per_var = 0;
    int M_grm = 0;
    uint32_t* d_grm_bits = nullptr;
    float* d_grm_mean = nullptr;
    float* d_grm_invsd = nullptr;
    float* d_W = nullptr;
    double* d_u = nullptr;
    double* d_v = nullptr;
    double* d_out = nullptr;

    void init(const GenoMatrix& gm) {
        N = gm.n_samples;
        words_per_var = gm.words_per_var;
        M_grm = static_cast<int>(gm.grm_var_ids.size());
        if (M_grm == 0) return;

        std::vector<uint32_t> h_bits(static_cast<size_t>(M_grm) * words_per_var);
        std::vector<float> h_mean(M_grm), h_invsd(M_grm);
        for (int k = 0; k < M_grm; ++k) {
            int j = gm.grm_var_ids[k];
            std::memcpy(h_bits.data() + static_cast<size_t>(k) * words_per_var,
                        gm.bits.data() + static_cast<size_t>(j) * words_per_var,
                        static_cast<size_t>(words_per_var) * sizeof(uint32_t));
            double p = std::clamp(static_cast<double>(gm.variants[j].maf), 0.005, 0.995);
            h_mean[k] = static_cast<float>(2.0 * p);
            h_invsd[k] = static_cast<float>(1.0 / std::sqrt(2.0 * p * (1.0 - p)));
        }

        CUDA_CHECK(cudaMalloc(&d_grm_bits, h_bits.size() * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_grm_mean, M_grm * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_grm_invsd, M_grm * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_W, N * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_u, M_grm * sizeof(double)));
        CUDA_CHECK(cudaMalloc(&d_v, N * sizeof(double)));
        CUDA_CHECK(cudaMalloc(&d_out, N * sizeof(double)));

        CUDA_CHECK(cudaMemcpy(d_grm_bits, h_bits.data(), h_bits.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_grm_mean, h_mean.data(), M_grm * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_grm_invsd, h_invsd.data(), M_grm * sizeof(float), cudaMemcpyHostToDevice));
    }

    void update_W(const std::vector<float>& W) {
        CUDA_CHECK(cudaMemcpy(d_W, W.data(), N * sizeof(float), cudaMemcpyHostToDevice));
    }

    // Compute out = (include_diag ? W^{-1} v : 0) + tau * K * v on GPU!
    void apply_sigma(const std::vector<double>& v, std::vector<double>& out, double tau, bool include_diag = true) {
        CUDA_CHECK(cudaMemcpy(d_v, v.data(), N * sizeof(double), cudaMemcpyHostToDevice));
        gpu_grm_ztv_kernel<<<M_grm, 256>>>(d_grm_bits, d_grm_mean, d_grm_invsd, d_v, d_u, N, words_per_var, M_grm);
        int g = (N + 255) / 256;
        gpu_grm_sigma_v_kernel<<<g, 256>>>(d_grm_bits, d_grm_mean, d_grm_invsd, d_W, d_v, d_u, d_out,
                                           N, words_per_var, M_grm, tau, include_diag);
        out.resize(N);
        CUDA_CHECK(cudaMemcpy(out.data(), d_out, N * sizeof(double), cudaMemcpyDeviceToHost));
    }

    // Jacobi-preconditioned PCG solver: solve (W^{-1} + tau * K) x = b
    int solve_pcg(const std::vector<double>& b,
                  const std::vector<float>& W,
                  double tau,
                  std::vector<double>& x,
                  int max_iters = 40,
                  double tol = 1e-4) {
        x.assign(N, 0.0);
        if (tau <= 1e-8 || M_grm == 0) {
            for (int i = 0; i < N; ++i) x[i] = b[i] * static_cast<double>(W[i]);
            return 1;
        }
        // Preconditioner M^{-1} = diag(1 / (W_i^{-1} + tau))
        std::vector<double> r = b;
        std::vector<double> z(N), p(N), Ap(N);
        double b_norm = 0.0;
        double rz = 0.0;
        for (int i = 0; i < N; ++i) {
            b_norm += b[i] * b[i];
            double inv_diag = 1.0 / (1.0 / std::max(static_cast<double>(W[i]), 1e-8) + tau);
            z[i] = inv_diag * r[i];
            p[i] = z[i];
            rz += r[i] * z[i];
        }
        b_norm = std::sqrt(std::max(b_norm, 1e-30));
        int it = 0;
        for (; it < max_iters; ++it) {
            apply_sigma(p, Ap, tau, true);
            double pAp = 0.0;
            for (int i = 0; i < N; ++i) pAp += p[i] * Ap[i];
            if (pAp <= 1e-30) break;
            double alpha = rz / pAp;
            double r_norm = 0.0;
            double rz_new = 0.0;
            for (int i = 0; i < N; ++i) {
                x[i] += alpha * p[i];
                r[i] -= alpha * Ap[i];
                r_norm += r[i] * r[i];
                double inv_diag = 1.0 / (1.0 / std::max(static_cast<double>(W[i]), 1e-8) + tau);
                z[i] = inv_diag * r[i];
                rz_new += r[i] * z[i];
            }
            if (std::sqrt(r_norm) <= tol * b_norm) { ++it; break; }
            double beta = rz_new / std::max(rz, 1e-30);
            for (int i = 0; i < N; ++i) p[i] = z[i] + beta * p[i];
            rz = rz_new;
        }
        return it;
    }

    void free_all() {
        auto cf = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        cf(d_grm_bits); cf(d_grm_mean); cf(d_grm_invsd); cf(d_W); cf(d_u); cf(d_v); cf(d_out);
    }
    ~GpuGrmContext() { free_all(); }
};

// Apply exact projection P * v = Sigma^{-1} v - Sigma^{-1} X (X^T Sigma^{-1} X)^{-1} X^T Sigma^{-1} v
static void apply_P_vec(const GenoMatrix& gm,
                        const std::vector<double>& SigInv_X,      // [C * N]
                        const std::vector<double>& XtSigInvX_inv, // [C * C]
                        const std::vector<double>& SigInv_v,      // [N]
                        std::vector<double>& out_Pv) {
    const int N = gm.n_samples;
    const int C = gm.n_cov;
    std::vector<double> XtSv(C, 0.0);
    for (int i = 0; i < N; ++i) {
        const float* Xi = gm.X.data() + static_cast<size_t>(i) * C;
        double sv = SigInv_v[i];
        for (int c = 0; c < C; ++c) XtSv[c] += Xi[c] * sv;
    }
    std::vector<double> tmp(C, 0.0);
    for (int c = 0; c < C; ++c)
        for (int k = 0; k < C; ++k) tmp[c] += XtSigInvX_inv[c * C + k] * XtSv[k];
    out_Pv = SigInv_v;
    for (int c = 0; c < C; ++c) {
        const double* sx = SigInv_X.data() + static_cast<size_t>(c) * N;
        double tc = tmp[c];
        for (int i = 0; i < N; ++i) out_Pv[i] -= sx[i] * tc;
    }
}

static void fit_saige_step1_glmm_gpu(const GenoMatrix& gm,
                                     NullModelResult& nm,
                                     bool fit_grm_glmm,
                                     int max_pql_iters,
                                     int n_var_ratio_snps) {
    Timer t1;
    fit_logistic_irls(gm, nm);
    nm.tau = 0.0;
    nm.var_ratio = 1.0;

    if (!fit_grm_glmm || gm.grm_var_ids.empty()) {
        nm.ms_step1 = t1.ms();
        return;
    }

    const int N = gm.n_samples;
    const int C = gm.n_cov;
    GpuGrmContext grm;
    grm.init(gm);

    // Unbiased Haseman-Elston / Score moment estimator for tau via 16-probe Hutchinson trace on GPU!
    //   E[res^T K res] = tr(W K) + tau * tr(W K W K)
    grm.update_W(nm.W);
    std::vector<double> res_d(N);
    for (int i = 0; i < N; ++i) res_d[i] = static_cast<double>(nm.res[i]);
    std::vector<double> K_res;
    grm.apply_sigma(res_d, K_res, 1.0, false);

    double rKr = 0.0;
    for (int i = 0; i < N; ++i) rKr += res_d[i] * K_res[i];

    constexpr int N_PROBES = 16;
    double tr_WK = 0.0, tr_WKWK = 0.0;
    std::vector<double> z_probe(N), Kz_probe;
    uint64_t hrng = 0x517cc1b727220a95ULL;
    for (int r = 0; r < N_PROBES; ++r) {
        for (int i = 0; i < N; ++i) {
            hrng = (hrng ^ (hrng >> 30)) * 0xbf58476d1ce4e5b9ULL + static_cast<uint64_t>(i + 1);
            double sgn = (hrng & 1ULL) ? 1.0 : -1.0;
            z_probe[i] = sgn * std::sqrt(static_cast<double>(nm.W[i]));
        }
        grm.apply_sigma(z_probe, Kz_probe, 1.0, false);
        double zKz = 0.0, wKz2 = 0.0;
        for (int i = 0; i < N; ++i) {
            zKz += z_probe[i] * Kz_probe[i];
            wKz2 += static_cast<double>(nm.W[i]) * Kz_probe[i] * Kz_probe[i];
        }
        tr_WK += zKz;
        tr_WKWK += wKz2;
    }
    tr_WK /= static_cast<double>(N_PROBES);
    tr_WKWK /= static_cast<double>(N_PROBES);
    double tau = (tr_WKWK > 1e-8) ? std::max(0.0, (rKr - tr_WK) / tr_WKWK) : 0.0;
    tau = std::clamp(tau, 0.0, 2.0);

    // Refine (alpha, b, mu, W, tau) via SAIGE PQL + Matrix-Free GPU PCG!
    std::vector<double> SigInv_X(static_cast<size_t>(C) * N, 0.0);
    std::vector<double> XtSigInvX_inv(C * C, 0.0);
    std::vector<double> b_rand(N, 0.0);
    int total_pcg = 0;
    int pql_iters = 0;

    if (tau > 1e-4) {
        std::vector<double> y_star(N);
        std::vector<double> SigInv_y, Py, KPy;

        for (int it = 0; it < max_pql_iters; ++it) {
            ++pql_iters;
            grm.update_W(nm.W);
            for (int i = 0; i < N; ++i) {
                const float* Xi = gm.X.data() + static_cast<size_t>(i) * C;
                double eta = b_rand[i];
                for (int c = 0; c < C; ++c) eta += Xi[c] * nm.alpha[c];
                double wi = std::max(static_cast<double>(nm.W[i]), 1e-8);
                y_star[i] = eta + (static_cast<double>(gm.y[i]) - static_cast<double>(nm.mu[i])) / wi;
            }

            // Solve Sigma^{-1} X_c for each covariate c = 0..C-1 on GPU PCG
            for (int c = 0; c < C; ++c) {
                std::vector<double> xc(N), sol;
                for (int i = 0; i < N; ++i) xc[i] = static_cast<double>(gm.X[static_cast<size_t>(i) * C + c]);
                total_pcg += grm.solve_pcg(xc, nm.W, tau, sol, 35, 1e-4);
                std::memcpy(SigInv_X.data() + static_cast<size_t>(c) * N, sol.data(), N * sizeof(double));
            }
            std::vector<double> XtSX(C * C, 0.0);
            for (int c = 0; c < C; ++c) {
                const double* sx = SigInv_X.data() + static_cast<size_t>(c) * N;
                for (int i = 0; i < N; ++i) {
                    const float* Xi = gm.X.data() + static_cast<size_t>(i) * C;
                    for (int k = 0; k < C; ++k) XtSX[k * C + c] += Xi[k] * sx[i];
                }
            }
            for (int c = 0; c < C; ++c) XtSX[c * C + c] += 1e-9;
            for (int col = 0; col < C; ++col) {
                std::vector<double> e(C, 0.0);
                e[col] = 1.0;
                solve_linear_system(C, XtSX, e);
                for (int row = 0; row < C; ++row) XtSigInvX_inv[row * C + col] = e[row];
            }

            // Solve Sigma^{-1} y* -> Py -> update alpha & random effect b = tau * K * Py
            total_pcg += grm.solve_pcg(y_star, nm.W, tau, SigInv_y, 35, 1e-4);
            std::vector<double> XtSy(C, 0.0);
            for (int i = 0; i < N; ++i) {
                const float* Xi = gm.X.data() + static_cast<size_t>(i) * C;
                for (int c = 0; c < C; ++c) XtSy[c] += Xi[c] * SigInv_y[i];
            }
            std::vector<double> new_alpha(C, 0.0);
            for (int c = 0; c < C; ++c)
                for (int k = 0; k < C; ++k) new_alpha[c] += XtSigInvX_inv[c * C + k] * XtSy[k];

            apply_P_vec(gm, SigInv_X, XtSigInvX_inv, SigInv_y, Py);
            grm.apply_sigma(Py, KPy, 1.0, false);

            double max_da = 0.0;
            for (int c = 0; c < C; ++c) {
                max_da = std::max(max_da, std::fabs(new_alpha[c] - nm.alpha[c]));
                nm.alpha[c] = new_alpha[c];
            }
            for (int i = 0; i < N; ++i) {
                b_rand[i] = tau * KPy[i];
                const float* Xi = gm.X.data() + static_cast<size_t>(i) * C;
                double eta = b_rand[i];
                for (int c = 0; c < C; ++c) eta += Xi[c] * nm.alpha[c];
                eta = std::clamp(eta, -20.0, 20.0);
                double mui = 1.0 / (1.0 + std::exp(-eta));
                nm.mu[i] = static_cast<float>(mui);
                nm.W[i] = static_cast<float>(std::max(mui * (1.0 - mui), 1e-8));
                nm.res[i] = static_cast<float>(static_cast<double>(gm.y[i]) - mui);
            }
            if (max_da < 1e-3 && it >= 2) break;
        }

        // Recompute exact (X^T W X)^{-1} for final GLMM weights W
        std::vector<double> XtWX(C * C, 0.0);
        for (int i = 0; i < N; ++i) {
            const float* Xi = gm.X.data() + static_cast<size_t>(i) * C;
            double wi = static_cast<double>(nm.W[i]);
            for (int c = 0; c < C; ++c)
                for (int k = 0; k < C; ++k) XtWX[c * C + k] += wi * Xi[c] * Xi[k];
        }
        for (int c = 0; c < C; ++c) XtWX[c * C + c] += 1e-9;
        for (int col = 0; col < C; ++col) {
            std::vector<double> e(C, 0.0);
            e[col] = 1.0;
            solve_linear_system(C, XtWX, e);
            for (int row = 0; row < C; ++row) nm.XtWX_inv[row * C + col] = e[row];
        }

        // Estimate exact SAIGE Variance Ratio r = median_k [ (g~_k^T P g~_k) / (g~_k^T W g~_k) ] via GPU PCG!
        grm.update_W(nm.W);
        int n_vr = std::min(n_var_ratio_snps, static_cast<int>(gm.grm_var_ids.size()));
        std::vector<double> ratios;
        ratios.reserve(n_vr);
        int step = std::max(1, static_cast<int>(gm.grm_var_ids.size()) / std::max(1, n_vr));
        std::vector<double> g_vec(N), SigInv_g, Pg;

        for (int s = 0; s < n_vr; ++s) {
            int j = gm.grm_var_ids[(s * step) % gm.grm_var_ids.size()];
            double maf = gm.variants[j].maf;
            std::vector<double> gWX(C, 0.0);
            double gWg = 0.0;
            for (int i = 0; i < N; ++i) {
                uint8_t gb = gm.get_g(j, i);
                double gv = (gb < 3u) ? static_cast<double>(gb) : (2.0 * maf);
                g_vec[i] = gv;
                double gw = gv * static_cast<double>(nm.W[i]);
                gWg += gw * gv;
                const float* Xi = gm.X.data() + static_cast<size_t>(i) * C;
                for (int c = 0; c < C; ++c) gWX[c] += gw * Xi[c];
            }
            double proj = 0.0;
            for (int c = 0; c < C; ++c) {
                double bc = 0.0;
                for (int k = 0; k < C; ++k) bc += nm.XtWX_inv[c * C + k] * gWX[k];
                proj += gWX[c] * bc;
            }
            double v_no_grm = gWg - proj;
            if (v_no_grm < 1e-6) continue;

            total_pcg += grm.solve_pcg(g_vec, nm.W, tau, SigInv_g, 35, 1e-4);
            apply_P_vec(gm, SigInv_X, XtSigInvX_inv, SigInv_g, Pg);
            double v_grm = 0.0;
            for (int i = 0; i < N; ++i) v_grm += g_vec[i] * Pg[i];
            if (v_grm > 1e-8) ratios.push_back(v_grm / v_no_grm);
        }
        if (!ratios.empty()) {
            std::sort(ratios.begin(), ratios.end());
            nm.var_ratio = ratios[ratios.size() / 2];
        }
    }

    nm.tau = tau;
    nm.n_pql_iters = pql_iters;
    nm.total_pcg_iters = total_pcg;
    nm.ms_step1 = t1.ms();
}

// ============================================================================
// Host helper: Gene-level SKAT-O + ACAT-V from raw GPU covariance Phi (both naive & SPA-calibrated!)
// ============================================================================
static void finalize_genes_parallel(const GenoMatrix& gm,
                                    const std::vector<VariantAssocResult>& var_res,
                                    const std::vector<int>& gene_phi_off,
                                    const std::vector<double>& all_phi,
                                    std::vector<GeneAssocResult>& out_genes,
                                    int n_threads) {
    const int G = static_cast<int>(gm.genes.size());
    out_genes.resize(G);

    auto worker = [&](int tid) {
        for (int gid = tid; gid < G; gid += n_threads) {
            const auto& gs = gm.genes[gid];
            int m = gs.var_end - gs.var_start;
            GeneAssocResult gr;
            gr.gene_id = gid;
            gr.n_vars = m;
            if (m <= 0) {
                out_genes[gid] = gr;
                continue;
            }

            const double* raw_phi = all_phi.data() + gene_phi_off[gid];
            std::vector<double> S_w(m), w(m), p_spa(m), p_norm(m), c_spa(m, 1.0);
            std::vector<double> Phi_norm(m * m), Phi_spa(m * m);

            for (int a = 0; a < m; ++a) {
                int j = gs.var_start + a;
                const auto& vr = var_res[j];
                w[a] = static_cast<double>(gm.variants[j].weight);
                S_w[a] = w[a] * vr.score_T;
                p_spa[a] = vr.p_spa;
                p_norm[a] = vr.p_norm;

                // SAIGE-GENE exact SPA variance calibration factor (Zhou et al. 2020 Eq. 4):
                // V_tilde_a = T_a^2 / [Phi^{-1}(1 - p_spa/2)]^2  =>  c_a = sqrt(V_tilde_a / V_a)
                if (vr.spa_used && vr.var_V > 1e-12 && vr.p_spa > vr.p_norm && vr.p_spa < 1.0 - 1e-12) {
                    double z_spa = inv_norm_cdf_upper(0.5 * vr.p_spa);
                    if (z_spa > 1e-6) {
                        double v_tilde = (vr.score_T * vr.score_T) / (z_spa * z_spa);
                        c_spa[a] = std::sqrt(std::max(1.0, v_tilde / vr.var_V));
                    }
                }
            }

            for (int a = 0; a < m; ++a) {
                for (int b = 0; b < m; ++b) {
                    double v_w = w[a] * w[b] * raw_phi[a * m + b];
                    Phi_norm[a * m + b] = v_w;
                    Phi_spa[a * m + b] = c_spa[a] * c_spa[b] * v_w;
                }
            }

            // 1. Naive (uncalibrated) Burden / SKAT / SKAT-O (demonstrates inflation under 1:200/1:500 imbalance!)
            SkatOGeneResult r_norm = compute_skato_from_cov(m, S_w, Phi_norm, p_norm, w);
            // 2. SPA-calibrated SAIGE-GENE Burden / SKAT / SKAT-O / ACAT-V!
            SkatOGeneResult r_spa = compute_skato_from_cov(m, S_w, Phi_spa, p_spa, w);

            gr.p_burden_norm = r_norm.p_burden;
            gr.p_skat_norm = r_norm.p_skat;
            gr.p_skato_norm = r_norm.p_skato;
            gr.p_burden_spa = r_spa.p_burden;
            gr.p_skat_spa = r_spa.p_skat;
            gr.p_skato_spa = r_spa.p_skato;
            gr.p_acatv_spa = r_spa.p_acatv;
            gr.best_rho = r_spa.best_rho;
            out_genes[gid] = gr;
        }
    };

    if (n_threads <= 1) {
        worker(0);
    } else {
        std::vector<std::thread> ths;
        for (int t = 0; t < n_threads; ++t) ths.emplace_back(worker, t);
        for (auto& th : ths) th.join();
    }
}

} // namespace

// ============================================================================
// PUBLIC API: Full GPU SAIGE-SPA + SAIGE-GENE/SKAT-O Pipeline
// ============================================================================
PipelineRunResult run_skato_gpu_pipeline(const GenoMatrix& gm,
                                         bool fit_grm_glmm,
                                         int max_pql_iters,
                                         int n_var_ratio_snps,
                                         bool use_hilo) {
    Timer t_all;
    PipelineRunResult out;
    const int N = gm.n_samples;
    const int M = gm.n_variants;
    const int C = gm.n_cov;
    const int G = static_cast<int>(gm.genes.size());
    if (C > MAX_COV) throw std::runtime_error("skato-gpu supports up to 16 covariates");

    // Step 1: Matrix-free GPU PCG GLMM + SAIGE variance ratio
    fit_saige_step1_glmm_gpu(gm, out.null_model, fit_grm_glmm, max_pql_iters, n_var_ratio_snps);
    out.ms_step1 = out.null_model.ms_step1;

    // Precompute X^T * res on host (tiny length C)
    std::vector<double> Xtres(C, 0.0);
    for (int i = 0; i < N; ++i) {
        const float* Xi = gm.X.data() + static_cast<size_t>(i) * C;
        double ri = static_cast<double>(out.null_model.res[i]);
        for (int c = 0; c < C; ++c) Xtres[c] += Xi[c] * ri;
    }

    // Upload 2-bit packed genotype matrix + null model vectors to GPU VRAM!
    Timer t_up;
    std::vector<float> h_maf(M);
    for (int j = 0; j < M; ++j) h_maf[j] = gm.variants[j].maf;

    uint32_t* d_bits = nullptr;
    float *d_maf = nullptr, *d_X = nullptr, *d_mu = nullptr, *d_W = nullptr, *d_res = nullptr;
    double *d_XtWX_inv = nullptr, *d_Xtres = nullptr;
    double *d_T = nullptr, *d_V = nullptr, *d_pnorm = nullptr, *d_pspa = nullptr;
    uint8_t* d_spaused = nullptr;

    size_t bits_bytes = gm.bits.size() * sizeof(uint32_t);
    size_t X_bytes = gm.X.size() * sizeof(float);
    size_t vec_bytes = static_cast<size_t>(N) * sizeof(float);
    size_t var_d_bytes = static_cast<size_t>(M) * sizeof(double);

    CUDA_CHECK(cudaMalloc(&d_bits, bits_bytes));
    CUDA_CHECK(cudaMalloc(&d_maf, M * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_X, X_bytes));
    CUDA_CHECK(cudaMalloc(&d_mu, vec_bytes));
    CUDA_CHECK(cudaMalloc(&d_W, vec_bytes));
    CUDA_CHECK(cudaMalloc(&d_res, vec_bytes));
    CUDA_CHECK(cudaMalloc(&d_XtWX_inv, C * C * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_Xtres, C * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_T, var_d_bytes));
    CUDA_CHECK(cudaMalloc(&d_V, var_d_bytes));
    CUDA_CHECK(cudaMalloc(&d_pnorm, var_d_bytes));
    CUDA_CHECK(cudaMalloc(&d_pspa, var_d_bytes));
    CUDA_CHECK(cudaMalloc(&d_spaused, M * sizeof(uint8_t)));

    CUDA_CHECK(cudaMemcpy(d_bits, gm.bits.data(), bits_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_maf, h_maf.data(), M * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_X, gm.X.data(), X_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_mu, out.null_model.mu.data(), vec_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_W, out.null_model.W.data(), vec_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_res, out.null_model.res.data(), vec_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_XtWX_inv, out.null_model.XtWX_inv.data(), C * C * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_Xtres, Xtres.data(), C * sizeof(double), cudaMemcpyHostToDevice));
    out.ms_upload = t_up.ms();
    out.vram_bytes = bits_bytes + X_bytes + 3 * vec_bytes + 4 * var_d_bytes + M * 5;

    // Step 2A: Single-Variant Exact GPU SAIGE-SPA across ALL M variants!
    Timer t_s2a;
    std::vector<double> h_T(M), h_V(M), h_pnorm(M), h_pspa(M);
    std::vector<uint8_t> h_spaused(M);
    if (use_hilo) {
        std::vector<float2> h_xinv2(C * C), h_xres2(C);
        for (int i = 0; i < C * C; ++i) h_xinv2[i] = to_f2(out.null_model.XtWX_inv[i]);
        for (int i = 0; i < C; ++i) h_xres2[i] = to_f2(Xtres[i]);
        float2 *d_xinv2 = nullptr, *d_xres2 = nullptr, *d_T2 = nullptr, *d_V2 = nullptr, *d_zn2 = nullptr, *d_zs2 = nullptr;
        CUDA_CHECK(cudaMalloc(&d_xinv2, C * C * sizeof(float2)));
        CUDA_CHECK(cudaMalloc(&d_xres2, C * sizeof(float2)));
        CUDA_CHECK(cudaMalloc(&d_T2, static_cast<size_t>(M) * sizeof(float2)));
        CUDA_CHECK(cudaMalloc(&d_V2, static_cast<size_t>(M) * sizeof(float2)));
        CUDA_CHECK(cudaMalloc(&d_zn2, static_cast<size_t>(M) * sizeof(float2)));
        CUDA_CHECK(cudaMalloc(&d_zs2, static_cast<size_t>(M) * sizeof(float2)));
        CUDA_CHECK(cudaMemcpy(d_xinv2, h_xinv2.data(), C * C * sizeof(float2), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_xres2, h_xres2.data(), C * sizeof(float2), cudaMemcpyHostToDevice));

        float2 vr2 = to_f2(out.null_model.var_ratio);
        gpu_single_var_score_spa_hilo_kernel<<<M, 128>>>(
            d_bits, d_maf, d_X, d_mu, d_W, d_res, d_xinv2, d_xres2,
            d_T2, d_V2, d_zn2, d_zs2, d_spaused,
            N, C, gm.words_per_var, 0, M, vr2.x, vr2.y);
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<float2> oT(M), oV(M), oZn(M), oZs(M);
        CUDA_CHECK(cudaMemcpy(oT.data(), d_T2, static_cast<size_t>(M) * sizeof(float2), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(oV.data(), d_V2, static_cast<size_t>(M) * sizeof(float2), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(oZn.data(), d_zn2, static_cast<size_t>(M) * sizeof(float2), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(oZs.data(), d_zs2, static_cast<size_t>(M) * sizeof(float2), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_spaused.data(), d_spaused, M * sizeof(uint8_t), cudaMemcpyDeviceToHost));
        for (int j = 0; j < M; ++j) {
            h_T[j] = static_cast<double>(oT[j].x) + static_cast<double>(oT[j].y);
            h_V[j] = static_cast<double>(oV[j].x) + static_cast<double>(oV[j].y);
            double zn = static_cast<double>(oZn[j].x) + static_cast<double>(oZn[j].y);
            double zs = static_cast<double>(oZs[j].x) + static_cast<double>(oZs[j].y);
            h_pnorm[j] = (h_V[j] > 1e-12) ? std::clamp(std::erfc(std::fabs(zn) * 0.7071067811865475244), 1e-300, 1.0) : 1.0;
            h_pspa[j]  = (h_V[j] > 1e-12) ? std::clamp(std::erfc(std::fabs(zs) * 0.7071067811865475244), 1e-300, 1.0) : 1.0;
        }
        cudaFree(d_xinv2); cudaFree(d_xres2); cudaFree(d_T2); cudaFree(d_V2); cudaFree(d_zn2); cudaFree(d_zs2);
    } else {
        gpu_single_var_score_spa_kernel<<<M, 128>>>(
            d_bits, d_maf, d_X, d_mu, d_W, d_res, d_XtWX_inv, d_Xtres,
            d_T, d_V, d_pnorm, d_pspa, d_spaused,
            N, C, gm.words_per_var, 0, M, out.null_model.var_ratio);
        CUDA_CHECK(cudaDeviceSynchronize());

        CUDA_CHECK(cudaMemcpy(h_T.data(), d_T, var_d_bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_V.data(), d_V, var_d_bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_pnorm.data(), d_pnorm, var_d_bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_pspa.data(), d_pspa, var_d_bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_spaused.data(), d_spaused, M * sizeof(uint8_t), cudaMemcpyDeviceToHost));
    }
    out.ms_step2_single = t_s2a.ms();

    out.var_res.resize(M);
    for (int j = 0; j < M; ++j) {
        out.var_res[j] = {j, h_T[j], h_V[j],
                          (h_V[j] > 1e-12) ? (h_T[j] / std::sqrt(h_V[j])) : 0.0,
                          h_pnorm[j], h_pspa[j], h_spaused[j] != 0u};
    }

    // Step 2B: Gene-Level Exact Sparse-Active GPU Score Covariance Phi + Parallel Exact SKAT-O / ACAT-V!
    if (G > 0) {
        std::vector<int> g_vs(G), g_ve(G), g_poff(G);
        size_t total_phi = 0;
        for (int g = 0; g < G; ++g) {
            g_vs[g] = gm.genes[g].var_start;
            g_ve[g] = gm.genes[g].var_end;
            g_poff[g] = static_cast<int>(total_phi);
            int m = g_ve[g] - g_vs[g];
            if (m > MAX_GENE_TILE) {
                throw std::runtime_error("Gene exceeds MAX_GENE_TILE=64 variants: " + gm.genes[g].name);
            }
            total_phi += static_cast<size_t>(m) * m;
        }

        Timer t_s2b_gpu;
        int *d_gvs = nullptr, *d_gve = nullptr, *d_gpoff = nullptr;
        double* d_phi = nullptr;
        CUDA_CHECK(cudaMalloc(&d_gvs, G * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_gve, G * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_gpoff, G * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_phi, total_phi * sizeof(double)));
        CUDA_CHECK(cudaMemcpy(d_gvs, g_vs.data(), G * sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_gve, g_ve.data(), G * sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_gpoff, g_poff.data(), G * sizeof(int), cudaMemcpyHostToDevice));

        gpu_gene_cov_kernel<<<G, 128>>>(
            d_bits, d_maf, d_X, d_W, d_XtWX_inv,
            d_gvs, d_gve, d_gpoff, d_phi,
            N, C, gm.words_per_var, G, out.null_model.var_ratio);
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<double> h_phi(total_phi);
        CUDA_CHECK(cudaMemcpy(h_phi.data(), d_phi, total_phi * sizeof(double), cudaMemcpyDeviceToHost));
        out.ms_step2_gene_gpu = t_s2b_gpu.ms();

        cudaFree(d_gvs); cudaFree(d_gve); cudaFree(d_gpoff); cudaFree(d_phi);

        Timer t_s2b_cpu;
        int nt = std::max(1, std::min(8, static_cast<int>(std::thread::hardware_concurrency())));
        finalize_genes_parallel(gm, out.var_res, g_poff, h_phi, out.gene_res, nt);
        out.ms_step2_gene_cpu = t_s2b_cpu.ms();
    }

    cudaFree(d_bits); cudaFree(d_maf); cudaFree(d_X); cudaFree(d_mu);
    cudaFree(d_W); cudaFree(d_res); cudaFree(d_XtWX_inv); cudaFree(d_Xtres);
    cudaFree(d_T); cudaFree(d_V); cudaFree(d_pnorm); cudaFree(d_pspa); cudaFree(d_spaused);

    out.ms_total = t_all.ms();
    return out;
}

// ============================================================================
// PUBLIC API: Exact Pure-CPU Reference Oracle (bit-exact verification & speedup baseline!)
// ============================================================================
PipelineRunResult run_skato_cpu_oracle(const GenoMatrix& gm,
                                       const NullModelResult& fixed_null,
                                       int n_threads) {
    Timer t_all;
    PipelineRunResult out;
    out.null_model = fixed_null;
    const int N = gm.n_samples;
    const int M = gm.n_variants;
    const int C = gm.n_cov;
    const int G = static_cast<int>(gm.genes.size());
    const double vr = fixed_null.var_ratio;

    std::vector<double> Xtres(C, 0.0);
    for (int i = 0; i < N; ++i) {
        const float* Xi = gm.X.data() + static_cast<size_t>(i) * C;
        for (int c = 0; c < C; ++c) Xtres[c] += Xi[c] * static_cast<double>(fixed_null.res[i]);
    }

    // Step 2A on CPU (exact same SAIGE-SPA equations!)
    Timer t_s2a;
    out.var_res.resize(M);
    auto var_worker = [&](int tid) {
        std::vector<double> gWX(C), beta(C);
        for (int j = tid; j < M; j += n_threads) {
            double maf = gm.variants[j].maf;
            double tot_T = 0.0, tot_V = 0.0;
            std::fill(gWX.begin(), gWX.end(), 0.0);
            for (int i = 0; i < N; ++i) {
                uint8_t gb = gm.get_g(j, i);
                if (gb != 0u) {
                    double g = (gb < 3u) ? static_cast<double>(gb) : (2.0 * maf);
                    double wi = static_cast<double>(fixed_null.W[i]);
                    tot_T += g * static_cast<double>(fixed_null.res[i]);
                    tot_V += g * g * wi;
                    const float* Xi = gm.X.data() + static_cast<size_t>(i) * C;
                    double gw = g * wi;
                    for (int c = 0; c < C; ++c) gWX[c] += gw * Xi[c];
                }
            }
            double proj_V = 0.0, proj_T = 0.0;
            for (int c = 0; c < C; ++c) {
                double bc = 0.0;
                for (int k = 0; k < C; ++k) bc += fixed_null.XtWX_inv[c * C + k] * gWX[k];
                beta[c] = bc;
                proj_V += gWX[c] * bc;
                proj_T += bc * Xtres[c];
            }
            double T_adj = tot_T - proj_T;
            double V0 = std::max(0.0, tot_V - proj_V);
            double V = vr * V0;
            double z = (V > 1e-12) ? (T_adj / std::sqrt(V)) : 0.0;
            double p_norm = (V > 1e-12) ? std::max(1e-300, std::erfc(std::fabs(z) * 0.7071067811865475244)) : 1.0;
            double p_spa = p_norm;
            bool spa_used = false;

            if (V0 > 1e-12 && std::fabs(z) > 2.0) {
                double q_target = T_adj / std::sqrt(vr);
                double t_cur = std::clamp(q_target / V0, -20.0, 20.0);
                double tlo = -50.0, thi = 50.0;
                bool has_lo = false, has_hi = false;
                double K_tot = 0.0, K2_tot = V0;
                for (int iter = 0; iter < 25; ++iter) {
                    K_tot = 0.0;
                    double K1_tot = 0.0;
                    K2_tot = 0.0;
                    for (int i = 0; i < N; ++i) {
                        uint8_t gb = gm.get_g(j, i);
                        double g = (gb < 3u) ? static_cast<double>(gb) : (2.0 * maf);
                        const float* Xi = gm.X.data() + static_cast<size_t>(i) * C;
                        double xb = 0.0;
                        for (int c = 0; c < C; ++c) xb += Xi[c] * beta[c];
                        double gt = g - xb;
                        double mui = static_cast<double>(fixed_null.mu[i]);
                        double tg = t_cur * gt;
                        double log_term, p_t;
                        if (tg >= 0.0) {
                            double em = std::exp(-tg);
                            double den = (1.0 - mui) * em + mui;
                            log_term = tg + std::log(std::max(den, 1e-300));
                            p_t = mui / std::max(den, 1e-300);
                        } else {
                            double ep = std::exp(tg);
                            double den = (1.0 - mui) + mui * ep;
                            log_term = std::log(std::max(den, 1e-300));
                            p_t = (mui * ep) / std::max(den, 1e-300);
                        }
                        K_tot += log_term - tg * mui;
                        K1_tot += gt * (p_t - mui);
                        K2_tot += gt * gt * p_t * (1.0 - p_t);
                    }
                    double diff = K1_tot - q_target;
                    if (diff < 0.0) { tlo = t_cur; has_lo = true; }
                    else            { thi = t_cur; has_hi = true; }
                    if (std::fabs(diff) <= 1e-8 * std::max(1.0, std::fabs(q_target))) break;
                    double t_new = (K2_tot > 1e-14) ? (t_cur - diff / K2_tot) : (0.5 * (tlo + thi));
                    if (has_lo && has_hi && (t_new <= tlo || t_new >= thi)) t_new = 0.5 * (tlo + thi);
                    t_new = std::clamp(t_new, -50.0, 50.0);
                    if (std::fabs(t_new - t_cur) < 1e-11) break;
                    t_cur = t_new;
                }
                double arg = 2.0 * (t_cur * q_target - K_tot);
                if (arg > 1e-14 && K2_tot > 1e-14 && std::fabs(t_cur) > 1e-10) {
                    double w = ((t_cur >= 0.0) ? 1.0 : -1.0) * std::sqrt(arg);
                    double v = t_cur * std::sqrt(K2_tot);
                    double ratio = v / w;
                    if (ratio > 1e-12 && ratio < 1e12) {
                        double z_spa = w + std::log(ratio) / w;
                        p_spa = std::clamp(std::erfc(std::fabs(z_spa) * 0.7071067811865475244), 1e-300, 1.0);
                        spa_used = true;
                    }
                }
            }
            out.var_res[j] = {j, T_adj, V, z, p_norm, p_spa, spa_used};
        }
    };

    if (n_threads <= 1) {
        var_worker(0);
    } else {
        std::vector<std::thread> ths;
        for (int t = 0; t < n_threads; ++t) ths.emplace_back(var_worker, t);
        for (auto& th : ths) th.join();
    }
    out.ms_step2_single = t_s2a.ms();

    // Step 2B Gene Covariance on CPU
    Timer t_s2b;
    std::vector<int> g_poff(G);
    size_t total_phi = 0;
    for (int g = 0; g < G; ++g) {
        g_poff[g] = static_cast<int>(total_phi);
        int m = gm.genes[g].var_end - gm.genes[g].var_start;
        total_phi += static_cast<size_t>(m) * m;
    }
    std::vector<double> all_phi(total_phi, 0.0);

    auto cov_worker = [&](int tid) {
        std::vector<int> nz_idx;
        std::vector<double> nz_val;
        for (int g = tid; g < G; g += n_threads) {
            int vs = gm.genes[g].var_start;
            int m = gm.genes[g].var_end - vs;
            if (m <= 0) continue;
            std::vector<double> GtWG(m * m, 0.0), GtWX(m * C, 0.0);
            nz_idx.reserve(m); nz_val.reserve(m);
            for (int i = 0; i < N; ++i) {
                nz_idx.clear(); nz_val.clear();
                for (int a = 0; a < m; ++a) {
                    uint8_t gb = gm.get_g(vs + a, i);
                    if (gb != 0u) {
                        nz_idx.push_back(a);
                        nz_val.push_back((gb < 3u) ? static_cast<double>(gb) : (2.0 * gm.variants[vs + a].maf));
                    }
                }
                if (nz_idx.empty()) continue;
                double wi = static_cast<double>(fixed_null.W[i]);
                const float* Xi = gm.X.data() + static_cast<size_t>(i) * C;
                for (size_t p = 0; p < nz_idx.size(); ++p) {
                    int a = nz_idx[p];
                    double gwa = nz_val[p] * wi;
                    for (int c = 0; c < C; ++c) GtWX[a * C + c] += gwa * Xi[c];
                    for (size_t q = p; q < nz_idx.size(); ++q) {
                        GtWG[a * m + nz_idx[q]] += gwa * nz_val[q];
                    }
                }
            }
            double* dst = all_phi.data() + g_poff[g];
            for (int a = 0; a < m; ++a) {
                for (int b = 0; b < m; ++b) {
                    int lo = std::min(a, b), hi = std::max(a, b);
                    double proj = 0.0;
                    for (int c = 0; c < C; ++c) {
                        double tmp = 0.0;
                        for (int k = 0; k < C; ++k) tmp += fixed_null.XtWX_inv[c * C + k] * GtWX[b * C + k];
                        proj += GtWX[a * C + c] * tmp;
                    }
                    dst[a * m + b] = vr * (GtWG[lo * m + hi] - proj);
                }
            }
        }
    };
    if (n_threads <= 1) cov_worker(0);
    else {
        std::vector<std::thread> ths;
        for (int t = 0; t < n_threads; ++t) ths.emplace_back(cov_worker, t);
        for (auto& th : ths) th.join();
    }
    out.ms_step2_gene_gpu = t_s2b.ms();

    Timer t_s2b_cpu;
    finalize_genes_parallel(gm, out.var_res, g_poff, all_phi, out.gene_res, n_threads);
    out.ms_step2_gene_cpu = t_s2b_cpu.ms();
    out.ms_total = t_all.ms();
    return out;
}

} // namespace skato
