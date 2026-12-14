#pragma once

#include "geno_io.hpp"
#include "stats_math.hpp"
#include <vector>

namespace skato {

struct NullModelResult {
    int n_samples = 0;
    int n_cov = 0;
    double tau = 0.0;            // estimated variance component (heritability on liability/logit scale)
    double var_ratio = 1.0;      // SAIGE variance ratio r = (g~^T P g~) / (g~^T W g~)
    int n_pql_iters = 0;
    int total_pcg_iters = 0;
    std::vector<double> alpha;   // [n_cov] fixed-effect coefficients
    std::vector<float> mu;       // [n_samples] fitted null probabilities
    std::vector<float> W;        // [n_samples] null weights mu*(1-mu)
    std::vector<float> res;      // [n_samples] residuals y - mu
    std::vector<double> XtWX_inv;// [n_cov * n_cov] inverse covariate Fisher info
    double ms_step1 = 0.0;
};

struct VariantAssocResult {
    int var_id = 0;
    double score_T = 0.0;
    double var_V = 0.0;
    double z_norm = 0.0;
    double p_norm = 1.0;
    double p_spa = 1.0;
    bool spa_used = false;
};

struct GeneAssocResult {
    int gene_id = 0;
    int n_vars = 0;
    double p_burden_norm = 1.0;
    double p_skat_norm = 1.0;
    double p_skato_norm = 1.0;
    double p_burden_spa = 1.0;
    double p_skat_spa = 1.0;
    double p_skato_spa = 1.0;
    double p_acatv_spa = 1.0;
    double best_rho = 0.0;
};

struct PipelineRunResult {
    NullModelResult null_model;
    std::vector<VariantAssocResult> var_res;
    std::vector<GeneAssocResult> gene_res;
    double ms_upload = 0.0;
    double ms_step1 = 0.0;
    double ms_step2_single = 0.0;
    double ms_step2_gene_gpu = 0.0;
    double ms_step2_gene_cpu = 0.0;
    double ms_total = 0.0;
    size_t vram_bytes = 0;
};

// Full GPU SAIGE-SPA + SAIGE-GENE/SKAT-O pipeline (Step 1 Matrix-Free PCG GLMM + Step 2 Single-Var SPA + Gene SKAT-O)
PipelineRunResult run_skato_gpu_pipeline(const GenoMatrix& gm,
                                         bool fit_grm_glmm = true,
                                         int max_pql_iters = 8,
                                         int n_var_ratio_snps = 25,
                                         bool use_hilo = false);

// Exact Pure-CPU Reference Oracle (1 thread or multi-thread) for bit-exact verification & speedup benchmarking!
PipelineRunResult run_skato_cpu_oracle(const GenoMatrix& gm,
                                       const NullModelResult& fixed_null,
                                       int n_threads = 1);

} // namespace skato
