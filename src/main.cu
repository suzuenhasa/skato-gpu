#include "common.hpp"
#include "geno_io.hpp"
#include "skato_gpu_engine.cuh"
#include "stats_math.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace skato;

static void print_usage() {
    std::printf(
        "skato-gpu: Zero-dependency CUDA Biobank SAIGE-SPA + Rare-Variant SKAT-O Engine\n"
        "Usage:\n"
        "  skato-gpu selftest\n"
        "  skato-gpu biobank-bench [--n-samples 50000] [--n-genes 2000] [--vars-per-gene 50]\n"
        "                          [--n-grm 1000] [--prevalence 0.005] [--tau 0.5]\n"
        "                          [--out-dir results/biobank]\n"
        "  skato-gpu real-1kg      --igref <1kg_chr22.igref> [--prevalence 0.02] [--out-dir results/1kg]\n");
}

static void print_gpu_banner() {
    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    size_t free_b = 0, total_b = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
    std::printf("[skato-gpu] GPU: %s (SM %d.%d, %d SMs, %.2f / %.2f GB VRAM free)\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount,
                static_cast<double>(free_b) / (1024.0 * 1024.0 * 1024.0),
                static_cast<double>(total_b) / (1024.0 * 1024.0 * 1024.0));
}

static double median_lambda_gc(const std::vector<double>& pvals) {
    std::vector<double> chisq;
    chisq.reserve(pvals.size());
    for (double p : pvals) {
        if (p > 0.0 && p < 1.0) {
            double z = inv_norm_cdf_upper(0.5 * p);
            chisq.push_back(z * z);
        }
    }
    if (chisq.empty()) return 1.0;
    std::sort(chisq.begin(), chisq.end());
    double med = chisq[chisq.size() / 2];
    return med / 0.454936423119572; // median of chi^2_1
}

static int cmd_selftest(const CliArgs& args) {
    bool use_hilo = (args.get("precision", "fp64") == "hilo");
    print_gpu_banner();
    std::printf("[selftest:%s] Simulating N=6,000 x M=1,500 (60 genes x 25 rare vars, 1:100 case:control) + GPU vs CPU oracle...\n",
                use_hilo ? "hilo" : "fp64");
    GenoMatrix gm = simulate_biobank_cohort(6000, 60, 25, 400, 0.01, 0.4, true, 42);

    PipelineRunResult gpu = run_skato_gpu_pipeline(gm, true, 6, 20, use_hilo);
    PipelineRunResult cpu1 = run_skato_cpu_oracle(gm, gpu.null_model, 1);
    PipelineRunResult cpu8 = run_skato_cpu_oracle(gm, gpu.null_model, 8);

    double max_T_diff = 0.0, max_p_log_diff = 0.0, max_gene_log_diff = 0.0;
    int n_spa = 0;
    for (size_t j = 0; j < gpu.var_res.size(); ++j) {
        max_T_diff = std::max(max_T_diff, std::fabs(gpu.var_res[j].score_T - cpu1.var_res[j].score_T));
        double lp_g = -std::log10(std::max(1e-300, gpu.var_res[j].p_spa));
        double lp_c = -std::log10(std::max(1e-300, cpu1.var_res[j].p_spa));
        max_p_log_diff = std::max(max_p_log_diff, std::fabs(lp_g - lp_c));
        if (gpu.var_res[j].spa_used) ++n_spa;
    }
    for (size_t g = 0; g < gpu.gene_res.size(); ++g) {
        double lg = -std::log10(std::max(1e-300, gpu.gene_res[g].p_skato_spa));
        double lc = -std::log10(std::max(1e-300, cpu1.gene_res[g].p_skato_spa));
        max_gene_log_diff = std::max(max_gene_log_diff, std::fabs(lg - lc));
    }

    double gpu_s2 = gpu.ms_step2_single + gpu.ms_step2_gene_gpu;
    double cpu1_s2 = cpu1.ms_step2_single + cpu1.ms_step2_gene_gpu;
    double cpu8_s2 = cpu8.ms_step2_single + cpu8.ms_step2_gene_gpu;

    std::printf("  Step 1 GLMM:  tau=%.4f, var_ratio=%.4f (%d PQL iters, %d PCG iters, %.1f ms)\n",
                gpu.null_model.tau, gpu.null_model.var_ratio,
                gpu.null_model.n_pql_iters, gpu.null_model.total_pcg_iters, gpu.ms_step1);
    std::printf("  SPA triggered:%d / %zu variants\n", n_spa, gpu.var_res.size());
    std::printf("  GPU vs CPU max |dT|:           %.3e\n", max_T_diff);
    std::printf("  GPU vs CPU max |d(-log10 p)|:  %.3e (single-var SPA), %.3e (gene SKAT-O)\n",
                max_p_log_diff, max_gene_log_diff);
    std::printf("  Step 2 GPU kernels: %.2f ms (SPA=%.2f ms, GeneCov=%.2f ms)\n",
                gpu_s2, gpu.ms_step2_single, gpu.ms_step2_gene_gpu);
    std::printf("  Step 2 CPU 1-thread:%.2f ms (%.1fx GPU speedup)\n", cpu1_s2, cpu1_s2 / std::max(0.01, gpu_s2));
    std::printf("  Step 2 CPU 8-thread:%.2f ms (%.1fx GPU speedup)\n", cpu8_s2, cpu8_s2 / std::max(0.01, gpu_s2));

    bool ok = (max_T_diff < 1e-3 && max_p_log_diff < 1e-3 && max_gene_log_diff < 1e-3);
    std::printf("[selftest] Overall: %s\n", ok ? "ALL TESTS PASSED!" : "FAILED!");
    return ok ? 0 : 1;
}

static void save_and_summarize(const GenoMatrix& gm,
                               const PipelineRunResult& res,
                               const std::string& out_dir,
                               const std::string& tag) {
    fs::create_directories(out_dir);

    std::vector<double> null_p_norm, null_p_spa;
    std::vector<double> null_gene_norm, null_gene_spa;
    int fp_var_norm_1e4 = 0, fp_var_spa_1e4 = 0, fp_var_norm_1e3 = 0, fp_var_spa_1e3 = 0;
    int fp_gene_norm_1e3 = 0, fp_gene_spa_1e3 = 0;
    int tp_gene_skato = 0, tp_gene_burden = 0, tp_gene_skat = 0, n_causal_genes = 0;
    int n_null_vars = 0, n_null_genes = 0;

    // Write per-variant summary (sample null + all causal/tail for QQ plot!)
    {
        std::ofstream vf(out_dir + "/" + tag + "_variants.tsv");
        vf << "var_id\tgene_id\tis_causal\tmaf\tmac\tz_norm\tp_norm\tp_spa\tspa_used\n";
        for (int j = 0; j < gm.n_variants; ++j) {
            const auto& vm = gm.variants[j];
            const auto& vr = res.var_res[j];
            bool is_causal = (vm.gene_id >= 0 && gm.genes[vm.gene_id].is_causal);
            if (!is_causal && vm.gene_id >= 0) {
                ++n_null_vars;
                null_p_norm.push_back(vr.p_norm);
                null_p_spa.push_back(vr.p_spa);
                if (vr.p_norm < 1e-3) ++fp_var_norm_1e3;
                if (vr.p_spa  < 1e-3) ++fp_var_spa_1e3;
                if (vr.p_norm < 1e-4) ++fp_var_norm_1e4;
                if (vr.p_spa  < 1e-4) ++fp_var_spa_1e4;
            }
            vf << j << '\t' << vm.gene_id << '\t' << (is_causal ? 1 : 0) << '\t'
               << vm.maf << '\t' << vm.mac << '\t' << vr.z_norm << '\t'
               << vr.p_norm << '\t' << vr.p_spa << '\t' << (vr.spa_used ? 1 : 0) << '\n';
        }
    }

    // Write per-gene SKAT-O / Burden / SKAT / ACAT-V results
    const double bonf = 0.05 / std::max(1, static_cast<int>(gm.genes.size()));
    {
        std::ofstream gf(out_dir + "/" + tag + "_genes.tsv");
        gf << "gene_id\tname\tn_vars\tis_causal\tmode\tp_burden_norm\tp_skat_norm\tp_skato_norm\tp_burden_spa\tp_skat_spa\tp_skato_spa\tp_acatv_spa\tbest_rho\n";
        for (size_t g = 0; g < gm.genes.size(); ++g) {
            const auto& gs = gm.genes[g];
            const auto& gr = res.gene_res[g];
            if (gs.is_causal) {
                ++n_causal_genes;
                if (gr.p_skato_spa  < bonf) ++tp_gene_skato;
                if (gr.p_burden_spa < bonf) ++tp_gene_burden;
                if (gr.p_skat_spa   < bonf) ++tp_gene_skat;
            } else {
                ++n_null_genes;
                null_gene_norm.push_back(gr.p_skato_norm);
                null_gene_spa.push_back(gr.p_skato_spa);
                if (gr.p_skato_norm < 1e-3) ++fp_gene_norm_1e3;
                if (gr.p_skato_spa  < 1e-3) ++fp_gene_spa_1e3;
            }
            gf << g << '\t' << gs.name << '\t' << gr.n_vars << '\t' << (gs.is_causal ? 1 : 0) << '\t'
               << gs.causal_mode << '\t'
               << gr.p_burden_norm << '\t' << gr.p_skat_norm << '\t' << gr.p_skato_norm << '\t'
               << gr.p_burden_spa << '\t' << gr.p_skat_spa << '\t' << gr.p_skato_spa << '\t'
               << gr.p_acatv_spa << '\t' << gr.best_rho << '\n';
        }
    }

    int n_cases = 0;
    for (float yi : gm.y) if (yi > 0.5f) ++n_cases;
    double gpu_compute_ms = res.ms_step2_single + res.ms_step2_gene_gpu;
    double genos = static_cast<double>(gm.n_samples) * static_cast<double>(gm.n_variants);

    std::printf("\n=== skato-gpu Summary [%s] ===\n", tag.c_str());
    std::printf("  Cohort:               N=%d (%d cases / %d controls, 1:%.0f), M=%d variants (%.2fB genos), G=%zu genes\n",
                gm.n_samples, n_cases, gm.n_samples - n_cases,
                static_cast<double>(gm.n_samples - n_cases) / std::max(1, n_cases),
                gm.n_variants, genos * 1e-9, gm.genes.size());
    std::printf("  Step 1 PCG GLMM:      tau=%.4f, var_ratio=%.4f (%d PQL, %d PCG iters, %.1f ms)\n",
                res.null_model.tau, res.null_model.var_ratio,
                res.null_model.n_pql_iters, res.null_model.total_pcg_iters, res.ms_step1);
    std::printf("  VRAM footprint:       %.2f MB (2-bit packed genotypes + null model)\n",
                static_cast<double>(res.vram_bytes) / (1024.0 * 1024.0));
    std::printf("  Timing breakdown:\n");
    std::printf("    Upload H2D:         %.1f ms\n", res.ms_upload);
    std::printf("    Step 2A GPU SPA:    %.1f ms (%.2f B genos/s)\n",
                res.ms_step2_single, genos / (res.ms_step2_single * 1e6));
    std::printf("    Step 2B GPU Cov:    %.1f ms\n", res.ms_step2_gene_gpu);
    std::printf("    Step 2B CPU SKAT-O: %.1f ms (8-core exact Davies/Lee)\n", res.ms_step2_gene_cpu);
    std::printf("    Step 2 GPU total:   %.1f ms | Full Pipeline Wall: %.2f s\n",
                gpu_compute_ms, res.ms_total * 1e-3);
    std::printf("  Type I Error Calibration (Null variants=%d, Null genes=%d):\n", n_null_vars, n_null_genes);
    std::printf("    Single-var Naive Normal: lambda_GC=%.3f | FP@1e-3=%.3f%% (%d) | FP@1e-4=%.4f%% (%d)\n",
                median_lambda_gc(null_p_norm),
                100.0 * fp_var_norm_1e3 / std::max(1, n_null_vars), fp_var_norm_1e3,
                100.0 * fp_var_norm_1e4 / std::max(1, n_null_vars), fp_var_norm_1e4);
    std::printf("    Single-var GPU SAIGE-SPA:lambda_GC=%.3f | FP@1e-3=%.3f%% (%d) | FP@1e-4=%.4f%% (%d)\n",
                median_lambda_gc(null_p_spa),
                100.0 * fp_var_spa_1e3 / std::max(1, n_null_vars), fp_var_spa_1e3,
                100.0 * fp_var_spa_1e4 / std::max(1, n_null_vars), fp_var_spa_1e4);
    std::printf("    Gene SKAT-O Naive vs SPA:FP@1e-3 = %d (%.2f%%) -> %d (%.2f%%) | lambda_GC = %.3f -> %.3f\n",
                fp_gene_norm_1e3, 100.0 * fp_gene_norm_1e3 / std::max(1, n_null_genes),
                fp_gene_spa_1e3, 100.0 * fp_gene_spa_1e3 / std::max(1, n_null_genes),
                median_lambda_gc(null_gene_norm), median_lambda_gc(null_gene_spa));
    if (n_causal_genes > 0) {
        std::printf("  Causal Gene Power (Bonferroni p < %.2e):\n", bonf);
        std::printf("    SKAT-O (SPA): %d/%d | Burden (SPA): %d/%d | SKAT (SPA): %d/%d\n",
                    tp_gene_skato, n_causal_genes, tp_gene_burden, n_causal_genes, tp_gene_skat, n_causal_genes);
    }
}

static int cmd_biobank_bench(const CliArgs& args) {
    print_gpu_banner();
    int n_samples = args.get_i("n-samples", 50000);
    int n_genes = args.get_i("n-genes", 2000);
    int vpg = args.get_i("vars-per-gene", 50);
    int n_grm = args.get_i("n-grm", 1000);
    double prev = args.get_d("prevalence", 0.005); // 1:200 case:control!
    double tau = args.get_d("tau", 0.5);
    std::string out_dir = args.get("out-dir", "results/biobank");
    bool run_cpu_sub = (args.get_i("cpu-bench", 1) != 0);

    bool use_hilo = (args.get("precision", "fp64") == "hilo");
    GenoMatrix gm = simulate_biobank_cohort(n_samples, n_genes, vpg, n_grm, prev, tau, true, 42);
    PipelineRunResult gpu = run_skato_gpu_pipeline(gm, true, 6, 25, use_hilo);
    save_and_summarize(gm, gpu, out_dir, "biobank");

    // Apples-to-apples CPU timing on exact same N=50,000 samples (first 100 genes = 5,000 rare variants, scaled x20!)
    if (run_cpu_sub) {
        int sub_genes = std::min(100, n_genes);
        GenoMatrix sub;
        sub.n_samples = gm.n_samples;
        sub.words_per_var = gm.words_per_var;
        sub.n_cov = gm.n_cov;
        sub.y = gm.y;
        sub.X = gm.X;
        int sub_M = sub_genes * vpg;
        sub.n_variants = sub_M;
        sub.variants.assign(gm.variants.begin(), gm.variants.begin() + sub_M);
        sub.genes.assign(gm.genes.begin(), gm.genes.begin() + sub_genes);
        sub.bits.assign(gm.bits.begin(), gm.bits.begin() + static_cast<size_t>(sub_M) * gm.words_per_var);

        PipelineRunResult cpu8 = run_skato_cpu_oracle(sub, gpu.null_model, 8);
        PipelineRunResult cpu1 = run_skato_cpu_oracle(sub, gpu.null_model, 1);
        double scale = static_cast<double>(gm.n_variants) / static_cast<double>(sub_M);
        double est_cpu1_s2 = (cpu1.ms_step2_single + cpu1.ms_step2_gene_gpu) * scale;
        double est_cpu8_s2 = (cpu8.ms_step2_single + cpu8.ms_step2_gene_gpu) * scale;
        double gpu_s2 = gpu.ms_step2_single + gpu.ms_step2_gene_gpu;
        std::printf("\n  CPU Oracle Speedup (exact N=%d, measured on %d vars & scaled %.1fx to %d vars):\n",
                    n_samples, sub_M, scale, gm.n_variants);
        std::printf("    CPU 1-thread Step 2: %.1f s (%.1fx GPU speedup vs %.2f s GPU)\n",
                    est_cpu1_s2 * 1e-3, est_cpu1_s2 / std::max(0.1, gpu_s2), gpu_s2 * 1e-3);
        std::printf("    CPU 8-thread Step 2: %.1f s (%.1fx GPU speedup vs %.2f s GPU)\n",
                    est_cpu8_s2 * 1e-3, est_cpu8_s2 / std::max(0.1, gpu_s2), gpu_s2 * 1e-3);
    }
    return 0;
}

static int cmd_real_1kg(const CliArgs& args) {
    std::string igref = args.get("igref");
    if (igref.empty()) {
        std::fprintf(stderr, "Usage: skato-gpu real-1kg --igref <1kg_chr22.igref> [--prevalence 0.02] [--out-dir results/1kg]\n");
        return 1;
    }
    double prev = args.get_d("prevalence", 0.02);
    std::string out_dir = args.get("out-dir", "results/1kg");

    print_gpu_banner();
    bool use_hilo = (args.get("precision", "fp64") == "hilo");
    GenoMatrix gm = load_real_1kg_igref_cohort(igref, prev, true, 101);
    PipelineRunResult gpu = run_skato_gpu_pipeline(gm, true, 6, 25, use_hilo);
    save_and_summarize(gm, gpu, out_dir, "real1kg_chr22");

    PipelineRunResult cpu8 = run_skato_cpu_oracle(gm, gpu.null_model, 8);
    double gpu_s2 = gpu.ms_step2_single + gpu.ms_step2_gene_gpu;
    double cpu8_s2 = cpu8.ms_step2_single + cpu8.ms_step2_gene_gpu;
    std::printf("  Real 1000G chr22 8-thread CPU Step 2: %.1f ms -> %.1fx GPU speedup!\n",
                cpu8_s2, cpu8_s2 / std::max(0.1, gpu_s2));
    return 0;
}

int main(int argc, char** argv) {
    try {
        CliArgs args = CliArgs::parse(argc, argv);
        if (args.cmd.empty() || args.cmd == "--help" || args.cmd == "-h") {
            print_usage();
            return 0;
        }
        if (args.cmd == "selftest") return cmd_selftest(args);
        if (args.cmd == "biobank-bench") return cmd_biobank_bench(args);
        if (args.cmd == "real-1kg") return cmd_real_1kg(args);
        std::fprintf(stderr, "Unknown command: %s\n", args.cmd.c_str());
        print_usage();
        return 1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ERROR: %s\n", e.what());
        return 1;
    }
}
