#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace skato {

struct VariantMeta {
    int chrom = 1;
    int64_t pos = 0;
    std::string id;
    int gene_id = -1; // -1 if intergenic / GRM-only
    float maf = 0.0f;
    float mac = 0.0f;
    float weight = 1.0f; // Beta(MAF; 1, 25) SKAT-O weight
};

struct GeneSet {
    int gene_id = 0;
    std::string name;
    int var_start = 0; // inclusive index in variants
    int var_end = 0;   // exclusive index in variants
    bool is_causal = false;
    std::string causal_mode; // "null", "burden", "skat"
};

// Ultra-compact 2-bit packed variant-major genotype matrix:
//   bits[j * words_per_var + (i >> 4)] bits [(i&15)*2 .. +1] = genotype g in {0, 1, 2, 3=missing}
// For N = 50,000, M = 100,000 (5 billion genotypes): only 1.25 GB!
struct GenoMatrix {
    int n_samples = 0;
    int n_variants = 0;
    int words_per_var = 0; // (n_samples + 15) / 16
    std::vector<VariantMeta> variants;
    std::vector<GeneSet> genes;
    std::vector<uint32_t> bits; // [n_variants * words_per_var]

    // Phenotype (binary 0/1) & covariates X [n_samples * n_cov] (col 0 = intercept 1.0, cols 1.. = PCs/age/sex)
    int n_cov = 0;
    std::vector<float> y; // [n_samples]
    std::vector<float> X; // [n_samples * n_cov] (row-major: sample i, cov k -> X[i * n_cov + k])

    // Optional subset of common variant indices for Step-1 Matrix-Free GRM PCG
    std::vector<int> grm_var_ids;

    inline uint8_t get_g(int j, int i) const {
        return static_cast<uint8_t>((bits[static_cast<size_t>(j) * words_per_var + (i >> 4)] >> ((i & 15) << 1)) & 3u);
    }
    inline void set_g(int j, int i, uint8_t g) {
        size_t idx = static_cast<size_t>(j) * words_per_var + (i >> 4);
        int sh = (i & 15) << 1;
        bits[idx] = (bits[idx] & ~(3u << sh)) | (static_cast<uint32_t>(g & 3u) << sh);
    }
};

// Generate biobank-scale cohort (e.g. N=50,000 x M=100,000 rare+common variants, 2,000 genes)
// with realistic population stratification (3 ancestries), cryptic relatedness (1st/2nd-degree families),
// ultra-imbalanced binary trait (e.g. 1:200 or 1:500 case:control), and optional planted causal genes!
GenoMatrix simulate_biobank_cohort(int n_samples,
                                   int n_genes,
                                   int vars_per_gene,
                                   int n_grm_common,
                                   double prevalence,
                                   double heritability_tau,
                                   bool plant_causal,
                                   uint64_t seed = 42);

// Load real 1000 Genomes Phase 3 chr22 genotypes from impute-gpu's .igref binary (2,304 samples x 218K SNPs)
// grouped into physical gene-sized windows, with ultra-imbalanced binary trait for real-LD validation!
GenoMatrix load_real_1kg_igref_cohort(const std::string& igref_path,
                                      double prevalence,
                                      bool plant_causal,
                                      uint64_t seed = 101);

} // namespace skato
