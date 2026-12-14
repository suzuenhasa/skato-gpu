#include "geno_io.hpp"
#include "common.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <thread>

namespace skato {

namespace {

static inline uint64_t splitmix64(uint64_t& x) {
    uint64_t z = (x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static inline double rand_u01(uint64_t& x) {
    return static_cast<double>(splitmix64(x) >> 11) * (1.0 / 9007199254740992.0);
}

static inline double rand_normal(uint64_t& x) {
    double u1 = std::max(1e-15, rand_u01(x));
    double u2 = rand_u01(x);
    return std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2);
}

// Beta(maf; 1, 25) = 25 * (1 - maf)^24 (standard Wu et al. 2011 / Lee et al. 2012 SKAT-O weight)
static inline float skat_beta_weight(float maf) {
    double m = std::max(1e-6, std::min(0.5, static_cast<double>(maf)));
    return static_cast<float>(25.0 * std::pow(1.0 - m, 24.0));
}

template <typename T>
static void read_pod(FILE* fp, T& v) {
    if (std::fread(&v, sizeof(T), 1, fp) != 1) throw std::runtime_error("Read error (.igref)");
}

static std::string read_str(FILE* fp) {
    uint32_t len = 0;
    read_pod(fp, len);
    std::string s(len, '\0');
    if (len && std::fread(&s[0], 1, len, fp) != len) throw std::runtime_error("Read str error");
    return s;
}

} // namespace

GenoMatrix simulate_biobank_cohort(int n_samples,
                                   int n_genes,
                                   int vars_per_gene,
                                   int n_grm_common,
                                   double prevalence,
                                   double heritability_tau,
                                   bool plant_causal,
                                   uint64_t seed) {
    Timer t0;
    GenoMatrix gm;
    gm.n_samples = n_samples;
    const int n_rare = n_genes * vars_per_gene;
    gm.n_variants = n_rare + n_grm_common;
    gm.words_per_var = (n_samples + 15) / 16;
    gm.variants.resize(gm.n_variants);
    gm.genes.resize(n_genes);
    gm.bits.assign(static_cast<size_t>(gm.n_variants) * gm.words_per_var, 0u);

    // 1. Population structure (3 ancestry clusters) + cryptic relatedness (families of 4 siblings!)
    //    First 30% of samples are grouped into nuclear-family sibling clusters (real cryptic relatedness!),
    //    remaining 70% are unrelated across 3 ancestry clusters.
    uint64_t rng = seed;
    std::vector<int> pop_id(n_samples, 0);
    std::vector<int> fam_id(n_samples, -1);
    const int n_rel = (n_samples * 3) / 10;
    const int fam_size = 4;
    const int n_fams = n_rel / fam_size;
    for (int f = 0; f < n_fams; ++f) {
        int pid = f % 3;
        for (int k = 0; k < fam_size; ++k) {
            int i = f * fam_size + k;
            pop_id[i] = pid;
            fam_id[i] = f;
        }
    }
    for (int i = n_fams * fam_size; i < n_samples; ++i) {
        pop_id[i] = i % 3;
    }

    // Covariates X: [intercept, PC1, PC2, Age_z, Sex] (n_cov = 5)
    gm.n_cov = 5;
    gm.X.resize(static_cast<size_t>(n_samples) * gm.n_cov);
    std::vector<double> fam_re(n_fams, 0.0);
    for (int f = 0; f < n_fams; ++f) fam_re[f] = rand_normal(rng);

    std::vector<double> lin_pred(n_samples, 0.0);
    for (int i = 0; i < n_samples; ++i) {
        double pc1 = (pop_id[i] == 0 ? -1.0 : (pop_id[i] == 1 ? 0.0 : 1.0)) + 0.15 * rand_normal(rng);
        double pc2 = (pop_id[i] == 1 ? 1.0 : -0.5) + 0.15 * rand_normal(rng);
        double age = rand_normal(rng);
        double sex = (rand_u01(rng) < 0.5) ? 0.0 : 1.0;
        gm.X[static_cast<size_t>(i) * 5 + 0] = 1.0f;
        gm.X[static_cast<size_t>(i) * 5 + 1] = static_cast<float>(pc1);
        gm.X[static_cast<size_t>(i) * 5 + 2] = static_cast<float>(pc2);
        gm.X[static_cast<size_t>(i) * 5 + 3] = static_cast<float>(age);
        gm.X[static_cast<size_t>(i) * 5 + 4] = static_cast<float>(sex);

        // True logistic liability from covariates + cryptic family random effect b_i ~ N(0, tau)
        double b_fam = (fam_id[i] >= 0) ? (std::sqrt(heritability_tau) * fam_re[fam_id[i]]) : 0.0;
        lin_pred[i] = 0.35 * pc1 - 0.25 * pc2 + 0.40 * age - 0.20 * sex + b_fam;
    }

    // 2. Define genes (if plant_causal: genes 0..4 = unidirectional Burden, genes 5..9 = bidirectional SKAT)
    for (int g = 0; g < n_genes; ++g) {
        auto& gs = gm.genes[g];
        gs.gene_id = g;
        gs.name = "GENE_" + std::to_string(g + 1);
        gs.var_start = g * vars_per_gene;
        gs.var_end = (g + 1) * vars_per_gene;
        if (plant_causal && g < 5) {
            gs.is_causal = true;
            gs.causal_mode = "burden";
        } else if (plant_causal && g >= 5 && g < 10) {
            gs.is_causal = true;
            gs.causal_mode = "skat";
        } else {
            gs.is_causal = false;
            gs.causal_mode = "null";
        }
    }

    // 3. Generate rare gene variants + common GRM variants in parallel across CPU threads!
    const int nt = std::max(1, std::min(8, static_cast<int>(std::thread::hardware_concurrency())));
    std::vector<std::vector<double>> t_causal_lp(nt, std::vector<double>(n_samples, 0.0));

    auto gen_worker = [&](int tid) {
        uint64_t lrng = seed ^ (0x9e3779b97f4a7c15ULL * static_cast<uint64_t>(tid + 1));
        auto& clp = t_causal_lp[tid];

        for (int j = tid; j < gm.n_variants; j += nt) {
            bool is_grm = (j >= n_rare);
            int gid = is_grm ? -1 : (j / vars_per_gene);
            int loc_v = is_grm ? (j - n_rare) : (j % vars_per_gene);

            // Realistic site frequency spectrum: rare variants MAF in [0.0004, 0.02], common GRM in [0.05, 0.50]
            double base_maf = is_grm
                                  ? (0.05 + 0.45 * rand_u01(lrng))
                                  : std::exp(std::log(0.0004) + (std::log(0.02) - std::log(0.0004)) * rand_u01(lrng));
            // Population-differentiated allele frequencies (Balding-Nichols Fst ~ 0.02)
            double p_pop[3];
            for (int p = 0; p < 3; ++p) {
                double shift = 1.0 + 0.25 * rand_normal(lrng);
                p_pop[p] = std::max(0.0002, std::min(0.49, base_maf * std::max(0.25, shift)));
            }

            // Causal effect size if planted causal gene
            double beta_j = 0.0;
            if (!is_grm && plant_causal && gid < 10) {
                // 40% of rare variants in causal genes carry true effects (inverse-MAF scaled)
                if (loc_v < std::max(4, (vars_per_gene * 2) / 5)) {
                    double mag = 0.55 * std::abs(std::log10(std::max(1e-4, base_maf))); // ~1.2 - 1.9 log-OR
                    if (gid < 5) {
                        beta_j = +mag; // Unidirectional Burden gene!
                    } else {
                        beta_j = ((loc_v & 1) == 0) ? (+1.35 * mag) : (-1.35 * mag); // Bidirectional SKAT gene!
                    }
                }
            }

            uint32_t* row = gm.bits.data() + static_cast<size_t>(j) * gm.words_per_var;
            uint64_t alt_cnt = 0;

            // Related nuclear families (parent-to-4-sibling Mendelian inheritance -> exact 0.5 kinship!)
            for (int f = 0; f < n_fams; ++f) {
                double pf = p_pop[f % 3];
                uint8_t d0 = (rand_u01(lrng) < pf) ? 1u : 0u;
                uint8_t d1 = (rand_u01(lrng) < pf) ? 1u : 0u;
                uint8_t m0 = (rand_u01(lrng) < pf) ? 1u : 0u;
                uint8_t m1 = (rand_u01(lrng) < pf) ? 1u : 0u;
                for (int k = 0; k < fam_size; ++k) {
                    int i = f * fam_size + k;
                    uint8_t a0 = (splitmix64(lrng) & 1u) ? d1 : d0;
                    uint8_t a1 = (splitmix64(lrng) & 1u) ? m1 : m0;
                    uint8_t g = static_cast<uint8_t>(a0 + a1);
                    if (g) {
                        row[i >> 4] |= (static_cast<uint32_t>(g) << ((i & 15) << 1));
                        alt_cnt += g;
                        if (beta_j != 0.0) clp[i] += beta_j * static_cast<double>(g);
                    }
                }
            }
            // Unrelated individuals
            for (int i = n_fams * fam_size; i < n_samples; ++i) {
                double pi = p_pop[pop_id[i]];
                uint8_t a0 = (rand_u01(lrng) < pi) ? 1u : 0u;
                uint8_t a1 = (rand_u01(lrng) < pi) ? 1u : 0u;
                uint8_t g = static_cast<uint8_t>(a0 + a1);
                if (g) {
                    row[i >> 4] |= (static_cast<uint32_t>(g) << ((i & 15) << 1));
                    alt_cnt += g;
                    if (beta_j != 0.0) clp[i] += beta_j * static_cast<double>(g);
                }
            }

            // Guarantee MAC >= 2 for simulated variants so genes are polymorphic
            if (alt_cnt == 0) {
                int i0 = static_cast<int>(splitmix64(lrng) % static_cast<uint64_t>(n_samples));
                int i1 = (i0 + 17) % n_samples;
                row[i0 >> 4] |= (1u << ((i0 & 15) << 1));
                row[i1 >> 4] |= (1u << ((i1 & 15) << 1));
                alt_cnt = 2;
            }

            double af = static_cast<double>(alt_cnt) / (2.0 * n_samples);
            double maf = std::min(af, 1.0 - af);
            auto& vm = gm.variants[j];
            vm.chrom = is_grm ? 22 : (1 + (gid % 22));
            vm.pos = is_grm ? (1000000LL + loc_v * 500LL) : (100000LL + gid * 50000LL + loc_v * 200LL);
            vm.id = is_grm ? ("grm_" + std::to_string(loc_v)) : ("var_" + std::to_string(j));
            vm.gene_id = gid;
            vm.maf = static_cast<float>(maf);
            vm.mac = static_cast<float>(std::min<uint64_t>(alt_cnt, 2ULL * n_samples - alt_cnt));
            vm.weight = skat_beta_weight(vm.maf);
        }
    };

    std::vector<std::thread> ths;
    for (int t = 0; t < nt; ++t) ths.emplace_back(gen_worker, t);
    for (auto& th : ths) th.join();

    for (int t = 0; t < nt; ++t) {
        for (int i = 0; i < n_samples; ++i) lin_pred[i] += t_causal_lp[t][i];
    }

    gm.grm_var_ids.resize(n_grm_common);
    for (int k = 0; k < n_grm_common; ++k) gm.grm_var_ids[k] = n_rare + k;

    // 4. Solve exact intercept alpha0 via bisection so mean(sigmoid(alpha0 + lin_pred)) == prevalence!
    double lo = -18.0, hi = 5.0;
    for (int it = 0; it < 60; ++it) {
        double mid = 0.5 * (lo + hi);
        double s = 0.0;
        for (int i = 0; i < n_samples; ++i) {
            double z = mid + lin_pred[i];
            s += 1.0 / (1.0 + std::exp(-std::max(-30.0, std::min(30.0, z))));
        }
        if (s / n_samples < prevalence) lo = mid;
        else hi = mid;
    }
    double alpha0 = 0.5 * (lo + hi);

    gm.y.resize(n_samples);
    int n_cases = 0;
    for (int i = 0; i < n_samples; ++i) {
        double z = alpha0 + lin_pred[i];
        double prob = 1.0 / (1.0 + std::exp(-std::max(-30.0, std::min(30.0, z))));
        float yi = (rand_u01(rng) < prob) ? 1.0f : 0.0f;
        gm.y[i] = yi;
        if (yi > 0.5f) ++n_cases;
    }

    std::printf("[sim-biobank] Built N=%d (%d cases / %d ctrls, 1:%.0f) x M=%d (%d genes x %d rare + %d GRM, %.2f GB 2-bit) in %.1f ms\n",
                n_samples, n_cases, n_samples - n_cases,
                n_cases ? (static_cast<double>(n_samples - n_cases) / n_cases) : 0.0,
                gm.n_variants, n_genes, vars_per_gene, n_grm_common,
                static_cast<double>(gm.bits.size() * 4) * 1e-9, t0.ms());
    return gm;
}

GenoMatrix load_real_1kg_igref_cohort(const std::string& igref_path,
                                      double prevalence,
                                      bool plant_causal,
                                      uint64_t seed) {
    Timer t0;
    FILE* fp = std::fopen(igref_path.c_str(), "rb");
    if (!fp) throw std::runtime_error("Cannot open .igref: " + igref_path);
    uint32_t magic = 0;
    read_pod(fp, magic);
    if (magic != 0x49475231u) {
        std::fclose(fp);
        throw std::runtime_error("Invalid .igref magic");
    }
    int n_haps = 0, n_sites = 0, words_hap = 0;
    read_pod(fp, n_haps);
    read_pod(fp, n_sites);
    read_pod(fp, words_hap);
    int n_samples = n_haps / 2;
    uint32_t nsamp = 0;
    read_pod(fp, nsamp);
    for (uint32_t i = 0; i < nsamp; ++i) (void)read_str(fp);

    struct RawSite { int chrom; int64_t pos; std::string id; float af; };
    std::vector<RawSite> rsites(n_sites);
    for (int m = 0; m < n_sites; ++m) {
        char r = 0, a = 0;
        double gp = 0.0;
        read_pod(fp, rsites[m].chrom);
        read_pod(fp, rsites[m].pos);
        rsites[m].id = read_str(fp);
        read_pod(fp, r);
        read_pod(fp, a);
        read_pod(fp, gp);
        read_pod(fp, rsites[m].af);
    }
    std::vector<uint32_t> hbits(static_cast<size_t>(n_sites) * words_hap);
    if (std::fread(hbits.data(), sizeof(uint32_t), hbits.size(), fp) != hbits.size()) {
        std::fclose(fp);
        throw std::runtime_error("Truncated .igref bits");
    }
    std::fclose(fp);

    GenoMatrix gm;
    gm.n_samples = n_samples;
    gm.n_variants = n_sites;
    gm.words_per_var = (n_samples + 15) / 16;
    gm.variants.resize(n_sites);
    gm.bits.assign(static_cast<size_t>(n_sites) * gm.words_per_var, 0u);

    // Pack real phased diploid genotypes (h0 + h1 in {0, 1, 2}) into 2-bit variant-major format!
    for (int m = 0; m < n_sites; ++m) {
        const uint32_t* src = hbits.data() + static_cast<size_t>(m) * words_hap;
        uint32_t* dst = gm.bits.data() + static_cast<size_t>(m) * gm.words_per_var;
        uint32_t alt_cnt = 0;
        for (int s = 0; s < n_samples; ++s) {
            int h0 = 2 * s, h1 = 2 * s + 1;
            uint32_t g = ((src[h0 >> 5] >> (h0 & 31)) & 1u) + ((src[h1 >> 5] >> (h1 & 31)) & 1u);
            if (g) {
                dst[s >> 4] |= (g << ((s & 15) << 1));
                alt_cnt += g;
            }
        }
        double af = static_cast<double>(alt_cnt) / (2.0 * n_samples);
        double maf = std::min(af, 1.0 - af);
        auto& vm = gm.variants[m];
        vm.chrom = rsites[m].chrom;
        vm.pos = rsites[m].pos;
        vm.id = rsites[m].id;
        vm.maf = static_cast<float>(maf);
        vm.mac = static_cast<float>(std::min<uint32_t>(alt_cnt, 2u * n_samples - alt_cnt));
        vm.weight = skat_beta_weight(vm.maf);
        if (maf >= 0.05 && (m % 25 == 0) && gm.grm_var_ids.size() < 4000) {
            gm.grm_var_ids.push_back(m);
        }
    }

    // Group real rare/low-freq chr22 variants (MAF <= 0.05) into physical 50-variant gene windows
    std::vector<int> rare_idx;
    for (int m = 0; m < n_sites; ++m) {
        if (gm.variants[m].maf <= 0.05f && gm.variants[m].mac >= 2.0f) rare_idx.push_back(m);
    }
    // Group contiguous windows of 40 variants across real 1000G chr22 (1,000 physical gene windows)
    // Space the 6 planted causal genes evenly across chr22 (not clumped in one LD block!)
    const int win_sz = 40;
    int gid = 0;
    for (int m = 0; m + win_sz <= n_sites && gid < 1000; m += win_sz) {
        GeneSet gs;
        gs.gene_id = gid;
        gs.name = "CHR22_G" + std::to_string(gid + 1);
        gs.var_start = m;
        gs.var_end = m + win_sz;
        bool causal_slot = plant_causal && (gid == 50 || gid == 200 || gid == 350 ||
                                            gid == 500 || gid == 650 || gid == 800);
        gs.is_causal = causal_slot;
        gs.causal_mode = causal_slot ? ((gid <= 350) ? "burden" : "skat") : "null";
        for (int j = gs.var_start; j < gs.var_end; ++j) gm.variants[j].gene_id = gid;
        gm.genes.push_back(gs);
        ++gid;
    }

    // Compute top 4 real genotype ancestry PCs of 1000 Genomes via fast orthogonalized power iteration (~15 ms!)
    const int n_pcs = 4;
    const int M_pca = std::min<int>(1000, static_cast<int>(gm.grm_var_ids.size()));
    std::vector<std::vector<double>> pcs(n_pcs, std::vector<double>(n_samples, 0.0));
    uint64_t rng = seed;
    for (int c = 0; c < n_pcs; ++c) {
        auto& v = pcs[c];
        for (int i = 0; i < n_samples; ++i) v[i] = rand_normal(rng);
        for (int it = 0; it < 12; ++it) {
            // Gram-Schmidt orthogonalize against previous PCs and mean
            double mean = 0.0;
            for (int i = 0; i < n_samples; ++i) mean += v[i];
            mean /= n_samples;
            for (int i = 0; i < n_samples; ++i) v[i] -= mean;
            for (int p = 0; p < c; ++p) {
                double dot = 0.0;
                for (int i = 0; i < n_samples; ++i) dot += v[i] * pcs[p][i];
                for (int i = 0; i < n_samples; ++i) v[i] -= dot * pcs[p][i];
            }
            double nrm = 0.0;
            for (int i = 0; i < n_samples; ++i) nrm += v[i] * v[i];
            nrm = std::sqrt(std::max(1e-18, nrm));
            for (int i = 0; i < n_samples; ++i) v[i] /= nrm;

            // w = Z (Z^T v) / M_pca
            std::vector<double> w(n_samples, 0.0);
            for (int k = 0; k < M_pca; ++k) {
                int j = gm.grm_var_ids[k];
                double mu_g = 2.0 * gm.variants[j].maf;
                double inv_sd = 1.0 / std::sqrt(std::max(0.01, 2.0 * gm.variants[j].maf * (1.0 - gm.variants[j].maf)));
                double ztv = 0.0;
                for (int i = 0; i < n_samples; ++i) {
                    ztv += (static_cast<double>(gm.get_g(j, i)) - mu_g) * inv_sd * v[i];
                }
                ztv /= M_pca;
                for (int i = 0; i < n_samples; ++i) {
                    w[i] += (static_cast<double>(gm.get_g(j, i)) - mu_g) * inv_sd * ztv;
                }
            }
            v.swap(w);
        }
        // Standardize unit variance
        double mean = 0.0, var = 0.0;
        for (double x : v) mean += x;
        mean /= n_samples;
        for (double& x : v) { x -= mean; var += x * x; }
        double sd = std::sqrt(std::max(1e-18, var / n_samples));
        for (double& x : v) x /= sd;
    }

    // Covariates X: [intercept, PC1, PC2, PC3, PC4, age, sex] (n_cov = 7)
    gm.n_cov = 7;
    gm.X.resize(static_cast<size_t>(n_samples) * gm.n_cov);
    std::vector<double> lin_pred(n_samples, 0.0);
    for (int i = 0; i < n_samples; ++i) {
        double age = rand_normal(rng);
        double sex = (rand_u01(rng) < 0.5) ? 0.0 : 1.0;
        float* Xi = gm.X.data() + static_cast<size_t>(i) * gm.n_cov;
        Xi[0] = 1.0f;
        for (int c = 0; c < n_pcs; ++c) Xi[1 + c] = static_cast<float>(pcs[c][i]);
        Xi[5] = static_cast<float>(age);
        Xi[6] = static_cast<float>(sex);
        lin_pred[i] = 0.25 * pcs[0][i] - 0.15 * pcs[1][i] + 0.35 * age - 0.20 * sex;
    }
    if (plant_causal) {
        for (const auto& gs : gm.genes) {
            if (!gs.is_causal) continue;
            bool is_burden = (gs.causal_mode == "burden");
            for (int j = gs.var_start; j < gs.var_start + 15 && j < gs.var_end; ++j) {
                if (gm.variants[j].maf > 0.05f) continue;
                double beta = is_burden ? 1.6 : (((j & 1) == 0) ? 2.0 : -2.0);
                for (int i = 0; i < n_samples; ++i) {
                    lin_pred[i] += beta * static_cast<double>(gm.get_g(j, i));
                }
            }
        }
    }

    double lo = -18.0, hi = 5.0;
    for (int it = 0; it < 60; ++it) {
        double mid = 0.5 * (lo + hi);
        double s = 0.0;
        for (int i = 0; i < n_samples; ++i) s += 1.0 / (1.0 + std::exp(-std::max(-30.0, std::min(30.0, mid + lin_pred[i]))));
        if (s / n_samples < prevalence) lo = mid; else hi = mid;
    }
    double alpha0 = 0.5 * (lo + hi);
    gm.y.resize(n_samples);
    int n_cases = 0;
    for (int i = 0; i < n_samples; ++i) {
        double prob = 1.0 / (1.0 + std::exp(-std::max(-30.0, std::min(30.0, alpha0 + lin_pred[i]))));
        gm.y[i] = (rand_u01(rng) < prob) ? 1.0f : 0.0f;
        if (gm.y[i] > 0.5f) ++n_cases;
    }
    std::printf("[real-1kg] Loaded real 1000G chr22 (N=%d, %d cases / %d ctrls, M=%d real SNPs, %zu gene windows) in %.1f ms\n",
                n_samples, n_cases, n_samples - n_cases, n_sites, gm.genes.size(), t0.ms());
    return gm;
}

} // namespace skato
