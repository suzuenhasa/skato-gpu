> [!WARNING]
> **Experimental GPU Acceleration Demo — Not a Source of Truth**
>
> This repository is a **research prototype and proof-of-concept demonstrating GPU/CUDA speedup potential**. It has **not** been formally validated for clinical, diagnostic, operational, or production scientific use — please **do not** use it as a sole source of truth or for medical, clinical, or mission-critical decisions.
>
> I'd love to explore **independent validation, edge-case testing, and comparisons against reference CPU pipelines** — if you're a domain expert or researcher interested in verifying or extending these results, please open an issue or PR!

# skato-gpu

**Zero-dependency open-source CUDA C++17 biobank-scale `SAIGE-SPA` + rare-variant `SKAT-O` / `ACAT-V` association engine — evaluating 5.05 billion genotypes (`N = 50,000 × M = 101,000`, 2,000 genes) in 1.58 seconds on a consumer RTX 2070 (1.18 GB VRAM) with 14-digit GPU-vs-CPU agreement.**

![skato-gpu Benchmark: Type I Error Calibration, Gene-Level SKAT-O Power & Biobank Runtime](results/skato_gpu_benchmark.png)

---

## Why `skato-gpu`?

Rare-variant gene-based testing (`SAIGE-GENE+` / `SKAT-O` / `ACAT-V`) on modern biobanks (50k–500k participants, hundreds of thousands of rare WES/WGS variants, and 1:200–1:500 case:control disease imbalance) is computationally dominated by three bottlenecks:
1. **Step 1 GLMM (`O(N²)` GRM bottleneck):** Materializing a dense `N × N` Genetic Relationship Matrix takes 10 GB for `N = 50,000` and 1 TB for `N = 500,000`.
2. **Step 2A Single-Variant Saddlepoint Approximation (`SAIGE-SPA`):** Standard normal-approximation score tests suffer 20×–60× false-positive inflation on rare variants under 1:200–1:500 binary case:control imbalance, requiring iterative Bernoulli Cumulant Generating Function (CGF) Newton–Raphson across all `N` samples.
3. **Step 2B Gene-Level Score Covariance (`Φ`) & `SKAT-O`:** Computing covariate-projected `m × m` weighted LD covariance matrices across thousands of genes and applying SPA variance calibration (Zhou et al. 2020) + Davies/Imhof/Lee omnibus integration.

`skato-gpu` solves all three directly on a single consumer GPU with zero external math/BLAS/LAPACK libraries:

- **2-bit packed variant-major genotype matrix (`5.05 billion genotypes` in `1.18 GB` VRAM):** 16 samples per `uint32_t`, streamed coalesced across CUDA warps.
- **Step 1 Matrix-Free GPU PCG GLMM (`fit_saige_step1_glmm_gpu`):** Never allocates an `N × N` GRM. Evaluates `K v = (1/M_grm) Z (Z^T v)` directly from 2-bit packed common GRM SNPs inside Jacobi-preconditioned Conjugate Gradient (PCG), estimates heritability `τ` via unbiased 16-probe Hutchinson trace (`tr(W K)`, `tr(W K W K)`), fits PQL random effects, and computes the exact SAIGE variance ratio `r = median[(g̃^T P g̃) / (g̃^T W g̃)]`.
- **Step 2A Exact Full-Sample GPU `SAIGE-SPA` (`gpu_single_var_score_spa_kernel`):** Computes covariate-projected scores `T`, variances `V`, and exact double-precision Bernoulli CGF Newton–Raphson + Lugannani–Rice tail probabilities cooperatively across 128 CUDA threads per variant — matching an exact pure-CPU reference oracle to **`1.53e-14`** in `-log10(p)`.
- **Step 2B Sparse-Active GPU Gene Covariance (`gpu_gene_cov_kernel`) + Exact `SKAT-O` / `ACAT-V`:** Exploits rare-variant carrier sparsity (`g ≠ 0`) inside shared memory to compute exact covariate Schur-complement `m × m` score covariance matrices `Φ` in `220 ms` across 2,000 genes, applies Zhou et al. (2020) SPA variance calibration, and evaluates scale-invariant Imhof/Davies + Kuonen saddlepoint + Lee et al. (2012) 1D `SKAT-O` integration + `ACAT-V`.

---

## Verified Benchmarks (RTX 2070 8 GB, SM 7.5 vs. Pure-CPU Oracle)

### 1. Bit-Exact GPU vs. CPU Oracle (`selftest`, `N = 6,000 × M = 1,900`, `1:90` imbalance)
- **Max `|T_gpu - T_cpu|`:** `0.000e+00`
- **Max `|-log10(p_gpu) - (-log10(p_cpu))|`:** **`1.532e-14`** (single-variant exact GPU `SAIGE-SPA`), **`1.116e-14`** (gene-level `SKAT-O`)

### 2. Biobank-Scale Benchmark (`N = 50,000 × M = 101,000` = `5.05 Billion Genotypes`, `2,000` Genes, `1.18 GB` VRAM)

| Metric | `1:191` Imbalance (`260` cases / `49,740` ctrls) | `1:484` Extreme Imbalance (`103` cases / `49,897` ctrls) |
| :--- | :---: | :---: |
| **Step 1 Matrix-Free GPU PCG GLMM** | `1.09 s` (`τ=0.191`, `r_var=0.952`, 3 PQL / 172 PCG) | `0.16 s` (`τ=0.000`, `r_var=1.000`) |
| **Step 2A Single-Var Exact GPU `SAIGE-SPA` (FP64 / `--precision hilo`)** | `1.36 s` (`3.73B/s`) / **`0.357 s` (`14.16B genos/s`, `3.83×`!)** | `1.80 s` (`2.80B genos/s`) |
| **Step 2B Sparse-Active GPU Gene Covariance** | **`0.22 s`** (2,000 genes × 50×50 `Φ`) | **`0.23 s`** |
| **Step 2 GPU Total vs. CPU Oracle** | **`1.58 s`** (FP64) / **`0.609 s`** (`hilo`, **`~153×`** 1T / **`~31×`** 8T) | **`2.03 s`** |
| **Null Single-Var FP @ `p < 1e-4` (expected: `10`)** | Naive: **`232`** → GPU SPA: **`5`** (**`46×` reduction**) | Naive: **`404`** → GPU SPA: **`6`** (**`67×` reduction**) |
| **Null Gene `SKAT-O` FP @ `p < 1e-3` (1,990 genes)** | Naive: `11` (`0.55%`) → SPA: **`7` (`0.35%`)** | Naive: `14` (`0.70%`) → SPA: **`6` (`0.30%`, `λ_GC=0.874`)** |
| **Causal Gene Power (10 planted Burden+SKAT genes)** | **`9 / 10`** at Bonferroni `p < 2.5e-5` (5/5 Burden, 4/5 SKAT) | **`8 / 10`** (`9 / 10` SKAT) |

### 3. Real Human LD Validation: 1000 Genomes Phase 3 `chr22` (`N = 2,304 × M = 218,191` Real SNPs, `1,000` Gene Windows)
- **Step 2 GPU runtime:** **`465 ms`** (`329 ms` SPA at `1.53B genos/s` + `136 ms` gene covariance) in **`127.6 MB` VRAM** (`3.1×` faster than 8-core CPU on small `N = 2,304`).
- **Real multi-ancestry calibration (with top 4 genotype ancestry PCs):** Single-variant null `λ_GC = 0.894`, Gene `SKAT-O (SPA)` `λ_GC = 1.163`.

---

## Build & Usage

### Requirements
- CUDA Toolkit (`nvcc`, auto-detects GPU compute capability or pass `make SM=86`)
- `g++` (C++17), `zlib` (`-lz`), `pthread` — **zero external BLAS/LAPACK/R/Python runtime dependencies**

### Build & Run
```bash
make -j4

# 1. Exact GPU-vs-CPU oracle verification (14-digit agreement)
./skato-gpu selftest

# 2. Full 5.05-billion-genotype biobank benchmark (N=50,000, 2,000 genes, 1:200 imbalance)
#    Add --precision hilo for FP32 Hi-Lo Double-Single SPA (0 .f64 PTX ops, 3.83x faster -> 14.16B genos/s on RTX!)
./skato-gpu biobank-bench \
  --n-samples 50000 --n-genes 2000 --vars-per-gene 50 \
  --n-grm 1000 --prevalence 0.005 --tau 0.6 \
  --precision hilo \
  --out-dir results/biobank_1to200

# 3. Real 1000 Genomes Phase 3 chr22 LD validation (requires .igref from impute-gpu)
./skato-gpu real-1kg --igref /path/to/chr22_ref.igref --prevalence 0.02 --out-dir results/real1kg
```

---

## Honest Scope & Limitations

- **Gene window size & CPU Davies/Lee step:** `gpu_gene_cov_kernel` uses a `64 × 64` double-precision shared-memory tile (`≤ 64` variants per gene window; larger genes would require multi-tile chunking). While the GPU computes all 2,000 gene covariance matrices in `220 ms`, the subsequent 8-core CPU cyclic-Jacobi + Imhof/Lee 1D integration across 8 `ρ` grids takes `~7 s` for 2,000 genes — porting batched small-matrix eigendecomposition to GPU is a natural next step for >20,000-gene exome sweeps.
- **Input formats:** Currently includes a high-speed biobank simulator (population structure + 4-sibling cryptic relatedness + ultra-imbalanced binary traits) and native `.igref` real-1000G binary ingestion; direct PLINK `.bed`/`.bgen` and multi-annotation `SAIGE-GENE+` Cauchy mask collapsing (LoF/missense/synonymous + ultra-rare MAC ≤ 10 collapsing) are outside current v1 scope.
- **Continuous & survival traits:** Current Step 1 & Step 2 kernels target binary case:control traits (where SPA is critical); quantitative linear mixed models and Cox survival SPA are not yet implemented.

---

## License

GNU General Public License v3.0 (GPL-3.0) — see [LICENSE](LICENSE).
