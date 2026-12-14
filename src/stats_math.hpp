#pragma once

#include <vector>

namespace skato {

// Exact dense small linear system solver (Cholesky / Gaussian elimination with partial pivoting)
void solve_linear_system(int p, std::vector<double> A, std::vector<double>& b);

// Exact symmetric eigenvalues via cyclic Jacobi (zero LAPACK dependency, machine precision for m <= 128!)
std::vector<double> symmetric_eigenvalues(int m, std::vector<double> A);

// Exact Davies (1980, Algorithm AS 155) tail probability P(sum_k lambda_k * chi^2_1 > Q)
// Falls back cleanly to Liu-Tang-Zhang (2009) moment-matched non-central chi-square for extreme tails!
double davies_chisq_mixture_p(const std::vector<double>& lambdas, double Q);

// Liu-Tang-Zhang (2009) 4-cumulant chi-square approximation for P(sum_k lambda_k * chi^2_1 > Q)
double liu_chisq_mixture_p(const std::vector<double>& lambdas, double Q, double* out_q_quant = nullptr, double target_p = -1.0);

// Exact Cauchy Combination Test (ACAT; Liu & Xie, JASA 2020)
double acat_combine_p(const std::vector<double>& pvals, const std::vector<double>& weights);

// Exact Lee et al. (2012) SKAT-O omnibus test given score vector S [m] and SPA-calibrated covariance Phi [m x m]
struct SkatOGeneResult {
    double p_burden = 1.0;
    double p_skat = 1.0;
    double p_skato = 1.0;
    double p_acatv = 1.0;
    double best_rho = 0.0;
    double q_skat = 0.0;
    double q_burden = 0.0;
};

SkatOGeneResult compute_skato_from_cov(int m,
                                       const std::vector<double>& S,
                                       const std::vector<double>& Phi,
                                       const std::vector<double>& var_pvals,
                                       const std::vector<double>& var_weights);

// Standard normal survival function erfc(|z|/sqrt(2)) (2-sided p-value from z)
double two_sided_norm_p(double z);
double inv_norm_cdf_upper(double p); // z such that P(Z > z) = p (for 0 < p < 1)

} // namespace skato
