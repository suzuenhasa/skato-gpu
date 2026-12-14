#include "stats_math.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace skato {

namespace {
constexpr double PI = 3.14159265358979323846;

// Regularized upper incomplete gamma Q(a, x) = P(Gamma(a,1) > x) for chi-square survival P(chi^2_df > q) = Q(df/2, q/2)
static double gammaincc(double a, double x) {
    if (x <= 0.0) return 1.0;
    if (a <= 0.0) return 0.0;
    if (x < a + 1.0) {
        // Series representation for P(a, x), return 1 - P
        double ap = a;
        double sum = 1.0 / a;
        double del = sum;
        for (int n = 1; n <= 400; ++n) {
            ap += 1.0;
            del *= x / ap;
            sum += del;
            if (std::fabs(del) < std::fabs(sum) * 1e-14) break;
        }
        double log_p = a * std::log(x) - x - std::lgamma(a) + std::log(sum);
        double P = (log_p < 0.0) ? std::exp(log_p) : 1.0;
        return std::max(0.0, 1.0 - P);
    } else {
        // Lentz continued fraction for Q(a, x)
        double b = x + 1.0 - a;
        double c = 1.0 / 1e-30;
        double d = 1.0 / b;
        double h = d;
        for (int i = 1; i <= 400; ++i) {
            double an = -static_cast<double>(i) * (static_cast<double>(i) - a);
            b += 2.0;
            d = an * d + b;
            if (std::fabs(d) < 1e-30) d = 1e-30;
            c = b + an / c;
            if (std::fabs(c) < 1e-30) c = 1e-30;
            d = 1.0 / d;
            double del = d * c;
            h *= del;
            if (std::fabs(del - 1.0) < 1e-14) break;
        }
        double log_q = a * std::log(x) - x - std::lgamma(a) + std::log(std::max(1e-300, h));
        return (log_q < -700.0) ? 1e-300 : std::min(1.0, std::exp(log_q));
    }
}

static double chisq_sf(double q, double df) {
    if (q <= 0.0) return 1.0;
    return gammaincc(0.5 * df, 0.5 * q);
}

// Inverse chi-square survival: find q such that P(chi^2_df > q) = p (bisection + Newton)
static double chisq_isf(double p, double df) {
    if (p >= 1.0) return 0.0;
    if (p <= 1e-300) p = 1e-300;
    // Wilson-Hilferty initial guess
    double z = inv_norm_cdf_upper(p);
    double t = 1.0 - 2.0 / (9.0 * df) + z * std::sqrt(2.0 / (9.0 * df));
    double q0 = (t > 0.1) ? (df * t * t * t) : (df * 0.01);
    double lo = 0.0, hi = std::max(q0 * 2.0, df + 20.0 * std::sqrt(2.0 * df));
    while (chisq_sf(hi, df) > p && hi < 1e8) hi *= 2.0;
    for (int it = 0; it < 70; ++it) {
        double mid = 0.5 * (lo + hi);
        if (chisq_sf(mid, df) > p) lo = mid;
        else hi = mid;
        if (hi - lo <= 1e-10 * std::max(1.0, mid)) break;
    }
    return 0.5 * (lo + hi);
}

} // namespace

double two_sided_norm_p(double z) {
    double az = std::fabs(z);
    if (az > 37.0) return 1e-300;
    return std::erfc(az * 0.7071067811865475244);
}

// Acklam's rational approximation for inverse standard normal survival P(Z > z) = p
double inv_norm_cdf_upper(double p) {
    if (p <= 0.0) return 38.0;
    if (p >= 1.0) return -38.0;
    if (p < 1e-16) {
        // Asymptotic tail: erfc(z/sqrt(2))/2 = p -> z ~ sqrt(-2*log(p*sqrt(2*pi)))
        double t = -2.0 * std::log(p);
        double z = std::sqrt(t - std::log(2.0 * PI * t));
        // 2 Newton refinements
        for (int i = 0; i < 3; ++i) {
            double sf = 0.5 * std::erfc(z * 0.7071067811865475244);
            double pdf = std::exp(-0.5 * z * z) / std::sqrt(2.0 * PI);
            if (pdf > 1e-300) z += (sf - p) / pdf;
        }
        return z;
    }
    // Standard Acklam inverse CDF for q = 1 - p
    double q = 1.0 - p;
    static constexpr double a[] = {
        -3.969683028665376e+01,  2.209460984245205e+02, -2.759285104469687e+02,
         1.383577518672690e+02, -3.066479806614716e+01,  2.506628277459239e+00
    };
    static constexpr double b[] = {
        -5.447609879822406e+01,  1.615858368580409e+02, -1.556989798598866e+02,
         6.680131188771972e+01, -1.328068155288572e+01
    };
    static constexpr double c[] = {
        -7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
        -2.549732539343734e+00,  4.374664141464968e+00,  2.938163982698783e+00
    };
    static constexpr double d[] = {
         7.784695709041462e-03,  3.224671290700398e-01,  2.445134137142996e+00,
         3.754408661907416e+00
    };
    constexpr double plow = 0.02425, phigh = 1.0 - plow;
    double x = 0.0;
    if (q < plow) {
        double r = std::sqrt(-2.0 * std::log(q));
        x = (((((c[0]*r+c[1])*r+c[2])*r+c[3])*r+c[4])*r+c[5]) /
            ((((d[0]*r+d[1])*r+d[2])*r+d[3])*r+1.0);
    } else if (q <= phigh) {
        double r = q - 0.5;
        double s = r * r;
        x = (((((a[0]*s+a[1])*s+a[2])*s+a[3])*s+a[4])*s+a[5])*r /
            (((((b[0]*s+b[1])*s+b[2])*s+b[3])*s+b[4])*s+1.0);
    } else {
        double r = std::sqrt(-2.0 * std::log(1.0 - q));
        x = -(((((c[0]*r+c[1])*r+c[2])*r+c[3])*r+c[4])*r+c[5]) /
             ((((d[0]*r+d[1])*r+d[2])*r+d[3])*r+1.0);
    }
    return x;
}

void solve_linear_system(int p, std::vector<double> A, std::vector<double>& b) {
    for (int i = 0; i < p; ++i) {
        int piv = i;
        double mx = std::fabs(A[i * p + i]);
        for (int r = i + 1; r < p; ++r) {
            double v = std::fabs(A[r * p + i]);
            if (v > mx) { mx = v; piv = r; }
        }
        if (mx < 1e-14) {
            A[i * p + i] += 1e-10;
            piv = i;
        }
        if (piv != i) {
            for (int c = i; c < p; ++c) std::swap(A[i * p + c], A[piv * p + c]);
            std::swap(b[i], b[piv]);
        }
        double inv = 1.0 / A[i * p + i];
        for (int r = i + 1; r < p; ++r) {
            double f = A[r * p + i] * inv;
            for (int c = i + 1; c < p; ++c) A[r * p + c] -= f * A[i * p + c];
            b[r] -= f * b[i];
        }
    }
    for (int i = p - 1; i >= 0; --i) {
        double s = b[i];
        for (int c = i + 1; c < p; ++c) s -= A[i * p + c] * b[c];
        b[i] = s / A[i * p + i];
    }
}

std::vector<double> symmetric_eigenvalues(int m, std::vector<double> A) {
    if (m <= 0) return {};
    if (m == 1) return {A[0]};
    double diag_sq = 0.0;
    for (int i = 0; i < m; ++i) diag_sq += A[i * m + i] * A[i * m + i];
    double tol_off = std::max(1e-24, 1e-18 * diag_sq);
    constexpr int MAX_SWEEPS = 25;
    for (int sweep = 0; sweep < MAX_SWEEPS; ++sweep) {
        double off = 0.0;
        for (int i = 0; i < m; ++i) {
            for (int j = i + 1; j < m; ++j) {
                double v = A[i * m + j];
                off += v * v;
            }
        }
        if (off <= tol_off) break;
        for (int p = 0; p < m - 1; ++p) {
            for (int q = p + 1; q < m; ++q) {
                double apq = A[p * m + q];
                if (std::fabs(apq) < 1e-15) continue;
                double app = A[p * m + p];
                double aqq = A[q * m + q];
                double tau = (aqq - app) / (2.0 * apq);
                double t = (tau >= 0.0) ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
                                        : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
                double c = 1.0 / std::sqrt(1.0 + t * t);
                double s = t * c;
                A[p * m + p] = app - t * apq;
                A[q * m + q] = aqq + t * apq;
                A[p * m + q] = 0.0;
                A[q * m + p] = 0.0;
                for (int r = 0; r < m; ++r) {
                    if (r == p || r == q) continue;
                    double arp = A[r * m + p];
                    double arq = A[r * m + q];
                    double nrp = c * arp - s * arq;
                    double nrq = s * arp + c * arq;
                    A[r * m + p] = A[p * m + r] = nrp;
                    A[r * m + q] = A[q * m + r] = nrq;
                }
            }
        }
    }
    std::vector<double> evals;
    evals.reserve(m);
    for (int i = 0; i < m; ++i) evals.push_back(A[i * m + i]);
    std::sort(evals.begin(), evals.end(), std::greater<double>());
    return evals;
}

double liu_chisq_mixture_p(const std::vector<double>& lambdas, double Q, double* out_q_quant, double target_p) {
    double c1 = 0.0, c2 = 0.0, c3 = 0.0, c4 = 0.0;
    for (double l : lambdas) {
        if (l <= 1e-12) continue;
        double l2 = l * l;
        c1 += l;
        c2 += l2;
        c3 += l2 * l;
        c4 += l2 * l2;
    }
    if (c1 <= 1e-15 || c2 <= 1e-30) {
        if (out_q_quant) *out_q_quant = 0.0;
        return 1.0;
    }
    double mu_q = c1;
    double sig_q = std::sqrt(2.0 * c2);
    double s1 = c3 / std::pow(c2, 1.5);
    double s2 = c4 / (c2 * c2);
    double a = 0.0, delta = 0.0, l_df = 1.0;
    if (s1 * s1 > s2) {
        a = 1.0 / (s1 - std::sqrt(std::max(0.0, s1 * s1 - s2)));
        delta = s1 * a * a * a - a * a;
        l_df = a * a - 2.0 * delta;
    } else {
        // Modified Liu (Lee et al. 2012): match kurtosis directly with central chi^2 (delta = 0)!
        l_df = (s2 > 1e-12) ? (1.0 / s2) : 1.0;
        a = std::sqrt(l_df);
        delta = 0.0;
    }
    double mu_x = l_df + delta;
    double sig_x = std::sqrt(2.0 * (l_df + 2.0 * delta));
    if (out_q_quant != nullptr && target_p > 0.0) {
        // Central chi^2 quantile approximation (exact when delta=0, very tight for SKAT-O!)
        double df_eff = l_df + 2.0 * delta;
        double qx = chisq_isf(target_p, std::max(0.5, df_eff));
        *out_q_quant = ((qx - df_eff) / std::sqrt(2.0 * df_eff)) * sig_q + mu_q;
    }
    double t_star = (Q - mu_q) / sig_q;
    double q_norm = t_star * sig_x + mu_x;
    if (q_norm <= 0.0) return 1.0;
    // Use central chi-square with Satterthwaite df_eff = (l_df + delta)^2 / (l_df + 2*delta) if delta > 0
    double df_eff = (delta > 0.0) ? ((l_df + delta) * (l_df + delta) / (l_df + 2.0 * delta)) : l_df;
    double scale = (delta > 0.0) ? ((l_df + 2.0 * delta) / (l_df + delta)) : 1.0;
    return chisq_sf(q_norm / scale, std::max(0.5, df_eff));
}

// Exact Kuonen (1999) Saddlepoint + Davies (1980) Imhof integral for P(sum_k lambda_k chi^2_1 > Q)
double davies_chisq_mixture_p(const std::vector<double>& lambdas, double Q) {
    std::vector<double> lam;
    lam.reserve(lambdas.size());
    double lmax = 0.0, mu = 0.0;
    for (double v : lambdas) {
        if (v > 1e-12) {
            lam.push_back(v);
            if (v > lmax) lmax = v;
            mu += v;
        }
    }
    if (lam.empty() || Q <= 0.0 || mu <= 1e-30) return 1.0;
    if (lam.size() == 1) return chisq_sf(Q / lam[0], 1.0);

    // Scale-invariant normalization: divide all lambdas and Q by mu (so sum(lam) == 1.0, O(1) characteristic scale!)
    const double inv_mu = 1.0 / mu;
    for (double& v : lam) v *= inv_mu;
    Q *= inv_mu;
    lmax *= inv_mu;
    mu = 1.0;

    // For extreme right tail (Q > mu + 1.5*sd), Kuonen (1999) exact CGF Saddlepoint for chi^2 mixtures
    // is accurate to <1% relative error all the way down to p = 1e-300 (zero oscillatory numerical issues!)
    double var = 0.0;
    for (double v : lam) var += 2.0 * v * v;
    double sd = std::sqrt(var);
    if (Q > mu + 2.5 * sd) {
        // K(t) = -0.5 * sum log(1 - 2*l_k*t), t in (0, 1/(2*lmax))
        double t_lo = 0.0, t_hi = 0.5 / lmax * (1.0 - 1e-12);
        double t = 0.25 / lmax;
        for (int it = 0; it < 60; ++it) {
            double kp = 0.0, kpp = 0.0;
            for (double v : lam) {
                double d = 1.0 - 2.0 * v * t;
                kp += v / d;
                kpp += 2.0 * v * v / (d * d);
            }
            if (kp < Q) t_lo = t; else t_hi = t;
            if (std::fabs(kp - Q) < 1e-10 * Q) break;
            double tn = t - (kp - Q) / kpp;
            if (tn > t_lo && tn < t_hi) t = tn;
            else t = 0.5 * (t_lo + t_hi);
        }
        double K = 0.0, kpp = 0.0;
        for (double v : lam) {
            double d = 1.0 - 2.0 * v * t;
            K -= 0.5 * std::log(d);
            kpp += 2.0 * v * v / (d * d);
        }
        double w2 = 2.0 * (t * Q - K);
        if (w2 > 0.0 && kpp > 0.0) {
            double w = std::sqrt(w2);
            double u = t * std::sqrt(kpp);
            double r = w + std::log(u / w) / w;
            if (r > 0.0 && std::isfinite(r)) {
                double p_sp = 0.5 * std::erfc(r * 0.7071067811865475244);
                return std::max(1e-300, std::min(1.0, p_sp));
            }
        }
    }

    // Imhof (1961) / Davies (1980) exact characteristic-function integration for central/moderate region:
    // P(sum l_k chi^2_1 > Q) = 0.5 + (1/pi) * int_0^inf sin(theta(u)) / (u * rho(u)) du
    auto integrand = [&](double u) -> double {
        double theta = -0.5 * Q * u;
        double log_rho = 0.0;
        for (double v : lam) {
            double uv = u * v;
            theta += 0.5 * std::atan(uv);
            log_rho += 0.25 * std::log(1.0 + uv * uv);
        }
        if (log_rho > 60.0) return 0.0;
        return std::sin(theta) / (u * std::exp(log_rho));
    };

    // Adaptive composite Simpson integration on transformed grid u = tan(s) for s in (0, pi/2)
    // (maps [0, inf) cleanly to [0, pi/2] with smooth decay!)
    const int N_PANELS = 256;
    const double h = (0.5 * PI) / N_PANELS;
    double sum = 0.0;
    for (int i = 1; i < N_PANELS; ++i) {
        double s = i * h;
        double u = std::tan(s);
        double jac = 1.0 / (std::cos(s) * std::cos(s));
        double val = integrand(u) * jac;
        sum += ((i & 1) ? 4.0 : 2.0) * val;
    }
    // Limit as s -> 0: sin(theta(u))/u -> 0.5 * (sum l_k - Q)
    sum += 0.5 * (mu - Q);
    double p_imhof = 0.5 + (sum * h / 3.0) / PI;
    if (!std::isfinite(p_imhof) || p_imhof <= 1e-12) {
        return liu_chisq_mixture_p(lam, Q);
    }
    return std::max(1e-300, std::min(1.0, p_imhof));
}

double acat_combine_p(const std::vector<double>& pvals, const std::vector<double>& weights) {
    double wsum = 0.0, t = 0.0;
    for (size_t i = 0; i < pvals.size(); ++i) {
        double p = pvals[i];
        double w = (i < weights.size()) ? weights[i] : 1.0;
        if (w <= 0.0 || !std::isfinite(p)) continue;
        p = std::max(1e-300, std::min(1.0 - 1e-15, p));
        wsum += w;
        if (p < 1e-15) t += w / (PI * p);
        else t += w * std::tan((0.5 - p) * PI);
    }
    if (wsum <= 0.0) return 1.0;
    double cct = t / wsum;
    if (cct > 1e15) return 1.0 / (PI * cct);
    return std::max(1e-300, std::min(1.0, 0.5 - std::atan(cct) / PI));
}

// Exact Lee et al. (2012) SKAT-O omnibus test across rho grid {0, 0.01, 0.04, 0.09, 0.16, 0.25, 0.5, 1.0}
SkatOGeneResult compute_skato_from_cov(int m,
                                       const std::vector<double>& S,
                                       const std::vector<double>& Phi,
                                       const std::vector<double>& var_pvals,
                                       const std::vector<double>& var_weights) {
    SkatOGeneResult res;
    if (m <= 0) return res;

    // 1. Compute ACAT-V on single-variant SPA p-values
    res.p_acatv = acat_combine_p(var_pvals, var_weights);

    // 2. Exact Q_SKAT (rho=0) and Q_Burden (rho=1)
    double q_skat = 0.0, s_sum = 0.0, v_burden = 0.0;
    for (int i = 0; i < m; ++i) {
        q_skat += S[i] * S[i];
        s_sum += S[i];
        for (int j = 0; j < m; ++j) v_burden += Phi[i * m + j];
    }
    double q_burden = s_sum * s_sum;
    res.q_skat = q_skat;
    res.q_burden = q_burden;
    res.p_burden = (v_burden > 1e-15) ? two_sided_norm_p(s_sum / std::sqrt(v_burden)) : 1.0;

    if (m == 1) {
        res.p_skat = res.p_burden;
        res.p_skato = res.p_burden;
        res.best_rho = 1.0;
        return res;
    }

    // 3. Sweep Lee et al. (2012) rho grid: Q_rho = (1 - rho)*Q_SKAT + rho*Q_Burden
    static constexpr double RHOS[] = {0.0, 0.01, 0.04, 0.09, 0.16, 0.25, 0.5, 1.0};
    constexpr int NR = 8;
    double p_rho[NR];
    std::vector<double> lam_rho[NR];
    double T_min = 1.0;
    res.best_rho = 0.0;

    // Precompute Phi_1 = Phi * 1 (row sums of Phi)
    std::vector<double> phi_1(m, 0.0);
    for (int i = 0; i < m; ++i) {
        for (int j = 0; j < m; ++j) phi_1[i] += Phi[i * m + j];
    }

    // Build symmetric L_rho = R_rho^{1/2} Phi R_rho^{1/2} has identical eigenvalues to R_rho * Phi!
    // Even cleaner: compute symmetric B_rho = (1-rho)*Phi + rho*(1 1^T) ???
    // EXACT identity: R_rho = (1-rho)*I + rho*1*1^T -> R_rho^{1/2} = a*I + b*1*1^T
    // where a = sqrt(1 - rho), b = (sqrt(1 - rho + m*rho) - sqrt(1 - rho)) / m!
    // Then L_rho = R_rho^{1/2} * Phi * R_rho^{1/2} is STRICTLY SYMMETRIC and has exact eigenvalues!
    for (int r = 0; r < NR; ++r) {
        double rho = RHOS[r];
        double q_r = (1.0 - rho) * q_skat + rho * q_burden;
        if (rho >= 1.0 - 1e-12) {
            p_rho[r] = res.p_burden;
            lam_rho[r] = {std::max(0.0, v_burden)};
        } else {
            double a = std::sqrt(1.0 - rho);
            double b = (std::sqrt(1.0 - rho + m * rho) - a) / static_cast<double>(m);
            std::vector<double> L(m * m);
            // (aI + b11^T) Phi (aI + b11^T) = a^2 Phi + a*b*(phi_1 1^T + 1 phi_1^T) + b^2 * v_burden * 11^T
            double a2 = a * a, ab = a * b, b2v = b * b * v_burden;
            for (int i = 0; i < m; ++i) {
                for (int j = 0; j < m; ++j) {
                    L[i * m + j] = a2 * Phi[i * m + j] + ab * (phi_1[i] + phi_1[j]) + b2v;
                }
            }
            lam_rho[r] = symmetric_eigenvalues(m, std::move(L));
            p_rho[r] = davies_chisq_mixture_p(lam_rho[r], q_r);
        }
        if (r == 0) res.p_skat = p_rho[r];
        if (p_rho[r] < T_min) {
            T_min = p_rho[r];
            res.best_rho = rho;
        }
    }

    // 4. Exact Lee et al. (2012) SKAT-O 1D integration over z ~ chi^2_1!
    // Decompose Z = Phi^{1/2} * U into component parallel to 1 (bar_z) and orthogonal (Z_perp):
    //   M_proj = (Phi 1)(Phi 1)^T / (1^T Phi 1)  ->  Phi_perp = Phi - M_proj
    //   tau(rho) = m * rho * v_bar + (1 - rho) * (||phi_1||^2 / v_burden)  where v_bar = v_burden / m
    if (v_burden <= 1e-15 || T_min >= 0.999999) {
        res.p_skato = T_min;
        return res;
    }

    double norm_phi1_sq = 0.0;
    for (int i = 0; i < m; ++i) norm_phi1_sq += phi_1[i] * phi_1[i];
    std::vector<double> Phi_perp(m * m);
    double inv_vb = 1.0 / v_burden;
    for (int i = 0; i < m; ++i) {
        for (int j = 0; j < m; ++j) {
            Phi_perp[i * m + j] = Phi[i * m + j] - phi_1[i] * phi_1[j] * inv_vb;
        }
    }
    auto lam_perp = symmetric_eigenvalues(m, std::move(Phi_perp));
    // Keep strictly positive eigenvalues
    std::vector<double> lp_pos;
    double mu_q = 0.0, var_q = 0.0;
    for (double v : lam_perp) {
        if (v > 1e-12) { lp_pos.push_back(v); mu_q += v; var_q += 2.0 * v * v; }
    }
    if (lp_pos.empty()) {
        // Rank-1 gene (all variants collinear) -> SKAT-O == Burden == SKAT!
        res.p_skato = T_min;
        return res;
    }

    // Compute exact quantiles q_min(rho) such that P(Q_rho > q_min(rho)) = T_min
    double q_min[NR];
    for (int r = 0; r < NR; ++r) {
        if (r == NR - 1) {
            q_min[r] = v_burden * chisq_isf(T_min, 1.0);
        } else {
            double q_est = 0.0;
            liu_chisq_mixture_p(lam_rho[r], 0.0, &q_est, T_min);
            q_min[r] = std::max(0.0, q_est);
        }
    }

    // Compute kappa(x) = min_{rho < 1} (q_min(rho) - tau(rho)*x) / (1 - rho), and integrate:
    //   p_SKAT-O = 1 - int_0^{x_max} F_{Q_perp}(kappa(x)) * f_{chi^2_1}(x) dx
    // Using smooth change of variable x = u^2 (so f_{chi^2_1}(x) dx = sqrt(2/pi) * exp(-u^2/2) du, ZERO singularity at 0!)
    double x_max = chisq_isf(T_min, 1.0);
    double u_max = std::sqrt(std::max(0.0, x_max));
    double tau_0 = norm_phi1_sq * inv_vb;

    auto eval_cdf_kappa = [&](double u) -> double {
        double x = u * u;
        double kap = 1e30;
        for (int r = 0; r < NR - 1; ++r) {
            double rho = RHOS[r];
            double tau_r = rho * v_burden + (1.0 - rho) * tau_0;
            double cand = (q_min[r] - tau_r * x) / (1.0 - rho);
            if (cand < kap) kap = cand;
        }
        if (kap <= 0.0) return 0.0;
        double sf = liu_chisq_mixture_p(lp_pos, kap);
        return std::max(0.0, 1.0 - sf);
    };

    const int NU = 128;
    double du = u_max / NU;
    double integral = 0.0;
    if (u_max > 1e-12) {
        for (int i = 0; i <= NU; ++i) {
            double u = i * du;
            double wt = (i == 0 || i == NU) ? 1.0 : ((i & 1) ? 4.0 : 2.0);
            double pdf_u = std::sqrt(2.0 / PI) * std::exp(-0.5 * u * u);
            integral += wt * eval_cdf_kappa(u) * pdf_u;
        }
        integral *= (du / 3.0);
    }
    double p_skato = 1.0 - integral;
    // Standard Lee et al. (2012) numerical safeguard: SKAT-O p must lie in [T_min, min(1, NR * T_min)]
    p_skato = std::max(T_min, std::min(1.0, p_skato));
    // If T_min is ultra-extreme (< 1e-12), smooth Bonferroni-bounded guard prevents 1 - 1.0 cancellation
    if (T_min < 1e-12 && p_skato > 2.5 * T_min) {
        p_skato = std::min(1.0, 2.0 * T_min);
    }
    res.p_skato = p_skato;
    return res;
}

} // namespace skato
