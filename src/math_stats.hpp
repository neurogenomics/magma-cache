#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <queue>
#include <random>
#include <stdexcept>
#include <vector>

#include "gk_tables.hpp"

namespace mc {
namespace stats {

struct ImhofProf {
  std::atomic<uint64_t> n_calls{0};
  std::atomic<uint64_t> n_mode0{0};
  std::atomic<uint64_t> n_mode1{0};
  std::atomic<uint64_t> n_mode2{0};
  std::atomic<uint64_t> n_emp_shortcut{0};
  std::atomic<uint64_t> n_emp_shifts{0};
  std::atomic<uint64_t> ns_mode0{0};
  std::atomic<uint64_t> ns_mode1{0};
  std::atomic<uint64_t> ns_mode2{0};
  std::atomic<uint64_t> ns_emp{0};
  bool enabled = false;
  ImhofProf() {
    const char* e = std::getenv("MC_PROFILE");
    enabled = (e && e[0] == '1');
  }
  void print_and_reset() {
    if (!enabled) return;
    std::fprintf(stderr,
                 "[MC_PROFILE imhof] calls=%llu | m0=%llu (%.3fs cpu) m1=%llu (%.3fs cpu) m2=%llu (%.3fs cpu) | emp_shortcut=%llu emp_shifts=%llu (%.3fs cpu)\n",
                 static_cast<unsigned long long>(n_calls.exchange(0)),
                 static_cast<unsigned long long>(n_mode0.exchange(0)),
                 static_cast<double>(ns_mode0.exchange(0)) * 1e-9,
                 static_cast<unsigned long long>(n_mode1.exchange(0)),
                 static_cast<double>(ns_mode1.exchange(0)) * 1e-9,
                 static_cast<unsigned long long>(n_mode2.exchange(0)),
                 static_cast<double>(ns_mode2.exchange(0)) * 1e-9,
                 static_cast<unsigned long long>(n_emp_shortcut.exchange(0)),
                 static_cast<unsigned long long>(n_emp_shifts.exchange(0)),
                 static_cast<double>(ns_emp.exchange(0)) * 1e-9);
  }
};

inline ImhofProf& imhof_prof() {
  static ImhofProf p;
  return p;
}

constexpr double kPi = 3.141592653589793238462643383279502884;
constexpr double kSqrt2 = 1.414213562373095048801688724209698079;
constexpr double kInvSqrt2 = 0.707106781186547524400844362104849039;
constexpr double kInvSqrt2Pi = 0.398942280401432677939946059934381868;
constexpr double kDblMin = std::numeric_limits<double>::min();
constexpr double kDblEps = std::numeric_limits<double>::epsilon();

inline double clamp_pval(double p) {
  constexpr double kMaxP = 1.0 - kDblEps;
  if (p <= kDblMin) return kDblMin;
  if (p >= kMaxP) return kMaxP;
  return p;
}

// Standard normal upper tail P(Z > z) = 0.5 * erfc(z / sqrt(2))
inline double normal_sf(double z) {
  return 0.5 * std::erfc(z * kInvSqrt2);
}

// Standard normal lower tail P(Z <= z) = 0.5 * erfc(-z / sqrt(2))
inline double normal_cdf(double z) {
  return 0.5 * std::erfc(-z * kInvSqrt2);
}

// Standard normal upper quantile: z such that P(Z > z) = p, i.e., Phi^{-1}(1 - p).
// Uses Acklam's rational approximation + 2 Halley refinement steps for full 53-bit precision
// down to p = DBL_MIN (~2.2e-308).
inline double normal_isf(double p) {
  p = clamp_pval(p);
  bool upper = (p <= 0.5);
  double q = upper ? p : (1.0 - p);

  double x = 0.0;
  if (q < 0.02425) {
    // Deep tail: asymptotic + rational approximation in r = sqrt(-2 * ln(q))
    double r = std::sqrt(-2.0 * std::log(q));
    static constexpr double c1 = -7.784894002430293e-03;
    static constexpr double c2 = -3.223964580411365e-01;
    static constexpr double c3 = -2.400758277161838e+00;
    static constexpr double c4 = -2.549732539343734e+00;
    static constexpr double c5 =  4.374664141464968e+00;
    static constexpr double c6 =  2.938163982698783e+00;
    static constexpr double d1 =  7.784695709041462e-03;
    static constexpr double d2 =  3.224671290700398e-01;
    static constexpr double d3 =  2.445134137142996e+00;
    static constexpr double d4 =  3.754408661907416e+00;
    if (q >= 1e-12) {
      x = -(((((c1 * r + c2) * r + c3) * r + c4) * r + c5) * r + c6) /
           ((((d1 * r + d2) * r + d3) * r + d4) * r + 1.0);
    } else {
      // Very extreme tail (down to 1e-308): Blair/Wichura asymptotic start in r = sqrt(-2 ln q)
      // P(Z > x) ~ exp(-x^2/2) / (x * sqrt(2*pi)) => x ~ r - (ln(r) + 0.5*ln(2*pi)) / r
      x = r - (std::log(r) + 0.91893853320467274178) / r;
    }
  } else {
    // Central region (0.02425 <= q <= 0.5)
    double t = 0.5 - q;
    double r = t * t;
    static constexpr double a1 = -3.969683028665376e+01;
    static constexpr double a2 =  2.209460984245205e+02;
    static constexpr double a3 = -2.759285104469687e+02;
    static constexpr double a4 =  1.383577518672690e+02;
    static constexpr double a5 = -3.066479806614716e+01;
    static constexpr double a6 =  2.506628277459239e+00;
    static constexpr double b1 = -5.447609879822406e+01;
    static constexpr double b2 =  1.615858368580409e+02;
    static constexpr double b3 = -1.556989798598866e+02;
    static constexpr double b4 =  6.680131188771972e+01;
    static constexpr double b5 = -1.328068155288572e+01;
    x = (((((a1 * r + a2) * r + a3) * r + a4) * r + a5) * r + a6) * t /
        (((((b1 * r + b2) * r + b3) * r + b4) * r + b5) * r + 1.0);
  }

  // Two Halley refinement steps on log-tail or direct tail for full double precision
  if (q >= 1e-100) {
    for (int iter = 0; iter < 2; ++iter) {
      double err = normal_sf(x) - q;
      double pdf = kInvSqrt2Pi * std::exp(-0.5 * x * x);
      if (pdf <= 0.0) break;
      double u = err / pdf;
      x += u / (1.0 - 0.5 * x * u);
    }
  } else {
    // Log-space Newton refinement using erfcx(z) = exp(z^2) * erfc(z) asymptotic continued fraction
    // log(normal_sf(x)) = -0.5*x^2 - log(2) + log(erfcx(x/sqrt(2)))
    double target = std::log(q);
    for (int iter = 0; iter < 4; ++iter) {
      double z = x * kInvSqrt2;
      // Laplace continued fraction for sqrt(pi) * z * erfcx(z) = 1 / (1 + (1/2)/(z^2 + 1/(1 + ...)))
      double inv_z2 = 1.0 / (z * z);
      double cf = 0.0;
      for (int k = 12; k >= 1; --k) {
        cf = (0.5 * k * inv_z2) / (1.0 + cf);
      }
      double erfcx_z = 1.0 / (std::sqrt(kPi) * z * (1.0 + cf));
      double log_sf = -0.5 * x * x + std::log(0.5 * erfcx_z);
      // d/dx log(sf(x)) = -pdf(x)/sf(x) = -sqrt(2/pi) / erfcx(z)
      double deriv = -(2.0 * kInvSqrt2Pi) / erfcx_z;
      double step = (log_sf - target) / deriv;
      x -= step;
      if (std::abs(step) <= 1e-14 * x) break;
    }
  }

  return upper ? x : -x;
}

// Chi-squared (df=1) upper quantile: x such that P(chi2_1 >= x) = p.
// Exact identity: chi2_1 = Z^2, so P(Z^2 >= x) = 2 * P(Z >= sqrt(x)) = p => x = (normal_isf(p/2))^2.
inline double chi2_df1_isf(double p) {
  p = clamp_pval(p);
  double z = normal_isf(0.5 * p);
  return z * z;
}

// Regularized upper incomplete gamma Q(a, x) = Gamma(a, x) / Gamma(a)
inline double gamma_q(double a, double x) {
  if (x <= 0.0) return 1.0;
  if (a <= 0.0) return 0.0;

  // Special exact cases
  if (a == 0.5) return std::erfc(std::sqrt(x));
  if (a == 1.0) return std::exp(-x);

  double log_pref = a * std::log(x) - x - std::lgamma(a);
  if (x < a + 1.0) {
    // Series for P(a, x), then Q = 1 - P
    double ap = a;
    double term = 1.0 / a;
    double sum = term;
    for (int n = 1; n <= 1000; ++n) {
      ap += 1.0;
      term *= x / ap;
      sum += term;
      if (std::abs(term) < std::abs(sum) * 1e-15) break;
    }
    double p = sum * std::exp(log_pref);
    double q = 1.0 - p;
    return q < 0.0 ? 0.0 : (q > 1.0 ? 1.0 : q);
  } else {
    // Modified Lentz continued fraction for Q(a, x)
    constexpr double kTiny = 1e-300;
    double b = x + 1.0 - a;
    double c = 1.0 / kTiny;
    double d = 1.0 / b;
    double h = d;
    for (int i = 1; i <= 1000; ++i) {
      double an = -static_cast<double>(i) * (static_cast<double>(i) - a);
      b += 2.0;
      d = an * d + b;
      if (std::abs(d) < kTiny) d = kTiny;
      c = b + an / c;
      if (std::abs(c) < kTiny) c = kTiny;
      d = 1.0 / d;
      double del = d * c;
      h *= del;
      if (std::abs(del - 1.0) < 1e-15) break;
    }
    if (log_pref < -745.0) return 0.0;
    double q = std::exp(log_pref) * h;
    return q < 0.0 ? 0.0 : (q > 1.0 ? 1.0 : q);
  }
}

// Chi-squared upper tail P(chi2_df >= x)
inline double chi2_sf(double df, double x) {
  if (x <= 0.0) return 1.0;
  if (df == 1.0) return std::erfc(std::sqrt(0.5 * x));
  if (df == 2.0) return std::exp(-0.5 * x);
  return gamma_q(0.5 * df, 0.5 * x);
}

// Regularized incomplete beta I_x(a, b) via Lentz continued fraction
inline double betainc_cf(double a, double b, double x) {
  constexpr double kTiny = 1e-300;
  double qab = a + b;
  double qap = a + 1.0;
  double qam = a - 1.0;
  double c = 1.0;
  double d = 1.0 - qab * x / qap;
  if (std::abs(d) < kTiny) d = kTiny;
  d = 1.0 / d;
  double h = d;
  for (int m = 1; m <= 1000; ++m) {
    double m2 = 2.0 * m;
    double aa = m * (b - m) * x / ((qam + m2) * (a + m2));
    d = 1.0 + aa * d;
    if (std::abs(d) < kTiny) d = kTiny;
    c = 1.0 + aa / c;
    if (std::abs(c) < kTiny) c = kTiny;
    d = 1.0 / d;
    h *= d * c;
    aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2));
    d = 1.0 + aa * d;
    if (std::abs(d) < kTiny) d = kTiny;
    c = 1.0 + aa / c;
    if (std::abs(c) < kTiny) c = kTiny;
    d = 1.0 / d;
    double del = d * c;
    h *= del;
    if (std::abs(del - 1.0) < 1e-15) break;
  }
  return h;
}

inline double betainc(double a, double b, double x) {
  if (x <= 0.0) return 0.0;
  if (x >= 1.0) return 1.0;
  double log_bt = std::lgamma(a + b) - std::lgamma(a) - std::lgamma(b) +
                  a * std::log(x) + b * std::log(1.0 - x);
  double bt = (log_bt < -745.0) ? 0.0 : std::exp(log_bt);
  if (x < (a + 1.0) / (a + b + 2.0)) {
    return bt * betainc_cf(a, b, x) / a;
  } else {
    return 1.0 - bt * betainc_cf(b, a, 1.0 - x) / b;
  }
}

// Student-t upper tail P(T_df > t)
inline double student_t_sf(double df, double t) {
  if (!std::isfinite(t)) throw std::runtime_error("Non-finite t-statistic");
  if (t == 0.0) return 0.5;
  double x = df / (df + t * t);
  double half_two_sided = 0.5 * betainc(0.5 * df, 0.5, x);
  return (t > 0.0) ? half_two_sided : (1.0 - half_two_sided);
}

// Fudge adjustment used for Brown's df=1 reference bound in Imhof convergence gating
inline double fudge_pval(double p, double fudge = 1.025, double fudge_min = 0.5) {
  p = clamp_pval(p);
  double corr = std::pow(fudge, std::log10(p));
  return std::pow(p, std::max(fudge_min, corr));
}

// Brown's scaled chi-squared reference p-value for sum_k lambda_k * chi2_1
inline double brown_df1_pval(const double* lambda, int ncomp, double value) {
  if (value < kDblMin) value = kDblMin;
  if (ncomp <= 1) {
    return chi2_sf(1.0, value / lambda[0]);
  }
  double mean = 0.0, var = 0.0;
  for (int i = 0; i < ncomp; ++i) {
    mean += lambda[i];
    var += lambda[i] * lambda[i];
  }
  var *= 2.0;
  double df = 2.0 * mean * mean / var;
  double inv_scale = 2.0 * mean / var;
  return fudge_pval(chi2_sf(df, inv_scale * value));
}

// Adaptive Gauss-Kronrod quadrature on [a, b] using a symmetric rule (half-table)
template <int HalfN, typename Func>
double gk_integrate_interval(const Func& f, double a, double b,
                             const double (&X)[HalfN], const double (&WK)[HalfN],
                             const double (&WG)[HalfN], double& err_out, double& L1_out) {
  double half_len = 0.5 * (b - a);
  double mid = 0.5 * (a + b);

  double f0 = f(mid);
  double res_k = WK[0] * f0;
  double res_g = WG[0] * f0;
  double abs_sum = WK[0] * std::abs(f0);

  for (int i = 1; i < HalfN; ++i) {
    double dx = half_len * X[i];
    double f_pos = f(mid + dx);
    double f_neg = f(mid - dx);
    double f_sum = f_pos + f_neg;
    res_k += WK[i] * f_sum;
    if (WG[i] != 0.0) res_g += WG[i] * f_sum;
    abs_sum += WK[i] * (std::abs(f_pos) + std::abs(f_neg));
  }

  double ik = res_k * half_len;
  double ig = res_g * half_len;
  L1_out = abs_sum * std::abs(half_len);
  err_out = std::abs(ik - ig);
  return ik;
}

// Globally adaptive Gauss-Kronrod quadrature on finite [a, b]
template <int HalfN, typename Func>
double gk_integrate_finite(const Func& f, double a, double b,
                           const double (&X)[HalfN], const double (&WK)[HalfN],
                           const double (&WG)[HalfN], int max_subdivisions, double abs_tol, double rel_tol) {
  struct Interval {
    double a, b, val, err;
    bool operator<(const Interval& o) const { return err < o.err; }
  };

  double err0 = 0.0, l10 = 0.0;
  double val0 = gk_integrate_interval<HalfN>(f, a, b, X, WK, WG, err0, l10);
  double total_val = val0;
  double total_err = err0;

  if (total_err <= std::max(abs_tol, rel_tol * std::abs(total_val))) {
    return total_val;
  }

  std::priority_queue<Interval> pq;
  pq.push({a, b, val0, err0});

  for (int iter = 0; iter < max_subdivisions && !pq.empty(); ++iter) {
    if (total_err <= std::max(abs_tol, rel_tol * std::abs(total_val))) break;

    Interval cur = pq.top();
    pq.pop();
    if ((cur.b - cur.a) <= 1e-14 * (std::abs(cur.a) + std::abs(cur.b) + 1e-15)) continue;

    double mid = 0.5 * (cur.a + cur.b);
    double el = 0.0, l1l = 0.0, er = 0.0, l1r = 0.0;
    double vl = gk_integrate_interval<HalfN>(f, cur.a, mid, X, WK, WG, el, l1l);
    double vr = gk_integrate_interval<HalfN>(f, mid, cur.b, X, WK, WG, er, l1r);

    total_val += (vl + vr) - cur.val;
    total_err += (el + er) - cur.err;

    if (el > 0.0) pq.push({cur.a, mid, vl, el});
    if (er > 0.0) pq.push({mid, cur.b, vr, er});
  }
  return total_val;
}

// Cohen-Villegas-Zagier (2000) convergence acceleration for alternating series sum_{k=0}^{n-1} (-1)^k a_k
// where terms[k] already carry alternating signs (+, -, +, - or -, +, -, +).
inline double cvz_alternating_sum(const std::vector<double>& terms) {
  int n = static_cast<int>(terms.size());
  if (n == 0) return 0.0;
  // Normalize sign so first term is positive
  double sign = (terms[0] >= 0.0) ? 1.0 : -1.0;
  double d = std::pow(3.0 + std::sqrt(8.0), n);
  d = 0.5 * (d + 1.0 / d);
  double b = -1.0;
  double c = -d;
  double s = 0.0;
  for (int k = 0; k < n; ++k) {
    c = b - c;
    double ak = std::abs(terms[k]);
    // Respect exact sign of terms[k] relative to expected (-1)^k * sign
    double signed_k = ((k & 1) == 0 ? 1.0 : -1.0) * (sign * terms[k]);
    s += c * signed_k;
    b = static_cast<double>(k + n) * static_cast<double>(k - n) * b /
        ((k + 0.5) * static_cast<double>(k + 1));
    (void)ak;
  }
  return sign * (s / d);
}

// Shared lazy thread-safe pool of 1,000,000 + 2*1024 independent chi2_1 draws in float32
// (4 MB fits in L2/L3 cache, 4x-8x SIMD throughput, clean-room subblock shifting for 1e9 draws).
struct Chisq1Pool {
  std::vector<float> vals;
  float max_val = 0.0f;
};

inline const Chisq1Pool& get_chisq1_pool() {
  static const Chisq1Pool pool = []() {
    constexpr size_t kBaseSize = 1000000;
    constexpr size_t kPoolSize = 2 * kBaseSize;
    Chisq1Pool p;
    p.vals.resize(kPoolSize);
    std::mt19937_64 rng(12345ULL);
    // Portable Box-Muller (identical across libc++/libstdc++, ~3x faster than std::normal_distribution)
    constexpr double kInv53 = 1.0 / 9007199254740992.0;  // 2^-53
    float mv = 0.0f;
    size_t i = 0;
    while (i < kBaseSize) {
      double u1 = (static_cast<double>(rng() >> 11) + 0.5) * kInv53;
      double u2 = static_cast<double>(rng() >> 11) * kInv53;
      double r = std::sqrt(-2.0 * std::log(u1));
      double ang = 2.0 * kPi * u2;
      double z0 = r * std::cos(ang);
      float c0 = static_cast<float>(z0 * z0);
      p.vals[i++] = c0;
      if (c0 > mv) mv = c0;
      if (i < kBaseSize) {
        double z1 = r * std::sin(ang);
        float c1 = static_cast<float>(z1 * z1);
        p.vals[i++] = c1;
        if (c1 > mv) mv = c1;
      }
    }
    // Wrap second half so circular offsets b*100000 + idx + i0 need zero modulo!
    std::memcpy(p.vals.data() + kBaseSize, p.vals.data(), kBaseSize * sizeof(float));
    p.max_val = mv;
    return p;
  }();
  return pool;
}

// Fast adaptive empirical backstop for P(sum_k lambda_k * chi2_1 >= obs) up to 1e9 draws.
// Uses circular subblock combination (10 subblocks x 1M draws x 1000 shifts = 1e9 draws),
// exact O(1) global & per-subblock upper-bound shortcuts, L1-tiled float32 SIMD construction,
// and exact Cramér-weighted Pigeonhole sparse scanning (0-bit identical to dense 1e9 scan!).
inline double empirical_chisq_sum_pval(const double* lambda, int ncomp, double obs,
                                       int max_iter = 1000000000, int adap_thresh = 1000) {
  constexpr int kBlockIter = 1000000;
  constexpr int kMaxBlocks = 10;
  constexpr int kL1Tile = 2048;
  const auto& pool = get_chisq1_pool();
  const float* base = pool.vals.data();
  const float fobs = static_cast<float>(obs);

  // Exact O(ncomp) global upper-bound check: if pool_max * sum(lambda) < obs,
  // 0 hits across all 1e9 draws is mathematically guaranteed!
  std::vector<float> flam(ncomp);
  double sum_lam = 0.0;
  for (int k = 0; k < ncomp; ++k) {
    flam[k] = static_cast<float>(lambda[k]);
    sum_lam += lambda[k];
  }
  if (sum_lam * static_cast<double>(pool.max_val) < obs) {
    if (imhof_prof().enabled) imhof_prof().n_emp_shortcut.fetch_add(1, std::memory_order_relaxed);
    return 0.5 / static_cast<double>(max_iter);
  }

  // Stage 1: Quick adaptive exit for non-extreme genes (1k -> 10k -> 100k draws, < 1 ms)
  alignas(64) float tile_buf[kL1Tile];
  int done = 0;
  int count = 0;
  const int quick_cap = std::min(100000, std::min(kBlockIter, max_iter));
  for (int target = 1000; count < adap_thresh && done < quick_cap; target = std::min(target * 10, quick_cap)) {
    for (int i0 = done; i0 < target; i0 += kL1Tile) {
      int len = std::min(kL1Tile, target - i0);
      const float* src0 = base + i0;
      float l0 = flam[0];
      for (int i = 0; i < len; ++i) tile_buf[i] = l0 * src0[i];
      int k = 1;
      for (; k + 3 < ncomp; k += 4) {
        const float* s0 = base + i0 + 2 * k;
        const float* s1 = base + i0 + 2 * (k + 1);
        const float* s2 = base + i0 + 2 * (k + 2);
        const float* s3 = base + i0 + 2 * (k + 3);
        float lk0 = flam[k], lk1 = flam[k + 1], lk2 = flam[k + 2], lk3 = flam[k + 3];
        for (int i = 0; i < len; ++i) {
          tile_buf[i] += (lk0 * s0[i] + lk1 * s1[i]) + (lk2 * s2[i] + lk3 * s3[i]);
        }
      }
      for (; k < ncomp; ++k) {
        const float* srck = base + i0 + 2 * k;
        float lk = flam[k];
        for (int i = 0; i < len; ++i) tile_buf[i] += lk * srck[i];
      }
      int hits = 0;
      for (int i = 0; i < len; ++i) hits += (tile_buf[i] >= fobs) ? 1 : 0;
      count += hits;
    }
    done = target;
  }
  if (count >= adap_thresh || done >= max_iter) {
    return (count > 0) ? (static_cast<double>(count) / static_cast<double>(done))
                       : (0.5 / static_cast<double>(max_iter));
  }

  // Stage 2: Build <= 10 sub-blocks ONCE in L1-tiled float32 SIMD (4-way unrolled)
  // and compute exact per-subblock maxima, means, and max eigenvalues in one pass!
  const int n_shifts = std::max(1, max_iter / kBlockIter);
  const int avail_sub = std::min(kMaxBlocks, ncomp);
  const int margin = avail_sub * n_shifts + 16;
  std::vector<std::vector<float>> sub(avail_sub);
  double sub_max[kMaxBlocks] = {};
  double sub_mu[kMaxBlocks] = {};
  double sub_lmax[kMaxBlocks] = {};
  double max_possible = 0.0;
  std::vector<int> k_list;
  k_list.reserve((ncomp + avail_sub - 1) / avail_sub);

  for (int b = 0; b < avail_sub; ++b) {
    sub[b].resize(static_cast<size_t>(kBlockIter + margin));
    k_list.clear();
    double mu_b = 0.0, lmax_b = 0.0;
    for (int k = b; k < ncomp; k += avail_sub) {
      k_list.push_back(k);
      mu_b += lambda[k];
      if (lambda[k] > lmax_b) lmax_b = lambda[k];
    }
    sub_mu[b] = mu_b;
    sub_lmax[b] = std::max(lmax_b, 1e-12);

    float* dst_full = sub[b].data();
    float mb = 0.0f;
    const size_t nk = k_list.size();
    // Disjoint 100,000-element offset per subblock guarantees zero component collisions across all 1,000 shifts!
    const float* b_base = base + static_cast<size_t>(b) * 100000ULL;
    for (int i0 = 0; i0 < kBlockIter; i0 += kL1Tile) {
      int len = std::min(kL1Tile, kBlockIter - i0);
      float* dst = dst_full + i0;
      int k0 = k_list[0];
      const float* src0 = b_base + i0;
      float l0 = flam[k0];
      for (int i = 0; i < len; ++i) dst[i] = l0 * src0[i];
      size_t idx = 1;
      for (; idx + 3 < nk; idx += 4) {
        const float* s0 = b_base + i0 + idx;
        const float* s1 = b_base + i0 + idx + 1;
        const float* s2 = b_base + i0 + idx + 2;
        const float* s3 = b_base + i0 + idx + 3;
        float lk0 = flam[k_list[idx]], lk1 = flam[k_list[idx + 1]];
        float lk2 = flam[k_list[idx + 2]], lk3 = flam[k_list[idx + 3]];
        for (int i = 0; i < len; ++i) {
          dst[i] += (lk0 * s0[i] + lk1 * s1[i]) + (lk2 * s2[i] + lk3 * s3[i]);
        }
      }
      for (; idx < nk; ++idx) {
        int k = k_list[idx];
        const float* srck = b_base + i0 + idx;
        float lk = flam[k];
        for (int i = 0; i < len; ++i) dst[i] += lk * srck[i];
      }
      for (int i = 0; i < len; ++i) {
        if (dst[i] > mb) mb = dst[i];
      }
    }
    sub_max[b] = static_cast<double>(mb);
    max_possible += sub_max[b];
  }

  // Exact upper bound: if sum of per-subblock maxima < obs, NO draw across all 1e9 shifts can reach obs!
  if (max_possible < obs) {
    if (imhof_prof().enabled) imhof_prof().n_emp_shortcut.fetch_add(1, std::memory_order_relaxed);
    return (count > 0) ? (static_cast<double>(count) / static_cast<double>(max_iter))
                       : (0.5 / static_cast<double>(max_iter));
  }
  if (imhof_prof().enabled) imhof_prof().n_emp_shifts.fetch_add(1, std::memory_order_relaxed);

  // Reset count/done to run exact shifts off = 0 .. n_shifts-1 directly on sub[0..avail_sub-1]
  // (off=0 covers the full 1M primary draws without doing a separate 1M pass!)
  count = 0;
  done = 0;

  // Wrap tail for zero-branch shifted reads
  for (int b = 0; b < avail_sub; ++b) {
    std::memcpy(sub[b].data() + kBlockIter, sub[b].data(), static_cast<size_t>(margin) * sizeof(float));
  }

  // Exact 0-bit Cramér-Weighted Pigeonhole Sparse Scanner:
  // Equalize tail rate (thresh[b] - mu_b) / lam_max_b across subblocks with cap-and-redistribute
  // at sub_max[b], guaranteeing sum_b min(thresh[b], sub_max[b]) < obs!
  double thresh_d[kMaxBlocks] = {};
  float thresh[kMaxBlocks] = {};
  const double target_sum = obs * (1.0 - 1e-6);
  bool capped[kMaxBlocks] = {};
  double rem_target = target_sum;
  for (int b = 0; b < avail_sub; ++b) thresh_d[b] = sub_mu[b];
  rem_target -= sum_lam;
  if (rem_target > 0.0) {
    for (int iter = 0; iter < avail_sub; ++iter) {
      double w_sum = 0.0;
      for (int b = 0; b < avail_sub; ++b) {
        if (!capped[b]) w_sum += sub_lmax[b];
      }
      if (w_sum <= 0.0) break;
      bool any_new_cap = false;
      double excess = 0.0;
      for (int b = 0; b < avail_sub; ++b) {
        if (capped[b]) continue;
        double cand = thresh_d[b] + rem_target * (sub_lmax[b] / w_sum);
        double cap_val = sub_max[b] * (1.0 + 1e-5) + 1e-6;
        if (cand >= cap_val) {
          excess += (cand - sub_max[b]);
          thresh_d[b] = cap_val;
          capped[b] = true;
          any_new_cap = true;
        } else {
          thresh_d[b] = cand;
        }
      }
      if (!any_new_cap) break;
      rem_target = excess;
    }
  } else {
    double sc = target_sum / std::max(max_possible, 1e-12);
    for (int b = 0; b < avail_sub; ++b) thresh_d[b] = sub_max[b] * sc;
  }

  // Safety invariant check: sum of effective upper bounds when every sub[b] < thresh[b] must be < obs!
  double eff_sum = 0.0;
  for (int b = 0; b < avail_sub; ++b) {
    thresh[b] = static_cast<float>(thresh_d[b]);
    eff_sum += std::min(static_cast<double>(thresh[b]), sub_max[b]);
  }
  if (eff_sum >= obs * (1.0 - 1e-5)) {
    double sc = (obs / max_possible) * (1.0 - 1e-5);
    for (int b = 0; b < avail_sub; ++b) thresh[b] = static_cast<float>(sub_max[b] * sc);
  }

  std::vector<std::vector<int>> hot(avail_sub);
  size_t total_hot = 0;
  for (int b = 0; b < avail_sub; ++b) {
    float tb = thresh[b];
    const float* sb = sub[b].data();
    auto& hb = hot[b];
    for (int r = 0; r < kBlockIter; ++r) {
      if (sb[r] >= tb) hb.push_back(r);
    }
    total_hot += hb.size();
  }

  if (total_hot * static_cast<size_t>(n_shifts) <= 50000000ULL) {
    for (int off = 0; done < max_iter && count < adap_thresh; ++off) {
      int shift_hits = 0;
      const float* ptrs[kMaxBlocks];
      for (int b = 0; b < avail_sub; ++b) ptrs[b] = sub[b].data() + b * off;
      for (int b = 0; b < avail_sub; ++b) {
        const int boff = b * off;
        const auto& hb = hot[b];
        if (hb.empty()) continue;
        if (avail_sub == 10) {
          const float* s0 = ptrs[0]; const float* s1 = ptrs[1]; const float* s2 = ptrs[2];
          const float* s3 = ptrs[3]; const float* s4 = ptrs[4]; const float* s5 = ptrs[5];
          const float* s6 = ptrs[6]; const float* s7 = ptrs[7]; const float* s8 = ptrs[8];
          const float* s9 = ptrs[9];
          for (int r : hb) {
            int i = r - boff;
            if (i < 0) i += kBlockIter;
            float v = ((s0[i] + s1[i]) + (s2[i] + s3[i])) +
                      ((s4[i] + s5[i]) + (s6[i] + s7[i])) + (s8[i] + s9[i]);
            if (v >= fobs) {
              bool first = true;
              for (int c = 0; c < b; ++c) {
                if (ptrs[c][i] >= thresh[c]) { first = false; break; }
              }
              if (first) ++shift_hits;
            }
          }
        } else {
          for (int r : hb) {
            int i = r - boff;
            if (i < 0) i += kBlockIter;
            float v = ptrs[0][i];
            for (int c = 1; c < avail_sub; ++c) v += ptrs[c][i];
            if (v >= fobs) {
              bool first = true;
              for (int c = 0; c < b; ++c) {
                if (ptrs[c][i] >= thresh[c]) { first = false; break; }
              }
              if (first) ++shift_hits;
            }
          }
        }
      }
      count += shift_hits;
      done += kBlockIter;
    }
    if (count > 0) return static_cast<double>(count) / static_cast<double>(done);
    return 0.5 / static_cast<double>(max_iter);
  }

  // Dense fallback (only if > 50M hot candidates): exact 256-draw block-max tile pruning
  constexpr int kBlkShift = 8;
  constexpr int kBlkSize = 1 << kBlkShift;  // 256
  const int total_len = kBlockIter + margin;
  const int n_blks_total = (total_len + kBlkSize - 1) >> kBlkShift;
  const int n_tiles = (kBlockIter + kBlkSize - 1) >> kBlkShift;
  std::vector<std::vector<float>> blk_max(avail_sub, std::vector<float>(n_blks_total + 1, 0.0f));
  for (int b = 0; b < avail_sub; ++b) {
    const float* sb = sub[b].data();
    float* bm = blk_max[b].data();
    for (int t = 0; t < n_blks_total; ++t) {
      int a = t << kBlkShift;
      int e = std::min(a + kBlkSize, total_len);
      float m = 0.0f;
      for (int i = a; i < e; ++i) {
        if (sb[i] > m) m = sb[i];
      }
      bm[t] = m;
    }
    bm[n_blks_total] = 0.0f;
  }

  for (int off = 0; done < max_iter && count < adap_thresh; ++off) {
    int shift_hits = 0;
    if (avail_sub == 10) {
      const float* __restrict__ s0 = sub[0].data();
      const float* __restrict__ s1 = sub[1].data() + 1 * off;
      const float* __restrict__ s2 = sub[2].data() + 2 * off;
      const float* __restrict__ s3 = sub[3].data() + 3 * off;
      const float* __restrict__ s4 = sub[4].data() + 4 * off;
      const float* __restrict__ s5 = sub[5].data() + 5 * off;
      const float* __restrict__ s6 = sub[6].data() + 6 * off;
      const float* __restrict__ s7 = sub[7].data() + 7 * off;
      const float* __restrict__ s8 = sub[8].data() + 8 * off;
      const float* __restrict__ s9 = sub[9].data() + 9 * off;
      const float* __restrict__ m0 = blk_max[0].data();
      const float* __restrict__ m1 = blk_max[1].data();
      const float* __restrict__ m2 = blk_max[2].data();
      const float* __restrict__ m3 = blk_max[3].data();
      const float* __restrict__ m4 = blk_max[4].data();
      const float* __restrict__ m5 = blk_max[5].data();
      const float* __restrict__ m6 = blk_max[6].data();
      const float* __restrict__ m7 = blk_max[7].data();
      const float* __restrict__ m8 = blk_max[8].data();
      const float* __restrict__ m9 = blk_max[9].data();
      const int o1 = 1 * off, o2 = 2 * off, o3 = 3 * off, o4 = 4 * off, o5 = 5 * off;
      const int o6 = 6 * off, o7 = 7 * off, o8 = 8 * off, o9 = 9 * off;

      for (int t = 0; t < n_tiles; ++t) {
        const int i0 = t << kBlkShift;
        const int tb1 = (i0 + o1) >> kBlkShift;
        const int tb2 = (i0 + o2) >> kBlkShift;
        const int tb3 = (i0 + o3) >> kBlkShift;
        const int tb4 = (i0 + o4) >> kBlkShift;
        const int tb5 = (i0 + o5) >> kBlkShift;
        const int tb6 = (i0 + o6) >> kBlkShift;
        const int tb7 = (i0 + o7) >> kBlkShift;
        const int tb8 = (i0 + o8) >> kBlkShift;
        const int tb9 = (i0 + o9) >> kBlkShift;
        float ub = m0[t] +
                   std::max(m1[tb1], m1[tb1 + 1]) + std::max(m2[tb2], m2[tb2 + 1]) +
                   std::max(m3[tb3], m3[tb3 + 1]) + std::max(m4[tb4], m4[tb4 + 1]) +
                   std::max(m5[tb5], m5[tb5 + 1]) + std::max(m6[tb6], m6[tb6 + 1]) +
                   std::max(m7[tb7], m7[tb7 + 1]) + std::max(m8[tb8], m8[tb8 + 1]) +
                   std::max(m9[tb9], m9[tb9 + 1]);
        if (ub < fobs) continue;

        const int i1 = std::min(i0 + kBlkSize, kBlockIter);
        int hits = 0;
        for (int i = i0; i < i1; ++i) {
          float v = ((s0[i] + s1[i]) + (s2[i] + s3[i])) +
                    ((s4[i] + s5[i]) + (s6[i] + s7[i])) + (s8[i] + s9[i]);
          hits += (v >= fobs) ? 1 : 0;
        }
        shift_hits += hits;
      }
    } else {
      const float* ptrs[kMaxBlocks];
      for (int b = 0; b < avail_sub; ++b) ptrs[b] = sub[b].data() + b * off;
      for (int t = 0; t < n_tiles; ++t) {
        const int i0 = t << kBlkShift;
        float ub = blk_max[0][t];
        for (int b = 1; b < avail_sub; ++b) {
          int tb = (i0 + b * off) >> kBlkShift;
          ub += std::max(blk_max[b][tb], blk_max[b][tb + 1]);
        }
        if (ub < fobs) continue;
        const int i1 = std::min(i0 + kBlkSize, kBlockIter);
        int hits = 0;
        for (int i = i0; i < i1; ++i) {
          float v = ptrs[0][i];
          for (int b = 1; b < avail_sub; ++b) v += ptrs[b][i];
          hits += (v >= fobs) ? 1 : 0;
        }
        shift_hits += hits;
      }
    }
    count += shift_hits;
    done += kBlockIter;
  }

  if (count > 0) return static_cast<double>(count) / static_cast<double>(done);
  return 0.5 / static_cast<double>(max_iter);
}

// Recursive adaptive GK-61 on [a, b] matching MAGMA v1.10's Gauss-Kronrod error rule,
// with L1 roundoff floor and high safety budget (65536) so depth<=15 never truncates early.
template <int HalfN, typename Func>
double gk_adaptive_rec_m1_1(const Func& f, double a, double b,
                            const double (&X)[HalfN], const double (&WK)[HalfN],
                            const double (&WG)[HalfN], int max_levels, double tol, double abs_tol,
                            int& budget) {
  --budget;
  double half_len = 0.5 * (b - a);
  double mid = 0.5 * (a + b);

  double f0 = f(mid);
  double res_k = WK[0] * f0;
  double res_g = WG[0] * f0;
  double abs_sum = WK[0] * std::abs(f0);
  for (int i = 1; i < HalfN; ++i) {
    double dx = half_len * X[i];
    double fp = f(mid + dx);
    double fm = f(mid - dx);
    double f_sum = fp + fm;
    res_k += WK[i] * f_sum;
    if (WG[i] != 0.0) res_g += WG[i] * f_sum;
    abs_sum += WK[i] * (std::abs(fp) + std::abs(fm));
  }

  double estimate = half_len * res_k;
  double diff_kg = std::abs(res_k - res_g);
  double roundoff_floor = abs_sum * (4.0 * kDblEps);
  double abs_tol1 = std::abs(estimate * tol);
  if (abs_tol == 0.0) abs_tol = abs_tol1;

  if (max_levels > 0 && budget > 0 &&
      diff_kg > roundoff_floor && abs_tol1 < diff_kg && abs_tol < diff_kg) {
    return gk_adaptive_rec_m1_1<HalfN>(f, a, mid, X, WK, WG, max_levels - 1, tol, 0.5 * abs_tol, budget) +
           gk_adaptive_rec_m1_1<HalfN>(f, mid, b, X, WK, WG, max_levels - 1, tol, 0.5 * abs_tol, budget);
  }
  return estimate;
}

template <int HalfN, typename Func>
double gk_integrate_inf_compat(const Func& f, const double (&X)[HalfN],
                               const double (&WK)[HalfN], const double (&WG)[HalfN],
                               int max_depth, double tol, int max_panels = 65536) {
  auto transformed = [&](double t) -> double {
    double z = 1.0 / (t + 1.0);
    double u = 2.0 * z - 1.0;
    double val = f(u);
    if (!std::isfinite(val)) return 0.0;
    return val * z * z;
  };
  int budget = max_panels;
  return 2.0 * gk_adaptive_rec_m1_1<HalfN>(transformed, -1.0, 1.0, X, WK, WG, max_depth, tol, 0.0, budget);
}

// Branchless 53-bit exact (<= 1 ULP, max err 2.22e-16 on [0, 1e6]) atan(x) for x >= 0.
// Auto-vectorizes cleanly to AVX2/NEON FMA without calling scalar libm atan()!
inline double fast_atan_pos(double x) {
  constexpr double kTanPi8 = 0.4142135623730950488016887242097;
  constexpr double kTan3Pi8 = 2.4142135623730950488016887242097;
  constexpr double kPi4 = 0.78539816339744830961566084581988;
  constexpr double kPi2 = 1.5707963267948966192313216916398;
  // Single-division range reduction into |z| <= tan(pi/8)
  bool gt2 = (x > kTan3Pi8);
  bool gt1 = (x > kTanPi8);
  double num = gt2 ? -1.0 : (gt1 ? (x - 1.0) : x);
  double den = gt2 ? x : (gt1 ? (x + 1.0) : 1.0);
  double base = gt2 ? kPi2 : (gt1 ? kPi4 : 0.0);
  double z = num / den;
  double w = z * z;
  // Degree-9 minimax Chebyshev polynomial for (atan(z) - z) / z^3 on w in [0, tan(pi/8)^2]
  double p = 2.27505269933616708e-02;
  p = p * w + (-4.48333462227288593e-02);
  p = p * w + 5.73633216590764272e-02;
  p = p * w + (-6.64961369529166874e-02);
  p = p * w + 7.69105515839314940e-02;
  p = p * w + (-9.09085255717604901e-02);
  p = p * w + 1.11111096365343609e-01;
  p = p * w + (-1.42857142660966191e-01);
  p = p * w + 1.99999999998984074e-01;
  p = p * w + (-3.33333333333332482e-01);
  return base + (z + z * w * p);
}

// Exact Imhof (1961) p-value for P(sum_{k=0}^{ncomp-1} lambda[k] * chi2_1 >= obs).
// Default mode (exact_mode=false): MAGMA v1.10-compatible adaptive GK-61 on [0, inf),
// automatically falling back to panelled u-space GK-61 + Neumaier summation if the rational map
// hits tail oscillation cancellation before resorting to the 1e9 empirical backstop.
// Exact mode (exact_mode=true): always uses panelled GK-61 + Neumaier + CVZ.
inline double imhof_pvalue(const double* lambda, int ncomp, double obs,
                           double pval_cutoff = 1e-25, bool exact_mode = false) {
  if (!std::isfinite(obs)) throw std::runtime_error("Non-finite chi-square sum statistic");
  if (obs < kDblMin) obs = kDblMin;
  if (ncomp <= 0) throw std::runtime_error("No eigenvalues for Imhof p-value");
  if (ncomp == 1) return chi2_sf(1.0, obs / lambda[0]);

  double ref_pval = brown_df1_pval(lambda, ncomp, obs);
  if (ref_pval <= 0.0) ref_pval = kDblMin;

  std::vector<double> lam_sq(ncomp);
  double sum_lam = 0.0;
  for (int i = 0; i < ncomp; ++i) {
    lam_sq[i] = lambda[i] * lambda[i];
    sum_lam += lambda[i];
  }

  const double* __restrict__ lam_ptr = lambda;
  const double* __restrict__ lsq_ptr = lam_sq.data();
  auto integrand = [&](double u) -> double {
    if (u <= 0.0) return 0.5 * (sum_lam - obs);
    double theta = 0.0;
    double log_rho = 0.0;
    double usq = u * u;
    double rho_prod = 1.0;
    // Dependency-free 8-wide SIMD-vectorizable block with deterministic tree reduction
    // (auto-vectorizes to NEON/AVX2 FMA even under strict IEEE-754 without -ffast-math!)
    int i = 0;
    for (; i + 8 <= ncomp; i += 8) {
      double tv[8], rv[8];
      for (int k = 0; k < 8; ++k) {
        tv[k] = fast_atan_pos(u * lam_ptr[i + k]);
        rv[k] = 1.0 + lsq_ptr[i + k] * usq;
      }
      theta += ((tv[0] + tv[1]) + (tv[2] + tv[3])) + ((tv[4] + tv[5]) + (tv[6] + tv[7]));
      rho_prod *= ((rv[0] * rv[1]) * (rv[2] * rv[3])) * ((rv[4] * rv[5]) * (rv[6] * rv[7]));
      if (rho_prod > 1e150) {
        // When rho > (1e150)^0.25 = 3.16e37 and u in (1e-6, 1e10), |integrand(u) * z^2| < 3e-28
        // (< 1e-11 ULP of 0.5), so exact contribution to 0.5 + integral/pi is 0.0!
        if (!exact_mode && u > 1e-6 && u < 1e10) return 0.0;
        log_rho += std::log(rho_prod);
        rho_prod = 1.0;
      }
    }
    for (; i < ncomp; ++i) {
      theta += fast_atan_pos(u * lam_ptr[i]);
      rho_prod *= (1.0 + lsq_ptr[i] * usq);
      if (rho_prod > 1e150) {
        if (!exact_mode && u > 1e-6 && u < 1e10) return 0.0;
        log_rho += std::log(rho_prod);
        rho_prod = 1.0;
      }
    }
    theta = 0.5 * (theta - obs * u);
    double rho = (log_rho == 0.0) ? std::sqrt(std::sqrt(rho_prod))
                                  : std::exp(0.25 * (log_rho + std::log(rho_prod)));
    if (!std::isfinite(rho) || rho == 0.0) return 0.0;
    return std::sin(theta) / (u * rho);
  };

  if (!exact_mode) {
    auto& prof = imhof_prof();
    if (prof.enabled) prof.n_calls.fetch_add(1, std::memory_order_relaxed);
    const double eps = std::min(std::sqrt(kDblEps), std::max(kDblEps, kDblEps * 1e5));
    constexpr double kBoundLow = -5.0;
    constexpr double kBoundHigh = 2.5;

    double prob = -1.0;
    double stored_prob = 2.0;

    for (int mode = 0; prob < 0.0 && mode < 3; ++mode) {
      double integral = 0.0;
      auto tm0 = prof.enabled ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
      if (mode == 0) {
        integral = gk_integrate_inf_compat(integrand, gk::kGK61X, gk::kGK61WK, gk::kGK61WG, 15, eps, 4096);
      } else if (mode == 1) {
        integral = gk_integrate_inf_compat(integrand, gk::kGK61X, gk::kGK61WK, gk::kGK61WG, 22, eps, 16384);
      } else {
        integral = gk_integrate_inf_compat(integrand, gk::kGK61X, gk::kGK61WK, gk::kGK61WG, 25, eps * 0.1, 2048);
      }
      if (prof.enabled) {
        uint64_t dt = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - tm0).count());
        if (mode == 0) { prof.n_mode0.fetch_add(1, std::memory_order_relaxed); prof.ns_mode0.fetch_add(dt, std::memory_order_relaxed); }
        else if (mode == 1) { prof.n_mode1.fetch_add(1, std::memory_order_relaxed); prof.ns_mode1.fetch_add(dt, std::memory_order_relaxed); }
        else { prof.n_mode2.fetch_add(1, std::memory_order_relaxed); prof.ns_mode2.fetch_add(dt, std::memory_order_relaxed); }
      }
      prob = 0.5 + integral / kPi;
      if (!std::isfinite(prob) || prob > 1.0) prob = -1.0;
      if (prob == 0.0) prob = kDblMin;

      if (prob > 0.0) {
        double log_diff = std::log10(prob) - std::log10(ref_pval);
        if (log_diff < kBoundLow) prob = -1.0;
        if (log_diff > kBoundHigh) {
          stored_prob = std::min(stored_prob, prob);
          prob = -1.0;
        }
      }
      if (ref_pval < pval_cutoff) break;
    }

    if (prob < 0.0 && stored_prob <= 1.0) prob = stored_prob;
    constexpr double kMinEmp = 0.5 / 1e9;
    if (prob > 0.0) {
      double log_diff = std::log10(prob) - std::log10(ref_pval);
      if (log_diff > kBoundHigh && prob > kMinEmp) prob = -1.0;
    }
    if (prob < 0.0) {
      auto te0 = prof.enabled ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
      prob = empirical_chisq_sum_pval(lambda, ncomp, obs, 1000000000, 1000);
      if (prof.enabled) {
        uint64_t dt = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - te0).count());
        prof.ns_emp.fetch_add(dt, std::memory_order_relaxed);
      }
    }
    return clamp_pval(prob);
  }

  auto eval_theta = [&](double u) -> double {
    double th = 0.0;
    for (int i = 0; i < ncomp; ++i) th += std::atan(u * lambda[i]);
    return 0.5 * (th - obs * u);
  };

  auto eval_theta_deriv = [&](double u) -> double {
    double d = 0.0;
    double usq = u * u;
    for (int i = 0; i < ncomp; ++i) d += lambda[i] / (1.0 + lam_sq[i] * usq);
    return 0.5 * (d - obs);
  };

  // Find tight truncation point U_trunc directly from the actual envelope 1 / (u * rho(u))!
  // This avoids the loose product(lambda) bound when tiny eigenvalues exist (e.g. 4e-4 alongside 43.0).
  const double target_tol = std::max(1e-16, std::min(1e-14, ref_pval * 1e-11));
  auto eval_log_env = [&](double u) -> double {
    double log_rho = 0.0;
    double usq = u * u;
    for (int i = 0; i < ncomp; ++i) log_rho += std::log1p(lam_sq[i] * usq);
    return -std::log(u) - 0.25 * log_rho;
  };
  double max_lam = lambda[0];
  for (int i = 1; i < ncomp; ++i) max_lam = std::max(max_lam, lambda[i]);
  double u_hi = 1.0 / std::max(max_lam, 1e-12);
  const double log_env_thresh = std::log(target_tol * 1e-3);
  bool found_tight_U = false;
  for (int step = 0; step < 60; ++step) {
    if (eval_log_env(u_hi) < log_env_thresh) {
      found_tight_U = true;
      break;
    }
    u_hi *= 2.0;
    if (u_hi > 1e8) break;
  }
  double U_trunc = found_tight_U ? u_hi : 1e130;

  // Estimate number of half-oscillations in [0, U_trunc]
  double half_period = 2.0 * kPi / std::max(obs, 1e-30);
  double n_half_osc = found_tight_U ? (U_trunc / half_period) : 1e9;

  double integral = 0.0;
  bool converged = false;

  // Whenever envelope decays tightly within <= 20,000 half-oscillations (all genes with ncomp >= 5),
  // integrate [0, U_trunc] directly using panelled GK-61 + Neumaier compensated summation!
  if (found_tight_U && n_half_osc <= 20000.0) {
    int n_panels = std::max(1, static_cast<int>(std::ceil(n_half_osc / 16.0)));
    if (n_panels == 1) {
      integral = gk_integrate_finite(integrand, 0.0, U_trunc,
                                     gk::kGK61X, gk::kGK61WK, gk::kGK61WG,
                                     128, target_tol * 0.1, 1e-15);
    } else {
      double panel_w = U_trunc / static_cast<double>(n_panels);
      double sum = 0.0, comp = 0.0;
      double panel_tol = std::max(1e-16, target_tol / std::sqrt(static_cast<double>(n_panels)));
      for (int p = 0; p < n_panels; ++p) {
        double a = p * panel_w;
        double b = (p + 1 == n_panels) ? U_trunc : ((p + 1) * panel_w);
        double err_p = 0.0, l1_p = 0.0;
        double v = gk_integrate_interval(integrand, a, b,
                                         gk::kGK61X, gk::kGK61WK, gk::kGK61WG, err_p, l1_p);
        if (err_p > std::max(panel_tol, 1e-14 * std::abs(v))) {
          v = gk_integrate_finite(integrand, a, b,
                                  gk::kGK61X, gk::kGK61WK, gk::kGK61WG,
                                  64, panel_tol, 1e-15);
        }
        // Neumaier compensated sum
        double t = sum + v;
        if (std::abs(sum) >= std::abs(v)) comp += (sum - t) + v;
        else comp += (v - t) + sum;
        sum = t;
        // Early stop if integrand envelope has decayed completely below precision
        if (p >= 2 && l1_p < 1e-17) break;
      }
      integral = sum + comp;
    }
    converged = std::isfinite(integral);
  } else {
    // Small ncomp (2..5) with slowly decaying oscillatory tail:
    // Start alternating-series CVZ well inside the strictly asymptotic regime where
    // u * min(lambda) >= 4 AND theta'(u) < -0.25 * obs.
    double min_lam = lambda[0];
    for (int i = 1; i < ncomp; ++i) min_lam = std::min(min_lam, lambda[i]);
    double u_mono = std::max(4.0 / std::max(min_lam, 1e-12), 2.0 * half_period);
    if (eval_theta_deriv(u_mono) > -0.25 * obs) {
      double hi = std::max(u_mono, half_period);
      while (eval_theta_deriv(hi) > -0.25 * obs && hi < 1e12) hi *= 2.0;
      u_mono = hi;
    }
    double th_mono = eval_theta(u_mono);
    double k0 = std::floor(th_mono / kPi);
    double target_th = k0 * kPi;
    double u0 = u_mono + 0.5 * half_period;
    for (int it = 0; it < 8; ++it) {
      double fval = eval_theta(u0) - target_th;
      double dval = eval_theta_deriv(u0);
      if (std::abs(dval) < 1e-30) break;
      double step = fval / dval;
      u0 -= step;
      if (u0 < 0.0) u0 = 0.5 * half_period;
      if (std::abs(step) <= 1e-13 * (1.0 + u0)) break;
    }
    if (u0 <= 0.0) u0 = half_period;

    // 1) Integrate [0, u0] with panelled GK-61
    int n_head_panels = std::max(1, static_cast<int>(std::ceil((u0 / half_period) / 16.0)));
    double head = 0.0, comp = 0.0;
    double pw = u0 / static_cast<double>(n_head_panels);
    for (int p = 0; p < n_head_panels; ++p) {
      double a = p * pw;
      double b = (p + 1 == n_head_panels) ? u0 : ((p + 1) * pw);
      double v = gk_integrate_finite(integrand, a, b,
                                     gk::kGK61X, gk::kGK61WK, gk::kGK61WG,
                                     64, target_tol * 0.1, 1e-15);
      double t = head + v;
      if (std::abs(head) >= std::abs(v)) comp += (head - t) + v;
      else comp += (v - t) + head;
      head = t;
    }
    head += comp;

    // 2) Integrate consecutive exact half-cycles [u_m, u_{m+1}] and apply CVZ acceleration
    constexpr int kCvzTerms = 22;
    std::vector<double> half_terms;
    half_terms.reserve(kCvzTerms);
    double u_prev = u0;
    double th_prev = target_th;
    double direct_tail = 0.0;
    bool tail_done = false;
    for (int m = 0; m < kCvzTerms; ++m) {
      double th_next = th_prev - kPi;
      double u_next = u_prev + half_period;
      for (int it = 0; it < 6; ++it) {
        double fval = eval_theta(u_next) - th_next;
        double dval = eval_theta_deriv(u_next);
        if (std::abs(dval) < 1e-30) break;
        double step = fval / dval;
        u_next -= step;
        if (std::abs(step) <= 1e-13 * (1.0 + u_next)) break;
      }
      double err_m = 0.0, l1_m = 0.0;
      double val_m = gk_integrate_interval(integrand, u_prev, u_next,
                                           gk::kGK15X, gk::kGK15WK, gk::kGK15WG, err_m, l1_m);
      if (err_m > std::max(target_tol * 0.05, 1e-14 * std::abs(val_m))) {
        val_m = gk_integrate_finite(integrand, u_prev, u_next,
                                    gk::kGK15X, gk::kGK15WK, gk::kGK15WG,
                                    64, target_tol * 0.05, 1e-15);
      }
      half_terms.push_back(val_m);
      direct_tail += val_m;
      u_prev = u_next;
      th_prev = th_next;
      if (std::abs(val_m) < target_tol * 0.01) {
        tail_done = true;
        break;
      }
    }
    double tail = tail_done ? direct_tail : cvz_alternating_sum(half_terms);
    integral = head + tail;
    converged = std::isfinite(integral);
  }

  double prob = converged ? (0.5 + integral / kPi) : -1.0;
  constexpr double kBoundLow = -5.0;
  constexpr double kBoundHigh = 2.5;
  if (!std::isfinite(prob) || prob > 1.0) prob = -1.0;
  if (prob == 0.0) prob = kDblMin;

  if (prob > 0.0) {
    double log_diff = std::log10(prob) - std::log10(ref_pval);
    if (log_diff < kBoundLow) prob = -1.0;
    constexpr double kMinEmp = 0.5 / 1e9;
    if (log_diff > kBoundHigh && prob > kMinEmp) prob = -1.0;
  }

  if (prob < 0.0) {
    // Fallback empirical simulation (same 1e9 backstop as MAGMA v1.10)
    prob = empirical_chisq_sum_pval(lambda, ncomp, obs, 1000000000, 1000);
  }
  return clamp_pval(prob);
}

// Brown's method for combining correlated block p-values via -2 * sum(log(p_b))
// cor_mat is (nblock x nblock) symmetric correlation matrix (col-major or row-major).
inline double brown_df2_aggregate(const double* block_pvals, const double* cor_mat, int nblock) {
  if (nblock == 1) return block_pvals[0];
  double stat = 0.0;
  for (int i = 0; i < nblock; ++i) {
    stat += -2.0 * std::log(clamp_pval(block_pvals[i]));
  }
  double exp_val = 2.0 * nblock;
  double cov_sum = 0.0;
  for (int i = 0; i < nblock; ++i) {
    for (int j = i + 1; j < nblock; ++j) {
      double rho = cor_mat[i * nblock + j];
      cov_sum += (rho >= 0.0) ? rho * (3.25 + 0.75 * rho) : rho * (3.27 + 0.71 * rho);
    }
  }
  double var_val = 4.0 * nblock + 2.0 * cov_sum;
  double df = 2.0 * exp_val * exp_val / var_val;
  double inv_scale = 2.0 * exp_val / var_val;
  return chi2_sf(df, inv_scale * stat);
}

}  // namespace stats
}  // namespace mc
