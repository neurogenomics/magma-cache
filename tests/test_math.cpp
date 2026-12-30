#include <cmath>
#include <cstdio>
#include <iostream>
#include <vector>

#include "blas_lapack.hpp"
#include "io_utils.hpp"
#include "math_stats.hpp"

int main() {
  using namespace mc::stats;

  // 1. Test normal_isf <-> normal_sf roundtrip across full range [1e-300, 1 - 1e-15]
  double test_ps[] = {1e-300, 1e-150, 1e-50, 1e-20, 1e-10, 1e-5, 0.001, 0.05, 0.5, 0.95, 0.99999, 1.0 - 1e-15};
  for (double p : test_ps) {
    double z = normal_isf(p);
    if (p > 1e-100) {
      double p2 = normal_sf(z);
      double rel = std::abs(p2 - p) / std::max(p, 1e-300);
      if (rel > 1e-12) {
        std::cerr << "FAIL normal_isf roundtrip p=" << p << " z=" << z << " p2=" << p2 << " rel=" << rel << "\n";
        return 1;
      }
    } else {
      // Check asymptotic identity
      if (!std::isfinite(z) || z <= 10.0) {
        std::cerr << "FAIL extreme normal_isf p=" << p << " z=" << z << "\n";
        return 1;
      }
    }
  }
  std::cout << "PASS normal_isf / normal_sf\n";

  // 2. Test chi2_df1_isf <-> chi2_sf(1, x)
  for (double p : {1e-50, 1e-12, 1e-6, 0.01, 0.5, 0.99}) {
    double x = chi2_df1_isf(p);
    double p2 = chi2_sf(1.0, x);
    double rel = std::abs(p2 - p) / p;
    if (rel > 1e-11) {
      std::cerr << "FAIL chi2_df1 roundtrip p=" << p << " x=" << x << " p2=" << p2 << "\n";
      return 1;
    }
  }
  std::cout << "PASS chi2_df1_isf / chi2_sf\n";

  // 3. Test Imhof against exact chi2_df when all lambdas = 1.0 (in exact_mode=true)!
  for (int k : {2, 5, 10, 50}) {
    std::vector<double> lam(k, 1.0);
    double obs = k * 1.8;
    double p_imhof = imhof_pvalue(lam.data(), k, obs, 1e-25, true);
    double p_exact = chi2_sf(static_cast<double>(k), obs);
    double diff = std::abs(p_imhof - p_exact);
    if (diff > 1e-11) {
      std::cerr << "FAIL imhof exact k=" << k << " imhof=" << p_imhof << " exact=" << p_exact << " diff=" << diff << "\n";
      return 1;
    }
  }
  // Also test weighted lambda = {2.0, 2.0} -> 2 * chi2_2 = Exp(1/4), P(X >= x) = exp(-x/4)
  {
    double lam[2] = {2.0, 2.0};
    double obs = 12.0;
    double p_imhof = imhof_pvalue(lam, 2, obs, 1e-25, true);
    double p_exact = std::exp(-obs / 4.0);
    if (std::abs(p_imhof - p_exact) > 1e-12) {
      std::cerr << "FAIL imhof weighted: imhof=" << p_imhof << " exact=" << p_exact << "\n";
      return 1;
    }
  }
  std::cout << "PASS imhof_pvalue (exact match < 1e-11)\n";

  // 4. Test Student-t sf: df=1 (Cauchy: 0.5 - atan(t)/pi), df=2 (0.5 - t/(2*sqrt(2+t^2)))
  for (double t : {-3.5, -1.0, 0.0, 1.0, 2.5, 10.0}) {
    double p1 = student_t_sf(1.0, t);
    double e1 = 0.5 - std::atan(t) / kPi;
    if (std::abs(p1 - e1) > 1e-13) {
      std::cerr << "FAIL student_t df=1 t=" << t << " got=" << p1 << " exp=" << e1 << "\n";
      return 1;
    }
    double p2 = student_t_sf(2.0, t);
    double e2 = 0.5 - t / (2.0 * std::sqrt(2.0 + t * t));
    if (std::abs(p2 - e2) > 1e-13) {
      std::cerr << "FAIL student_t df=2 t=" << t << " got=" << p2 << " exp=" << e2 << "\n";
      return 1;
    }
  }
  std::cout << "PASS student_t_sf\n";

  // 5. Test branchless 53-bit fast_atan_pos across [0, 1e6]
  {
    double max_err = 0.0;
    for (int i = 0; i <= 10000; ++i) {
      double x = (i <= 5000) ? (i * 0.001) : std::pow(10.0, -6.0 + (i - 5000) * 12.0 / 5000.0);
      double err = std::abs(fast_atan_pos(x) - std::atan(x));
      if (err > max_err) max_err = err;
    }
    if (max_err > 1e-15) {
      std::cerr << "FAIL fast_atan_pos max_err=" << max_err << "\n";
      return 1;
    }
  }
  std::cout << "PASS fast_atan_pos (max_err < 1e-15)\n";

  // 6. Test BLAS/LAPACK ssyevd + invert_sym_matrix_double
  {
    float R[9] = {1.0f, 0.5f, 0.25f, 0.5f, 1.0f, 0.5f, 0.25f, 0.5f, 1.0f};
    float w[3];
    mc::blas::FloatEigenWorkspace ws;
    mc::blas::sym_eigenvalues_float(3, R, 3, w, ws);
    // Trace should be 3.0
    if (std::abs((w[0] + w[1] + w[2]) - 3.0f) > 1e-5f) {
      std::cerr << "FAIL ssyevd trace\n";
      return 1;
    }
    double D[4] = {2.0, 1.0, 1.0, 2.0};
    int rank = mc::blas::invert_sym_matrix_double(2, D, 0.1, false);
    if (rank != 2 || std::abs(D[0] - 2.0 / 3.0) > 1e-12 || std::abs(D[1] + 1.0 / 3.0) > 1e-12) {
      std::cerr << "FAIL invert_sym_matrix_double\n";
      return 1;
    }
  }
  std::cout << "PASS BLAS/LAPACK\n";

  // 7. Test empirical_chisq_sum_pval (both Stage 1 quick exit and Stage 2 Cramér Pigeonhole scanner)
  {
    std::vector<double> lam(20, 1.0);
    // Moderate tail (exact chi2_20 sf ~ 1.8e-4) -> verifies adaptive empirical accuracy
    double p_emp_mod = empirical_chisq_sum_pval(lam.data(), 20, 52.0, 20000000, 1000);
    double p_ex_mod = chi2_sf(20.0, 52.0);
    if (std::abs(std::log10(p_emp_mod) - std::log10(p_ex_mod)) > 0.15) {
      std::cerr << "FAIL empirical moderate: emp=" << p_emp_mod << " exact=" << p_ex_mod << "\n";
      return 1;
    }
    // Deep tail (exact chi2_20 sf ~ 8.1e-7, ~160 expected hits in 200M draws) -> exercises Stage 2 Cramér Pigeonhole scanner!
    double p_emp_deep = empirical_chisq_sum_pval(lam.data(), 20, 66.0, 200000000, 1000);
    double p_ex_deep = chi2_sf(20.0, 66.0);
    if (std::abs(std::log10(p_emp_deep) - std::log10(p_ex_deep)) > 0.15) {
      std::cerr << "FAIL empirical deep: emp=" << p_emp_deep << " exact=" << p_ex_deep << "\n";
      return 1;
    }
    // Extreme tail (global shortcut) -> returns exact 0.5 / max_iter
    double p_emp_ext = empirical_chisq_sum_pval(lam.data(), 20, 5000.0, 1000000000, 1000);
    if (std::abs(p_emp_ext - 0.5 / 1e9) > 1e-18) {
      std::cerr << "FAIL empirical extreme: emp=" << p_emp_ext << "\n";
      return 1;
    }
  }
  std::cout << "PASS empirical_chisq_sum_pval (quick + Cramér Pigeonhole + shortcut)\n";

  // 8. Test numeric rsID key parsing & collision isolation (make_snp_key / parse_rs_num)
  {
    uint64_t num = 0;
    if (!mc::parse_rs_num("rs123456789", num) || num != 123456789ULL) {
      std::cerr << "FAIL parse_rs_num valid\n";
      return 1;
    }
    if (!mc::parse_rs_num("rs0", num) || num != 0ULL) {
      std::cerr << "FAIL parse_rs_num rs0\n";
      return 1;
    }
    if (mc::parse_rs_num("rs01", num) || mc::parse_rs_num("rs", num) ||
        mc::parse_rs_num("rs12a", num) || mc::parse_rs_num("chr1:100", num)) {
      std::cerr << "FAIL parse_rs_num invalid accepted\n";
      return 1;
    }
    uint64_t h1 = 0, h2 = 0;
    uint64_t k1 = mc::make_snp_key("rs1", h1);
    uint64_t k2 = mc::make_snp_key("rs01", h2);
    if (!(k1 & mc::kNumericSnpBit) || (k2 & mc::kNumericSnpBit) || k1 == k2) {
      std::cerr << "FAIL make_snp_key numeric vs leading-zero\n";
      return 1;
    }
  }
  std::cout << "PASS make_snp_key / parse_rs_num\n";
  return 0;
}
