#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef USE_ACCELERATE
#ifndef ACCELERATE_NEW_LAPACK
#define ACCELERATE_NEW_LAPACK
#endif
#include <Accelerate/Accelerate.h>
using lapack_int_t = __LAPACK_int;
#else
extern "C" {
// CBLAS declarations (compatible with OpenBLAS / MKL / Netlib CBLAS)
enum CBLAS_ORDER { CblasRowMajor = 101, CblasColMajor = 102 };
enum CBLAS_TRANSPOSE { CblasNoTrans = 111, CblasTrans = 112, CblasConjTrans = 113 };
enum CBLAS_UPLO { CblasUpper = 121, CblasLower = 122 };
enum CBLAS_SIDE { CblasLeft = 141, CblasRight = 142 };

void cblas_ssyrk(const enum CBLAS_ORDER Order, const enum CBLAS_UPLO Uplo,
                 const enum CBLAS_TRANSPOSE Trans, const int N, const int K,
                 const float alpha, const float* A, const int lda,
                 const float beta, float* C, const int ldc);

void cblas_sgemm(const enum CBLAS_ORDER Order, const enum CBLAS_TRANSPOSE TransA,
                 const enum CBLAS_TRANSPOSE TransB, const int M, const int N, const int K,
                 const float alpha, const float* A, const int lda,
                 const float* B, const int ldb, const float beta,
                 float* C, const int ldc);

void cblas_dgemm(const enum CBLAS_ORDER Order, const enum CBLAS_TRANSPOSE TransA,
                 const enum CBLAS_TRANSPOSE TransB, const int M, const int N, const int K,
                 const double alpha, const double* A, const int lda,
                 const double* B, const int ldb, const double beta,
                 double* C, const int ldc);

void cblas_dsymm(const enum CBLAS_ORDER Order, const enum CBLAS_SIDE Side,
                 const enum CBLAS_UPLO Uplo, const int M, const int N,
                 const double alpha, const double* A, const int lda,
                 const double* B, const int ldb, const double beta,
                 double* C, const int ldc);

void ssyevd_(const char* jobz, const char* uplo, const int* n, float* a,
             const int* lda, float* w, float* work, const int* lwork,
             int* iwork, const int* liwork, int* info);

void dsyevd_(const char* jobz, const char* uplo, const int* n, double* a,
             const int* lda, double* w, double* work, const int* lwork,
             int* iwork, const int* liwork, int* info);
}
using lapack_int_t = int;
#endif

namespace mc {
namespace blas {

// Compute C = A^T * A where A is (k x n) column-major float, C is (n x n) column-major float.
// Fills both triangles of C.
inline void ssyrk_ata(int k, int n, const float* A, int lda, float* C, int ldc) {
  if (n <= 0) return;
  cblas_ssyrk(CblasColMajor, CblasLower, CblasTrans, n, k, 1.0f, A, lda, 0.0f, C, ldc);
  for (int col = 1; col < n; ++col) {
    for (int row = 0; row < col; ++row) {
      C[static_cast<size_t>(col) * ldc + row] = C[static_cast<size_t>(row) * ldc + col];
    }
  }
}

// Compute lower triangle of C = alpha * A * A^T + beta * C where A is (n x k) col-major float.
inline void ssyrk_aat_accum(int n, int k, float alpha, const float* A, int lda,
                            float beta, float* C, int ldc) {
  if (n <= 0 || k <= 0) return;
  cblas_ssyrk(CblasColMajor, CblasLower, CblasNoTrans, n, k, alpha, A, lda, beta, C, ldc);
}

// Compute C = A^T * B where A is (k x m) col-major, B is (k x n) col-major, C is (m x n) col-major.
inline void sgemm_atb(int m, int n, int k, const float* A, int lda,
                      const float* B, int ldb, float* C, int ldc) {
  if (m <= 0 || n <= 0) return;
  cblas_sgemm(CblasColMajor, CblasTrans, CblasNoTrans, m, n, k,
              1.0f, A, lda, B, ldb, 0.0f, C, ldc);
}

// Compute C = alpha * A * B where A is (m x k) col-major, B is (k x n) col-major, C is (m x n) col-major.
inline void sgemm_ab(int m, int n, int k, float alpha, const float* A, int lda,
                     const float* B, int ldb, float* C, int ldc) {
  if (m <= 0 || n <= 0 || k <= 0) return;
  cblas_sgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, m, n, k,
              alpha, A, lda, B, ldb, 0.0f, C, ldc);
}

// Compute C = alpha * op(A) * op(B) + beta * C (col-major double).
inline void dgemm_cm(bool transA, bool transB, int m, int n, int k,
                     double alpha, const double* A, int lda,
                     const double* B, int ldb, double beta,
                     double* C, int ldc) {
  if (m <= 0 || n <= 0) return;
  cblas_dgemm(CblasColMajor,
              transA ? CblasTrans : CblasNoTrans,
              transB ? CblasTrans : CblasNoTrans,
              m, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
}

// Compute C = A * B where A is symmetric (m x m, lower stored) col-major double, B is (m x n) col-major double.
inline void dsymm_left_lower(int m, int n, const double* A, int lda,
                             const double* B, int ldb, double* C, int ldc) {
  if (m <= 0 || n <= 0) return;
  cblas_dsymm(CblasColMajor, CblasLeft, CblasLower, m, n,
              1.0, A, lda, B, ldb, 0.0, C, ldc);
}

// Compute eigenvalues (ascending) of symmetric float matrix A (n x n col-major, lower triangle used).
// Destroys A. Uses reusable scratch buffers.
struct FloatEigenWorkspace {
  std::vector<float> work;
  std::vector<lapack_int_t> iwork;
};

inline void sym_eigenvalues_float(int n, float* A, int lda, float* w, FloatEigenWorkspace& ws) {
  if (n <= 0) return;
  if (n == 1) {
    w[0] = A[0];
    return;
  }
  char jobz = 'N';
  char uplo = 'L';
  lapack_int_t ln = static_cast<lapack_int_t>(n);
  lapack_int_t llda = static_cast<lapack_int_t>(lda);
  lapack_int_t info = 0;

  lapack_int_t lwork_query = -1;
  lapack_int_t liwork_query = -1;
  float work_opt = 0.0f;
  lapack_int_t iwork_opt = 0;
  ssyevd_(&jobz, &uplo, &ln, A, &llda, w, &work_opt, &lwork_query, &iwork_opt, &liwork_query, &info);
  if (info != 0) throw std::runtime_error("ssyevd workspace query failed: info=" + std::to_string(info));

  lapack_int_t lwork = std::max<lapack_int_t>(static_cast<lapack_int_t>(work_opt) + 1, 2 * ln + 1);
  lapack_int_t liwork = std::max<lapack_int_t>(iwork_opt, 1);
  if (static_cast<lapack_int_t>(ws.work.size()) < lwork) ws.work.resize(lwork);
  if (static_cast<lapack_int_t>(ws.iwork.size()) < liwork) ws.iwork.resize(liwork);

  ssyevd_(&jobz, &uplo, &ln, A, &llda, w, ws.work.data(), &lwork, ws.iwork.data(), &liwork, &info);
  if (info != 0) throw std::runtime_error("ssyevd failed: info=" + std::to_string(info));
}

// Compute eigenvalues (ascending) and eigenvectors (overwriting A) of symmetric float matrix A (n x n col-major, lower).
inline void sym_eigen_float(int n, float* A, int lda, float* w, FloatEigenWorkspace& ws) {
  if (n <= 0) return;
  if (n == 1) {
    w[0] = A[0];
    A[0] = 1.0f;
    return;
  }
  char jobz = 'V';
  char uplo = 'L';
  lapack_int_t ln = static_cast<lapack_int_t>(n);
  lapack_int_t llda = static_cast<lapack_int_t>(lda);
  lapack_int_t info = 0;

  lapack_int_t lwork_query = -1;
  lapack_int_t liwork_query = -1;
  float work_opt = 0.0f;
  lapack_int_t iwork_opt = 0;
  ssyevd_(&jobz, &uplo, &ln, A, &llda, w, &work_opt, &lwork_query, &iwork_opt, &liwork_query, &info);
  if (info != 0) throw std::runtime_error("ssyevd('V') workspace query failed: info=" + std::to_string(info));

  lapack_int_t lwork = std::max<lapack_int_t>(static_cast<lapack_int_t>(work_opt) + 1, 1 + 6 * ln + 2 * ln * ln);
  lapack_int_t liwork = std::max<lapack_int_t>(iwork_opt, 3 + 5 * ln);
  if (static_cast<lapack_int_t>(ws.work.size()) < lwork) ws.work.resize(lwork);
  if (static_cast<lapack_int_t>(ws.iwork.size()) < liwork) ws.iwork.resize(liwork);

  ssyevd_(&jobz, &uplo, &ln, A, &llda, w, ws.work.data(), &lwork, ws.iwork.data(), &liwork, &info);
  if (info != 0) throw std::runtime_error("ssyevd('V') failed: info=" + std::to_string(info));
}

// Compute eigenvalues (ascending) and eigenvectors (overwriting A) of symmetric double matrix A (n x n col-major, lower).
inline void sym_eigen_double(int n, double* A, int lda, double* w) {
  if (n <= 0) return;
  if (n == 1) {
    w[0] = A[0];
    A[0] = 1.0;
    return;
  }
  char jobz = 'V';
  char uplo = 'L';
  lapack_int_t ln = static_cast<lapack_int_t>(n);
  lapack_int_t llda = static_cast<lapack_int_t>(lda);
  lapack_int_t info = 0;

  lapack_int_t lwork_query = -1;
  lapack_int_t liwork_query = -1;
  double work_opt = 0.0;
  lapack_int_t iwork_opt = 0;
  dsyevd_(&jobz, &uplo, &ln, A, &llda, w, &work_opt, &lwork_query, &iwork_opt, &liwork_query, &info);
  if (info != 0) throw std::runtime_error("dsyevd workspace query failed: info=" + std::to_string(info));

  lapack_int_t lwork = std::max<lapack_int_t>(static_cast<lapack_int_t>(work_opt) + 1, 1 + 6 * ln + 2 * ln * ln);
  lapack_int_t liwork = std::max<lapack_int_t>(iwork_opt, 3 + 5 * ln);
  std::vector<double> work(lwork);
  std::vector<lapack_int_t> iwork(liwork);

  dsyevd_(&jobz, &uplo, &ln, A, &llda, w, work.data(), &lwork, iwork.data(), &liwork, &info);
  if (info != 0) throw std::runtime_error("dsyevd failed: info=" + std::to_string(info));
}

// Compute pseudoinverse of symmetric matrix A (n x n col-major, lower triangle used)
// keeping eigenvalues > cutoff (if est_cutoff, cutoff *= sum(eval)/n).
// Overwrites A with A^+ (full symmetric col-major). Returns effective rank.
inline int invert_sym_matrix_double(int n, double* A, double cutoff = 0.0, bool est_cutoff = false) {
  if (n <= 0) return 0;
  constexpr double kMinEval = 1e-10;
  if (cutoff < kMinEval) cutoff = kMinEval;

  if (n == 1) {
    if (A[0] <= 0.0) return 0;
    A[0] = 1.0 / A[0];
    return 1;
  }

  std::vector<double> evals(n);
  sym_eigen_double(n, A, n, evals.data());

  double thresh = cutoff;
  if (est_cutoff) {
    double sum = 0.0;
    for (int i = 0; i < n; ++i) sum += evals[i];
    thresh = cutoff * sum / static_cast<double>(n);
  }

  int first_keep = n;
  for (int i = 0; i < n; ++i) {
    if (evals[i] > thresh) {
      first_keep = i;
      break;
    }
  }
  int rank = n - first_keep;
  if (rank <= 0) {
    std::fill(A, A + static_cast<size_t>(n) * n, 0.0);
    return 0;
  }

  // Scaled eigenvectors: V_scaled = V[:, first_keep:] * diag(1/sqrt(lambda))
  // Then A^+ = V_scaled * V_scaled^T (faster and guarantees symmetry!)
  std::vector<double> V(static_cast<size_t>(n) * rank);
  for (int j = 0; j < rank; ++j) {
    double inv_sqrt_lam = 1.0 / std::sqrt(evals[first_keep + j]);
    const double* src = A + static_cast<size_t>(first_keep + j) * n;
    double* dst = V.data() + static_cast<size_t>(j) * n;
    for (int i = 0; i < n; ++i) dst[i] = src[i] * inv_sqrt_lam;
  }
  dgemm_cm(false, true, n, n, rank, 1.0, V.data(), n, V.data(), n, 0.0, A, n);
  return rank;
}

}  // namespace blas
}  // namespace mc
