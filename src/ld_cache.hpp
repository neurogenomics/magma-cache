#pragma once

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <vector>

#include "blas_lapack.hpp"
#include "io_utils.hpp"
#include "plink_io.hpp"

namespace mc {

// ============================================================================
// Binary mmap LD Reference Cache Format (.mldc v1)
// ============================================================================
// Compact, zero-deserialization, 16-byte aligned flat binary store built once
// per (PLINK reference panel, .genes.annot) pair.

static constexpr char kCacheMagicV2[8] = {'M', 'L', 'D', 'C', '0', '0', '0', '2'};
static constexpr char kCacheMagic[8] = {'M', 'L', 'D', 'C', '0', '0', '0', '3'};
static constexpr uint32_t kCacheVersion = 3;
static constexpr uint32_t kEmptySlot = 0xFFFFFFFFu;
static constexpr uint64_t kNoRTri = 0xFFFFFFFFFFFFFFFFULL;

struct CacheHeader {
  char magic[8];
  uint32_t version;
  uint32_t n_indiv;
  uint32_t bytes_per_snp;
  uint32_t block_size;
  uint32_t r_cap;
  uint32_t corr_range_bp;
  uint32_t human_chr;
  uint32_t pad0;

  uint64_t n_unique_snps;
  uint64_t n_synonym_names;
  uint64_t n_genes;
  uint64_t n_gene_snp_entries;
  uint64_t n_blocks;
  uint64_t n_eigenvalues;
  uint64_t n_block_corrs;
  uint64_t n_r_tri_floats;
  uint64_t n_gene_corr_edges;
  uint64_t hash_table_cap;  // power of 2

  uint64_t off_snp_names_blob;
  uint64_t size_snp_names_blob;
  uint64_t off_snp_name_offsets;
  uint64_t off_snp_hash_table;
  uint64_t off_snp_qc_stats;
  uint64_t off_snp_bed_packed;

  uint64_t off_gene_names_blob;
  uint64_t size_gene_names_blob;
  uint64_t off_genes;
  uint64_t off_gene_snp_indices;
  uint64_t off_blocks;
  uint64_t off_eigenvalues;
  uint64_t off_block_corrs;
  uint64_t off_r_tri_data;
  uint64_t off_gene_corr_edges;
  uint64_t total_file_size;
};

struct CacheHashEntry {
  uint64_t hash;
  uint32_t snp_idx;
  uint32_t name_idx;  // primary: == snp_idx; synonym: >= n_unique_snps
};

struct CachedGene {
  uint64_t name_off;
  uint32_t name_len;
  int32_t chr;
  uint64_t start;
  uint64_t stop;

  uint64_t snp_offset;
  uint32_t n_snps;
  uint32_t block_offset;
  uint32_t n_blocks;
  uint32_t full_nparam;

  uint64_t block_corr_offset;
  uint64_t r_tri_offset;  // kNoRTri if n_snps > r_cap

  double full_gene_sd;
  double full_mean_mac;

  uint64_t corr_edge_offset;
  uint32_t corr_edge_count;
  uint32_t valid;  // 1 if valid for analysis/correlation, 0 if degenerate
};

struct CachedBlock {
  uint32_t snp_local_offset;
  uint32_t snp_count;
  uint64_t eig_offset;
  uint32_t ncomp;
  uint32_t nparam;
  double block_var;
};

struct CachedGeneCorr {
  uint32_t other_gene_idx;  // < current gene index
  float corr;
};

// Helper: MAGMA block partitioning & subsampling helpers (clean-room from published specs)
inline int compute_block_size(int n_indiv) {
  return std::max(std::min(static_cast<int>(0.5 * n_indiv), 1000), 1);
}

inline std::vector<std::pair<int, int>> partition_gene_blocks(int n_snps, int block_size) {
  std::vector<std::pair<int, int>> out;
  if (n_snps <= block_size) {
    out.emplace_back(0, n_snps);
    return out;
  }
  int nblock = (n_snps + block_size - 1) / block_size;
  int base = n_snps / nblock;
  int rem = n_snps % nblock;
  int off = 0;
  out.reserve(nblock);
  for (int b = 0; b < nblock; ++b) {
    int sz = base + (b < rem ? 1 : 0);
    out.emplace_back(off, sz);
    off += sz;
  }
  return out;
}

inline int corr_step_size(int dim, int min_snps = 50, int max_step = 5) {
  if (dim < 2 * min_snps) return 1;
  return std::min(dim / min_snps, max_step);
}

// Compute eigenvalues (> cutoff), nparam, and block_var from a (p x p) correlation matrix R (col-major float).
// Destroys R_work (copies R if caller needs R preserved).
inline void analyze_corr_block(int p, float* R_work, blas::FloatEigenWorkspace& eig_ws,
                               std::vector<double>& out_lambda, int& out_nparam, double& out_var,
                               double eigen_thresh = 1e-4) {
  out_lambda.clear();
  if (p <= 0) {
    out_nparam = 0;
    out_var = 0.0;
    return;
  }
  if (p == 1) {
    out_lambda.push_back(1.0);
    out_nparam = 1;
    out_var = 1.0;
    return;
  }

  // Variance of sum of chi2_1 under correlation matrix R: trace(R^2) = p + 2 * sum_{i<j} R_ij^2
  double off_sq = 0.0;
  for (int i = 0; i < p; ++i) {
    const float* col = R_work + static_cast<size_t>(i) * p;
    for (int j = i + 1; j < p; ++j) {
      double v = static_cast<double>(col[j]);
      off_sq += v * v;
    }
  }
  out_var = static_cast<double>(p) + 2.0 * off_sq;

  // Eigenvalues via LAPACK ssyevd (jobz='N', ascending)
  std::vector<float> evals(p);
  blas::sym_eigenvalues_float(p, R_work, p, evals.data(), eig_ws);

  double total = 0.0;
  for (int i = 0; i < p; ++i) {
    if (evals[i] > 0.0f) total += static_cast<double>(evals[i]);
  }
  double cutoff = eigen_thresh * total / static_cast<double>(p);

  out_lambda.reserve(p);
  double sum_lam_sq = 0.0;
  for (int i = 0; i < p; ++i) {
    double ev = static_cast<double>(evals[i]);
    if (ev > cutoff) {
      out_lambda.push_back(ev);
      sum_lam_sq += ev * ev;
    }
  }
  if (out_lambda.empty()) {
    out_nparam = 0;
    return;
  }

  double sdi_curr = 1.0 / std::sqrt(2.0 * sum_lam_sq);
  double sdi_mono = std::sqrt(0.5) / static_cast<double>(p);
  double sdi_indep = std::sqrt(0.5 / static_cast<double>(p));
  double prop = (sdi_curr - sdi_mono) / sdi_indep;
  if (prop < 0.0) prop = 0.0;
  else if (prop > 1.0) prop = 1.0;
  out_nparam = static_cast<int>(std::llround(1.0 + prop * static_cast<double>(p - 1)));
}

// Compute sum of squared cross-correlations between two SNP blocks using subsampling when dim >= 100.
// Earlier block (a) applies offset shift (total_a - 1) % step_a matching MAGMA's skip rule.
inline double compute_subsampled_cross_cov(int n_indiv,
                                           const uint32_t* snps_a, int total_a,
                                           const uint32_t* snps_b, int total_b,
                                           const uint8_t* bed_packed, size_t bytes_per_snp,
                                           const SnpQcStats* qc_stats,
                                           std::vector<float>& Xa, std::vector<float>& Xb,
                                           std::vector<float>& C_buf,
                                           std::vector<const uint8_t*>& ba_ptrs,
                                           std::vector<const uint8_t*>& bb_ptrs,
                                           std::vector<SnpQcStats>& st_a,
                                           std::vector<SnpQcStats>& st_b,
                                           int min_snps = 50, int max_step = 5) {
  int step_a = corr_step_size(total_a, min_snps, max_step);
  int step_b = corr_step_size(total_b, min_snps, max_step);
  int off_a = (step_a > 1) ? ((total_a - 1) % step_a) : 0;
  int off_b = 0;

  int m = (total_a + step_a - 1) / step_a;
  int n = (total_b + step_b - 1) / step_b;
  if (off_a + (m - 1) * step_a >= total_a) {
    m = (total_a - off_a + step_a - 1) / step_a;
  }

  Xa.resize(static_cast<size_t>(n_indiv) * m);
  Xb.resize(static_cast<size_t>(n_indiv) * n);
  C_buf.resize(static_cast<size_t>(m) * n);
  ba_ptrs.resize(m);
  bb_ptrs.resize(n);
  st_a.resize(m);
  st_b.resize(n);

  for (int i = 0; i < m; ++i) {
    uint32_t sid = snps_a[off_a + i * step_a];
    ba_ptrs[i] = bed_packed + static_cast<size_t>(sid) * bytes_per_snp;
    st_a[i] = qc_stats[sid];
    decode_normalized_snp(ba_ptrs[i], n_indiv, st_a[i], Xa.data() + static_cast<size_t>(i) * n_indiv);
  }
  for (int j = 0; j < n; ++j) {
    uint32_t sid = snps_b[off_b + j * step_b];
    bb_ptrs[j] = bed_packed + static_cast<size_t>(sid) * bytes_per_snp;
    st_b[j] = qc_stats[sid];
    decode_normalized_snp(bb_ptrs[j], n_indiv, st_b[j], Xb.data() + static_cast<size_t>(j) * n_indiv);
  }

  compute_cross_corr_matrix(n_indiv, m, n, Xa.data(), ba_ptrs.data(), st_a.data(),
                            Xb.data(), bb_ptrs.data(), st_b.data(), C_buf.data());

  double sum_sq = 0.0;
  const size_t len = static_cast<size_t>(m) * n;
  for (size_t k = 0; k < len; ++k) {
    double v = static_cast<double>(C_buf[k]);
    sum_sq += v * v;
  }
  double scale = (static_cast<double>(total_a) / static_cast<double>(m)) *
                 (static_cast<double>(total_b) / static_cast<double>(n));
  return sum_sq * scale;
}

// Compute exact gene-gene correlation between an earlier gene (j) and later gene (i)
inline double compute_gene_pair_corr(int n_indiv,
                                     const uint32_t* snps_j, int n_j,
                                     const std::vector<std::pair<int, int>>& blocks_j,
                                     const double* block_sds_j, double gene_sd_j,
                                     const uint32_t* snps_i, int n_i,
                                     const std::vector<std::pair<int, int>>& blocks_i,
                                     const double* block_sds_i, double gene_sd_i,
                                     const uint8_t* bed_packed, size_t bytes_per_snp,
                                     const SnpQcStats* qc_stats,
                                     std::vector<float>& Xa, std::vector<float>& Xb,
                                     std::vector<float>& C_buf,
                                     std::vector<const uint8_t*>& ba_ptrs,
                                     std::vector<const uint8_t*>& bb_ptrs,
                                     std::vector<SnpQcStats>& st_a,
                                     std::vector<SnpQcStats>& st_b) {
  if (gene_sd_j <= 0.0 || gene_sd_i <= 0.0) return 0.0;
  int nb_j = static_cast<int>(blocks_j.size());
  int nb_i = static_cast<int>(blocks_i.size());
  double cov = 0.0;
  if (nb_j == 1 && nb_i == 1) {
    cov = compute_subsampled_cross_cov(n_indiv, snps_j, n_j, snps_i, n_i,
                                       bed_packed, bytes_per_snp, qc_stats,
                                       Xa, Xb, C_buf, ba_ptrs, bb_ptrs, st_a, st_b);
  } else {
    for (int bj = 0; bj < nb_j; ++bj) {
      for (int bi = 0; bi < nb_i; ++bi) {
        double bcov = compute_subsampled_cross_cov(
            n_indiv, snps_j + blocks_j[bj].first, blocks_j[bj].second,
            snps_i + blocks_i[bi].first, blocks_i[bi].second,
            bed_packed, bytes_per_snp, qc_stats,
            Xa, Xb, C_buf, ba_ptrs, bb_ptrs, st_a, st_b);
        cov += bcov / (block_sds_j[bj] * block_sds_i[bi]);
      }
    }
  }
  double r = cov / (gene_sd_j * gene_sd_i);
  if (r < 0.0) r = 0.0;
  else if (r > 1.0) r = 1.0;
  return r;
}

// Check if two gene locations are within range_bp on same chromosome
inline bool genes_in_range(int chr_a, uint64_t start_a, uint64_t stop_a,
                           int chr_b, uint64_t start_b, uint64_t stop_b,
                           uint64_t range_bp) {
  if (chr_a != chr_b) return false;
  if (stop_a < start_b) return (start_b - stop_a) <= range_bp;
  if (start_a > stop_b) return (start_a - stop_b) <= range_bp;
  return true;
}

// Parsed gene definition from .genes.annot
struct ParsedAnnotGene {
  std::string name;
  int chr = 0;
  uint64_t start = 0;
  uint64_t stop = 0;
  std::vector<uint32_t> bim_snps;  // deduplicated, sorted ascending by .bim index
};

inline void parse_gene_annot_with_plink(const std::string& annot_path, const PlinkDataset& plink,
                                        std::vector<ParsedAnnotGene>& out_genes, bool& out_human,
                                        int nthreads = 1) {
  MappedFile f(annot_path);
  out_human = true;
  out_genes.clear();

  const char* p0 = f.data();
  const char* end = p0 + f.size();

  // Scan leading comments for # nonhuman
  const char* body_start = p0;
  {
    const char* p = p0;
    while (p < end) {
      const char* nl = static_cast<const char*>(std::memchr(p, '\n', static_cast<size_t>(end - p)));
      const char* le = nl ? nl : end;
      std::string_view line(p, static_cast<size_t>(le - p));
      while (!line.empty() && (line.front() == ' ' || line.front() == '\t' || line.front() == '\r')) {
        line.remove_prefix(1);
      }
      if (line.empty()) {
        p = nl ? (nl + 1) : end;
        body_start = p;
        continue;
      }
      if (line.front() == '#') {
        if (line.find("nonhuman") != std::string_view::npos) out_human = false;
        p = nl ? (nl + 1) : end;
        body_start = p;
        continue;
      }
      break;
    }
  }

  const size_t body_bytes = static_cast<size_t>(end - body_start);
  int nt = std::max(1, nthreads);
  int nchunks = (body_bytes >= 256 * 1024 && nt > 1) ? std::min(nt, 16) : 1;
  std::vector<const char*> bounds(nchunks + 1);
  bounds[0] = body_start;
  bounds[nchunks] = end;
  for (int c = 1; c < nchunks; ++c) {
    const char* guess = body_start + (body_bytes * static_cast<size_t>(c)) / static_cast<size_t>(nchunks);
    const char* nl = static_cast<const char*>(std::memchr(guess, '\n', static_cast<size_t>(end - guess)));
    bounds[c] = nl ? (nl + 1) : end;
  }

  std::vector<std::vector<ParsedAnnotGene>> chunk_genes(nchunks);
  const bool human = out_human;
  auto parse_chunk = [&](int cid) {
    const char* cp = bounds[cid];
    const char* cend = bounds[cid + 1];
    auto& dst = chunk_genes[cid];
    std::vector<std::string_view> toks;
    toks.reserve(512);
    std::vector<uint32_t> snp_buf;
    while (cp < cend) {
      const char* nl = static_cast<const char*>(std::memchr(cp, '\n', static_cast<size_t>(cend - cp)));
      const char* le = nl ? nl : cend;
      std::string_view line(cp, static_cast<size_t>(le - cp));
      cp = nl ? (nl + 1) : cend;

      while (!line.empty() && (line.front() == ' ' || line.front() == '\t')) line.remove_prefix(1);
      if (line.empty() || line.front() == '#') continue;

      if (split_ws(line, toks) < 3) continue;
      std::string_view loc = toks[1];
      size_t c1 = loc.find(':');
      size_t c2 = (c1 == std::string_view::npos) ? std::string_view::npos : loc.find(':', c1 + 1);
      if (c1 == std::string_view::npos || c2 == std::string_view::npos) continue;

      int chr = parse_chr(loc.substr(0, c1), human);
      if (chr < 1 || chr > 23) continue;
      uint64_t gstart = 0, gstop = 0;
      if (!parse_u64(loc.substr(c1 + 1, c2 - c1 - 1), gstart) || !parse_u64(loc.substr(c2 + 1), gstop)) {
        continue;
      }

      snp_buf.clear();
      snp_buf.reserve(toks.size() - 2);
      for (size_t i = 2; i < toks.size(); ++i) {
        int64_t idx = plink.find_snp(toks[i]);
        if (idx >= 0) snp_buf.push_back(static_cast<uint32_t>(idx));
      }
      if (snp_buf.empty()) continue;
      std::sort(snp_buf.begin(), snp_buf.end());
      snp_buf.erase(std::unique(snp_buf.begin(), snp_buf.end()), snp_buf.end());

      ParsedAnnotGene g;
      g.name = std::string(toks[0]);
      g.chr = chr;
      g.start = gstart;
      g.stop = gstop;
      g.bim_snps = snp_buf;
      dst.push_back(std::move(g));
    }
  };

  if (nchunks == 1) {
    parse_chunk(0);
  } else {
    std::vector<std::thread> pool;
    pool.reserve(nchunks);
    for (int c = 0; c < nchunks; ++c) pool.emplace_back(parse_chunk, c);
    for (auto& th : pool) th.join();
  }

  size_t total = 0;
  for (const auto& cg : chunk_genes) total += cg.size();
  out_genes.reserve(total);
  for (auto& cg : chunk_genes) {
    for (auto& g : cg) out_genes.push_back(std::move(g));
  }
}

// ============================================================================
// Read-only zero-copy mmap LD Cache Reader
// ============================================================================
class LdCacheReader {
 public:
  void open(const std::string& path) {
    file_.open(path);
    file_.advise_random();
    if (file_.size() < sizeof(CacheHeader)) {
      throw std::runtime_error("LD cache file too small: " + path);
    }
    hdr_ = reinterpret_cast<const CacheHeader*>(file_.bytes());
    bool is_v3 = (std::memcmp(hdr_->magic, kCacheMagic, 8) == 0 && hdr_->version == 3);
    bool is_v2 = (std::memcmp(hdr_->magic, kCacheMagicV2, 8) == 0 && hdr_->version == 2);
    if (!is_v3 && !is_v2) {
      throw std::runtime_error("Invalid or unsupported LD cache file: " + path);
    }
    is_v3_ = is_v3;
    if (hdr_->total_file_size != file_.size()) {
      throw std::runtime_error("LD cache file truncated/corrupted: " + path);
    }
    const uint8_t* base = file_.bytes();
    snp_names_blob_ = reinterpret_cast<const char*>(base + hdr_->off_snp_names_blob);
    snp_name_offsets_ = reinterpret_cast<const uint64_t*>(base + hdr_->off_snp_name_offsets);
    hash_table_ = reinterpret_cast<const CacheHashEntry*>(base + hdr_->off_snp_hash_table);
    snp_qc_stats_ = reinterpret_cast<const SnpQcStats*>(base + hdr_->off_snp_qc_stats);
    snp_bed_packed_ = base + hdr_->off_snp_bed_packed;

    gene_names_blob_ = reinterpret_cast<const char*>(base + hdr_->off_gene_names_blob);
    genes_ = reinterpret_cast<const CachedGene*>(base + hdr_->off_genes);
    gene_snp_indices_ = reinterpret_cast<const uint32_t*>(base + hdr_->off_gene_snp_indices);
    blocks_ = reinterpret_cast<const CachedBlock*>(base + hdr_->off_blocks);
    eigenvalues_ = reinterpret_cast<const double*>(base + hdr_->off_eigenvalues);
    block_corrs_ = reinterpret_cast<const double*>(base + hdr_->off_block_corrs);
    r_tri_data_ = reinterpret_cast<const float*>(base + hdr_->off_r_tri_data);
    gene_corr_edges_ = reinterpret_cast<const CachedGeneCorr*>(base + hdr_->off_gene_corr_edges);
    hash_mask_ = hdr_->hash_table_cap - 1;
  }

  const CacheHeader& header() const { return *hdr_; }
  int n_indiv() const { return static_cast<int>(hdr_->n_indiv); }
  size_t bytes_per_snp() const { return static_cast<size_t>(hdr_->bytes_per_snp); }
  int block_size() const { return static_cast<int>(hdr_->block_size); }
  uint32_t r_cap() const { return hdr_->r_cap; }
  uint64_t corr_range_bp() const { return hdr_->corr_range_bp; }
  bool human_chr() const { return hdr_->human_chr != 0; }

  uint64_t n_unique_snps() const { return hdr_->n_unique_snps; }
  uint64_t n_genes() const { return hdr_->n_genes; }

  std::string_view snp_name(uint32_t idx) const {
    uint64_t o0 = snp_name_offsets_[idx];
    uint64_t o1 = snp_name_offsets_[idx + 1];
    return std::string_view(snp_names_blob_ + o0, static_cast<size_t>(o1 - o0 - 1));
  }

  // O(1) zero-allocation open-addressed lookup directly on mmap'd hash table (resolves primary & synonyms!).
  // In v3, numeric "rs<digits>" (~99.8% of SNPs) resolves in 1 cache-line probe with ZERO string-blob deref!
  inline int32_t find_snp(std::string_view rsid) const {
    if (is_v3_) {
      uint64_t slot_h = 0;
      uint64_t key = make_snp_key(rsid, slot_h);
      uint64_t slot = slot_h & hash_mask_;
      if (key & kNumericSnpBit) {
        while (true) {
          const CacheHashEntry& e = hash_table_[slot];
          if (e.snp_idx == kEmptySlot) return -1;
          if (e.hash == key) return static_cast<int32_t>(e.snp_idx);
          slot = (slot + 1) & hash_mask_;
        }
      }
      while (true) {
        const CacheHashEntry& e = hash_table_[slot];
        if (e.snp_idx == kEmptySlot) return -1;
        if (e.hash == key && snp_name(e.name_idx) == rsid) return static_cast<int32_t>(e.snp_idx);
        slot = (slot + 1) & hash_mask_;
      }
    }
    uint64_t h = fnv1a_64(rsid);
    uint64_t slot = h & hash_mask_;
    while (true) {
      const CacheHashEntry& e = hash_table_[slot];
      if (e.snp_idx == kEmptySlot) return -1;
      if (e.hash == h) {
        if (snp_name(e.name_idx) == rsid) return static_cast<int32_t>(e.snp_idx);
      }
      slot = (slot + 1) & hash_mask_;
    }
  }

  const SnpQcStats* snp_qc_stats() const { return snp_qc_stats_; }
  const uint8_t* snp_bed_packed() const { return snp_bed_packed_; }
  const uint8_t* snp_bed_row(uint32_t idx) const {
    return snp_bed_packed_ + static_cast<size_t>(idx) * hdr_->bytes_per_snp;
  }

  const CachedGene& gene(uint64_t i) const { return genes_[i]; }
  std::string_view gene_name(uint64_t i) const {
    return std::string_view(gene_names_blob_ + genes_[i].name_off, genes_[i].name_len);
  }
  const uint32_t* gene_snps(uint64_t i) const { return gene_snp_indices_ + genes_[i].snp_offset; }
  const CachedBlock* gene_blocks(uint64_t i) const { return blocks_ + genes_[i].block_offset; }
  const double* block_eigenvalues(const CachedBlock& b) const { return eigenvalues_ + b.eig_offset; }
  const double* gene_block_corrs(uint64_t i) const { return block_corrs_ + genes_[i].block_corr_offset; }
  const float* gene_r_tri(uint64_t i) const {
    return (genes_[i].r_tri_offset == kNoRTri) ? nullptr : (r_tri_data_ + genes_[i].r_tri_offset);
  }
  const CachedGeneCorr* gene_corr_edges(uint64_t i) const {
    return gene_corr_edges_ + genes_[i].corr_edge_offset;
  }

  // Helper: read R(a, b) from packed upper triangle of gene g (a < b < n_snps)
  static inline float get_tri(const float* tri, int n, int a, int b) {
    if (a == b) return 1.0f;
    if (a > b) std::swap(a, b);
    // Row a starts at a*n - a*(a+1)/2, offset (b - a - 1)
    size_t idx = static_cast<size_t>(a) * n - (static_cast<size_t>(a) * (a + 1)) / 2 +
                 static_cast<size_t>(b - a - 1);
    return tri[idx];
  }

 private:
  MappedFile file_;
  const CacheHeader* hdr_ = nullptr;
  const char* snp_names_blob_ = nullptr;
  const uint64_t* snp_name_offsets_ = nullptr;
  const CacheHashEntry* hash_table_ = nullptr;
  const SnpQcStats* snp_qc_stats_ = nullptr;
  const uint8_t* snp_bed_packed_ = nullptr;

  const char* gene_names_blob_ = nullptr;
  const CachedGene* genes_ = nullptr;
  const uint32_t* gene_snp_indices_ = nullptr;
  const CachedBlock* blocks_ = nullptr;
  const double* eigenvalues_ = nullptr;
  const double* block_corrs_ = nullptr;
  const float* r_tri_data_ = nullptr;
  const CachedGeneCorr* gene_corr_edges_ = nullptr;
  uint64_t hash_mask_ = 0;
  bool is_v3_ = false;
};

// ============================================================================
// Multi-threaded LD Cache Builder (--build-ld-cache)
// ============================================================================
struct BuildCacheConfig {
  std::string bfile_prefix;
  std::string gene_annot_file;
  std::string out_cache_path;
  std::string synonyms_file;      // "" = auto-detect <bfile>.synonyms; "0" = disable
  std::string synonym_dup = "skip";
  SnpQcParams qc;
  uint32_t r_cap = 0;           // Optional upper-triangle R_g cache cap (0 = compact packed-.bed only)
  uint32_t corr_range_bp = 5000000;
  int threads = 0;              // 0 = hardware_concurrency
};

inline void build_ld_cache(const BuildCacheConfig& cfg) {
  int nthreads = cfg.threads > 0 ? cfg.threads : static_cast<int>(std::thread::hardware_concurrency());
  if (nthreads < 1) nthreads = 1;

  std::cerr << "[magma-cache] Building LD cache with " << nthreads << " threads (r_cap=" << cfg.r_cap << ")...\n";

  PlinkDataset plink;
  plink.load(cfg.bfile_prefix, nthreads);
  plink.load_synonyms(cfg.synonyms_file, cfg.synonym_dup, nthreads);
  const int n_indiv = plink.n_indiv();
  const size_t bps = plink.bytes_per_snp();
  const int block_sz = compute_block_size(n_indiv);

  std::vector<ParsedAnnotGene> parsed_genes;
  bool human_chr = true;
  parse_gene_annot_with_plink(cfg.gene_annot_file, plink, parsed_genes, human_chr, nthreads);
  if (parsed_genes.empty()) throw std::runtime_error("No genes with valid SNPs in gene-annot");

  // Collect all unique bim SNP indices referenced by at least one gene
  std::vector<uint32_t> unique_bim;
  size_t total_raw_entries = 0;
  for (const auto& g : parsed_genes) total_raw_entries += g.bim_snps.size();
  unique_bim.reserve(total_raw_entries);
  for (const auto& g : parsed_genes) {
    unique_bim.insert(unique_bim.end(), g.bim_snps.begin(), g.bim_snps.end());
  }
  std::sort(unique_bim.begin(), unique_bim.end());
  unique_bim.erase(std::unique(unique_bim.begin(), unique_bim.end()), unique_bim.end());

  // Parallel SNP QC on all unique candidate SNPs
  std::vector<SnpQcStats> cand_qc(unique_bim.size());
  {
    std::atomic<size_t> next_idx{0};
    auto worker = [&]() {
      while (true) {
        size_t start = next_idx.fetch_add(4096, std::memory_order_relaxed);
        if (start >= unique_bim.size()) break;
        size_t stop = std::min(start + 4096, unique_bim.size());
        for (size_t i = start; i < stop; ++i) {
          cand_qc[i] = compute_snp_qc_from_bed(plink.bed_row(unique_bim[i]), n_indiv, cfg.qc);
        }
      }
    };
    std::vector<std::thread> pool;
    for (int t = 0; t < nthreads; ++t) pool.emplace_back(worker);
    for (auto& th : pool) th.join();
  }

  // Keep only QC-passing, non-dropped SNPs, assign compact unique_snp_idx 0..M-1 via flat array!
  std::vector<uint32_t> bim_to_uid(plink.n_snps(), kEmptySlot);
  std::vector<uint32_t> kept_bim;
  std::vector<SnpQcStats> kept_qc;
  kept_bim.reserve(unique_bim.size());
  kept_qc.reserve(unique_bim.size());
  for (size_t i = 0; i < unique_bim.size(); ++i) {
    if (cand_qc[i].valid && !plink.is_bim_dropped(unique_bim[i])) {
      uint32_t uid = static_cast<uint32_t>(kept_bim.size());
      bim_to_uid[unique_bim[i]] = uid;
      kept_bim.push_back(unique_bim[i]);
      kept_qc.push_back(cand_qc[i]);
    }
  }
  const uint64_t n_unique = kept_bim.size();
  if (n_unique == 0) throw std::runtime_error("All SNPs failed QC");

  // Collect synonyms belonging to QC-passing SNPs in annotated genes
  std::vector<std::pair<std::string_view, uint32_t>> kept_syns;
  kept_syns.reserve(plink.synonyms().size());
  for (const auto& kv : plink.synonyms()) {
    uint32_t uid = bim_to_uid[kv.second];
    if (uid != kEmptySlot) {
      kept_syns.emplace_back(std::string_view(kv.first), uid);
    }
  }
  const uint64_t n_syns = kept_syns.size();
  const uint64_t total_names = n_unique + n_syns;

  // Pack deduplicated 2-bit .bed rows (parallel!) & build v3 numeric+string open-addressed hash table
  std::vector<uint8_t> packed_bed(n_unique * bps);
  {
    std::atomic<uint64_t> next_i{0};
    auto copy_worker = [&]() {
      while (true) {
        uint64_t a = next_i.fetch_add(4096, std::memory_order_relaxed);
        if (a >= n_unique) break;
        uint64_t b = std::min(a + 4096, n_unique);
        for (uint64_t i = a; i < b; ++i) {
          std::memcpy(packed_bed.data() + i * bps, plink.bed_row(kept_bim[i]), bps);
        }
      }
    };
    std::vector<std::thread> pool;
    int nt = (n_unique >= 8192) ? nthreads : 1;
    for (int t = 0; t < nt; ++t) pool.emplace_back(copy_worker);
    for (auto& th : pool) th.join();
  }

  std::string snp_names_blob;
  snp_names_blob.reserve(total_names * 12);
  std::vector<uint64_t> snp_name_offsets(total_names + 1, 0);

  uint64_t ht_cap = 1;
  while (ht_cap < total_names * 2) ht_cap <<= 1;
  std::vector<CacheHashEntry> hash_table(ht_cap, {0ULL, kEmptySlot, 0u});
  const uint64_t ht_mask = ht_cap - 1;

  for (uint64_t i = 0; i < n_unique; ++i) {
    std::string_view rsid = plink.snp_id(kept_bim[i]);
    snp_name_offsets[i] = snp_names_blob.size();
    snp_names_blob.append(rsid.data(), rsid.size());
    snp_names_blob.push_back('\0');

    uint64_t slot_h = 0;
    uint64_t key = make_snp_key(rsid, slot_h);
    uint64_t slot = slot_h & ht_mask;
    while (hash_table[slot].snp_idx != kEmptySlot) slot = (slot + 1) & ht_mask;
    hash_table[slot] = {key, static_cast<uint32_t>(i), static_cast<uint32_t>(i)};
  }
  for (uint64_t j = 0; j < n_syns; ++j) {
    uint64_t name_i = n_unique + j;
    std::string_view sname = kept_syns[j].first;
    uint32_t target_uid = kept_syns[j].second;
    snp_name_offsets[name_i] = snp_names_blob.size();
    snp_names_blob.append(sname.data(), sname.size());
    snp_names_blob.push_back('\0');

    uint64_t slot_h = 0;
    uint64_t key = make_snp_key(sname, slot_h);
    uint64_t slot = slot_h & ht_mask;
    while (hash_table[slot].snp_idx != kEmptySlot) slot = (slot + 1) & ht_mask;
    hash_table[slot] = {key, target_uid, static_cast<uint32_t>(name_i)};
  }
  snp_name_offsets[total_names] = snp_names_blob.size();

  // Filter genes to those with >= 1 QC-passing SNP
  struct BuildGeneWork {
    std::string name;
    int chr = 0;
    uint64_t start = 0;
    uint64_t stop = 0;
    std::vector<uint32_t> snps;  // unique_snp_idx, sorted by original bim index
    // Computed in parallel Stage 1:
    std::vector<std::pair<int, int>> block_ranges;
    std::vector<std::vector<double>> block_eigs;
    std::vector<int> block_nparams;
    std::vector<double> block_vars;
    std::vector<double> block_sds;
    std::vector<double> block_corr_mat;  // nblock x nblock (if nblock > 1)
    std::vector<float> r_tri;            // packed upper triangle if n_snps <= r_cap
    int full_nparam = 0;
    double full_gene_sd = 0.0;
    double full_mean_mac = 0.0;
    bool valid = false;
    // Computed in parallel Stage 2:
    std::vector<CachedGeneCorr> corr_edges;
  };

  std::vector<BuildGeneWork> gwork;
  gwork.reserve(parsed_genes.size());
  for (auto& pg : parsed_genes) {
    BuildGeneWork w;
    w.name = std::move(pg.name);
    w.chr = pg.chr;
    w.start = pg.start;
    w.stop = pg.stop;
    w.snps.reserve(pg.bim_snps.size());
    double mac_sum = 0.0;
    for (uint32_t bidx : pg.bim_snps) {
      uint32_t uid = bim_to_uid[bidx];
      if (uid != kEmptySlot) {
        w.snps.push_back(uid);
        mac_sum += static_cast<double>(kept_qc[uid].mac);
      }
    }
    if (!w.snps.empty()) {
      w.full_mean_mac = mac_sum / static_cast<double>(w.snps.size());
      gwork.push_back(std::move(w));
    }
  }
  const size_t n_genes = gwork.size();
  std::cerr << "[magma-cache] " << n_genes << " genes, " << n_unique << " unique QC-passing SNPs, N=" << n_indiv
            << ", block_size=" << block_sz << "\n";

  // Parallel Stage 1: per-gene LD matrix, eigenvalues, block correlations, optional packed upper-triangle R_g
  {
    std::atomic<size_t> next_g{0};
    auto worker = [&]() {
      blas::FloatEigenWorkspace eig_ws;
      std::vector<float> X_full, R_full, R_blk, Xa, Xb, C_buf;
      std::vector<const uint8_t*> bed_ptrs, ba_ptrs, bb_ptrs;
      std::vector<SnpQcStats> st_vec, st_a, st_b;

      while (true) {
        size_t gi = next_g.fetch_add(1, std::memory_order_relaxed);
        if (gi >= n_genes) break;
        auto& g = gwork[gi];
        const int p = static_cast<int>(g.snps.size());
        g.block_ranges = partition_gene_blocks(p, block_sz);
        const int nb = static_cast<int>(g.block_ranges.size());

        g.block_eigs.resize(nb);
        g.block_nparams.resize(nb, 0);
        g.block_vars.resize(nb, 0.0);
        g.block_sds.resize(nb, 0.0);

        bool store_full_r = (static_cast<uint32_t>(p) <= cfg.r_cap);
        if (store_full_r) {
          // Decode full gene once, compute full R_g via single BLAS ssyrk!
          X_full.resize(static_cast<size_t>(n_indiv) * p);
          bed_ptrs.resize(p);
          st_vec.resize(p);
          for (int k = 0; k < p; ++k) {
            uint32_t sid = g.snps[k];
            bed_ptrs[k] = packed_bed.data() + static_cast<size_t>(sid) * bps;
            st_vec[k] = kept_qc[sid];
            decode_normalized_snp(bed_ptrs[k], n_indiv, st_vec[k], X_full.data() + static_cast<size_t>(k) * n_indiv);
          }
          R_full.resize(static_cast<size_t>(p) * p);
          compute_snp_corr_matrix(n_indiv, p, X_full.data(), bed_ptrs.data(), st_vec.data(), R_full.data());

          // Pack upper triangle of R_full (p*(p-1)/2 floats)
          size_t tri_len = (static_cast<size_t>(p) * (p - 1)) / 2;
          g.r_tri.resize(tri_len);
          size_t dst = 0;
          for (int i = 0; i < p; ++i) {
            const float* col_i = R_full.data() + static_cast<size_t>(i) * p;
            for (int j = i + 1; j < p; ++j) {
              g.r_tri[dst++] = col_i[j];
            }
          }

          // Analyze each block directly from R_full!
          bool ok = true;
          for (int b = 0; b < nb; ++b) {
            int boff = g.block_ranges[b].first;
            int bsz = g.block_ranges[b].second;
            R_blk.resize(static_cast<size_t>(bsz) * bsz);
            for (int c = 0; c < bsz; ++c) {
              std::memcpy(R_blk.data() + static_cast<size_t>(c) * bsz,
                          R_full.data() + static_cast<size_t>(boff + c) * p + boff,
                          static_cast<size_t>(bsz) * sizeof(float));
            }
            analyze_corr_block(bsz, R_blk.data(), eig_ws, g.block_eigs[b], g.block_nparams[b], g.block_vars[b]);
            if (g.block_eigs[b].empty() || g.block_vars[b] <= 0.0) ok = false;
            else g.block_sds[b] = std::sqrt(g.block_vars[b]);
          }
          if (!ok) {
            g.valid = false;
            continue;
          }
        } else {
          // Large gene (> r_cap): process block-by-block without storing full R_g
          bool ok = true;
          for (int b = 0; b < nb; ++b) {
            int boff = g.block_ranges[b].first;
            int bsz = g.block_ranges[b].second;
            X_full.resize(static_cast<size_t>(n_indiv) * bsz);
            bed_ptrs.resize(bsz);
            st_vec.resize(bsz);
            for (int k = 0; k < bsz; ++k) {
              uint32_t sid = g.snps[boff + k];
              bed_ptrs[k] = packed_bed.data() + static_cast<size_t>(sid) * bps;
              st_vec[k] = kept_qc[sid];
              decode_normalized_snp(bed_ptrs[k], n_indiv, st_vec[k], X_full.data() + static_cast<size_t>(k) * n_indiv);
            }
            R_blk.resize(static_cast<size_t>(bsz) * bsz);
            compute_snp_corr_matrix(n_indiv, bsz, X_full.data(), bed_ptrs.data(), st_vec.data(), R_blk.data());
            analyze_corr_block(bsz, R_blk.data(), eig_ws, g.block_eigs[b], g.block_nparams[b], g.block_vars[b]);
            if (g.block_eigs[b].empty() || g.block_vars[b] <= 0.0) {
              ok = false;
              break;
            }
            g.block_sds[b] = std::sqrt(g.block_vars[b]);
          }
          if (!ok) {
            g.valid = false;
            continue;
          }
        }

        // Multi-block correlation matrix + overall gene_sd + full_nparam
        if (nb == 1) {
          g.full_nparam = g.block_nparams[0];
          g.full_gene_sd = g.block_sds[0];
        } else {
          g.block_corr_mat.assign(static_cast<size_t>(nb) * nb, 0.0);
          double sum_corr = 0.0;
          for (int b = 0; b < nb; ++b) {
            g.block_corr_mat[b * nb + b] = 1.0;
            sum_corr += 1.0;
          }
          for (int b1 = 0; b1 < nb; ++b1) {
            for (int b2 = b1 + 1; b2 < nb; ++b2) {
              double bcov = compute_subsampled_cross_cov(
                  n_indiv, g.snps.data() + g.block_ranges[b1].first, g.block_ranges[b1].second,
                  g.snps.data() + g.block_ranges[b2].first, g.block_ranges[b2].second,
                  packed_bed.data(), bps, kept_qc.data(),
                  Xa, Xb, C_buf, ba_ptrs, bb_ptrs, st_a, st_b);
              double r = bcov / (g.block_sds[b1] * g.block_sds[b2]);
              if (r > 1.0) r = 1.0;
              else if (r < -1.0) r = -1.0;
              g.block_corr_mat[b1 * nb + b2] = r;
              g.block_corr_mat[b2 * nb + b1] = r;
              sum_corr += 2.0 * r;
            }
          }
          g.full_gene_sd = (sum_corr > 0.0) ? std::sqrt(sum_corr) : -1.0;
          double scale = static_cast<double>(nb) / sum_corr;
          int sum_np = 0, max_np = 0;
          for (int b = 0; b < nb; ++b) {
            sum_np += g.block_nparams[b];
            if (g.block_nparams[b] > max_np) max_np = g.block_nparams[b];
          }
          g.full_nparam = std::max(max_np, static_cast<int>(std::ceil(static_cast<double>(sum_np) * scale)));
        }
        g.valid = (g.full_gene_sd > 0.0);
      }
    };
    std::vector<std::thread> pool;
    for (int t = 0; t < nthreads; ++t) pool.emplace_back(worker);
    for (auto& th : pool) th.join();
  }

  // Parallel Stage 2: precompute full-overlap 5 Mb gene-gene correlations
  // Processed chromosome-by-chromosome with a single contiguous X_early_all matrix so every gene
  // computes ALL 5 Mb neighbor correlations in ONE fat BLAS sgemm call (peak RAM ~150 MB genome-wide)!
  {
    struct BuildBlockMeta {
      int total = 0;
      int m_early = 0;
      int m_late = 0;
      size_t early_col_off = 0;
      bool same_el = false;
      bool has_miss_early = false;
      bool has_miss_late = false;
      std::vector<float> X_late;
      std::vector<const uint8_t*> bed_early, bed_late;
      std::vector<SnpQcStats> st_early, st_late;
    };

    const double inv_nm1 = 1.0 / static_cast<double>(n_indiv - 1);
    const double inv_nm1_sq = inv_nm1 * inv_nm1;
    const float fN = static_cast<float>(n_indiv);

    size_t chr_start = 0;
    while (chr_start < n_genes) {
      int cur_chr = gwork[chr_start].chr;
      size_t chr_end = chr_start + 1;
      while (chr_end < n_genes && gwork[chr_end].chr == cur_chr) ++chr_end;
      const size_t chr_n = chr_end - chr_start;

      std::vector<std::vector<BuildBlockMeta>> bmeta(chr_n);
      std::vector<size_t> gene_col_start(chr_n, 0);
      std::vector<size_t> gene_col_end(chr_n, 0);
      size_t total_early_cols = 0;

      for (size_t li = 0; li < chr_n; ++li) {
        const auto& g = gwork[chr_start + li];
        gene_col_start[li] = total_early_cols;
        if (g.valid) {
          const int nb = static_cast<int>(g.block_ranges.size());
          bmeta[li].resize(nb);
          for (int b = 0; b < nb; ++b) {
            int tot = g.block_ranges[b].second;
            int step = corr_step_size(tot);
            int off_e = (step > 1) ? ((tot - 1) % step) : 0;
            int me = (tot - off_e + step - 1) / step;
            int ml = (tot + step - 1) / step;
            auto& bm = bmeta[li][b];
            bm.total = tot;
            bm.m_early = me;
            bm.m_late = ml;
            bm.early_col_off = total_early_cols;
            bm.same_el = (off_e == 0);
            total_early_cols += static_cast<size_t>(me);
          }
        }
        gene_col_end[li] = total_early_cols;
      }

      if (total_early_cols == 0) {
        chr_start = chr_end;
        continue;
      }

      // Contiguous (n_indiv x total_early_cols) col-major float matrix for this chromosome
      std::vector<float> X_early_all(static_cast<size_t>(n_indiv) * total_early_cols);

      // Parallel decode into X_early_all (+ X_late when off_e != 0)
      {
        std::atomic<size_t> next_d{0};
        auto dec_worker = [&]() {
          while (true) {
            size_t li = next_d.fetch_add(1, std::memory_order_relaxed);
            if (li >= chr_n) break;
            const auto& g = gwork[chr_start + li];
            if (!g.valid) continue;
            const int nb = static_cast<int>(g.block_ranges.size());
            for (int b = 0; b < nb; ++b) {
              int boff = g.block_ranges[b].first;
              int tot = g.block_ranges[b].second;
              int step = corr_step_size(tot);
              int off_e = (step > 1) ? ((tot - 1) % step) : 0;
              auto& bm = bmeta[li][b];
              float* dst_e = X_early_all.data() + bm.early_col_off * static_cast<size_t>(n_indiv);
              bool hm_e = false;
              for (int k = 0; k < bm.m_early; ++k) {
                uint32_t sid = g.snps[boff + off_e + k * step];
                const uint8_t* brow = packed_bed.data() + static_cast<size_t>(sid) * bps;
                const SnpQcStats& st = kept_qc[sid];
                if (st.n_miss > 0) hm_e = true;
                decode_normalized_snp(brow, n_indiv, st, dst_e + static_cast<size_t>(k) * n_indiv);
              }
              bm.has_miss_early = hm_e;
              if (hm_e) {
                bm.bed_early.resize(bm.m_early);
                bm.st_early.resize(bm.m_early);
                for (int k = 0; k < bm.m_early; ++k) {
                  uint32_t sid = g.snps[boff + off_e + k * step];
                  bm.bed_early[k] = packed_bed.data() + static_cast<size_t>(sid) * bps;
                  bm.st_early[k] = kept_qc[sid];
                }
              }
              if (!bm.same_el) {
                bm.X_late.resize(static_cast<size_t>(n_indiv) * bm.m_late);
                bool hm_l = false;
                for (int k = 0; k < bm.m_late; ++k) {
                  uint32_t sid = g.snps[boff + k * step];
                  const uint8_t* brow = packed_bed.data() + static_cast<size_t>(sid) * bps;
                  const SnpQcStats& st = kept_qc[sid];
                  if (st.n_miss > 0) hm_l = true;
                  decode_normalized_snp(brow, n_indiv, st,
                                        bm.X_late.data() + static_cast<size_t>(k) * n_indiv);
                }
                bm.has_miss_late = hm_l;
                if (hm_l) {
                  bm.bed_late.resize(bm.m_late);
                  bm.st_late.resize(bm.m_late);
                  for (int k = 0; k < bm.m_late; ++k) {
                    uint32_t sid = g.snps[boff + k * step];
                    bm.bed_late[k] = packed_bed.data() + static_cast<size_t>(sid) * bps;
                    bm.st_late[k] = kept_qc[sid];
                  }
                }
              } else {
                bm.has_miss_late = hm_e;
              }
            }
          }
        };
        std::vector<std::thread> pool;
        for (int t = 0; t < nthreads; ++t) pool.emplace_back(dec_worker);
        for (auto& th : pool) th.join();
      }

      // Precompute 5 Mb sliding window start + Gram eligibility per gene on this chromosome
      std::vector<size_t> first_lj_vec(chr_n, 0);
      std::vector<uint8_t> gram_ok_early(chr_n, 0);
      std::vector<uint8_t> gram_ok_late(chr_n, 0);
      std::vector<uint8_t> all_same_el(chr_n, 0);
      std::vector<uint8_t> row_done(chr_n, 0);

      for (size_t li = 0; li < chr_n; ++li) {
        const auto& g_i = gwork[chr_start + li];
        first_lj_vec[li] = li;
        if (!g_i.valid) continue;
        bool hm_e = false, hm_l = false, same = true;
        for (const auto& bm : bmeta[li]) {
          if (bm.has_miss_early) hm_e = true;
          if (bm.has_miss_late) hm_l = true;
          if (!bm.same_el) same = false;
        }
        gram_ok_early[li] = (!hm_e && !bmeta[li].empty()) ? 1 : 0;
        gram_ok_late[li] = (!hm_l && !bmeta[li].empty()) ? 1 : 0;
        all_same_el[li] = same ? 1 : 0;

        size_t flj = li;
        for (size_t lj = li; lj-- > 0;) {
          const auto& gj = gwork[chr_start + lj];
          if (genes_in_range(gj.chr, gj.start, gj.stop,
                             g_i.chr, g_i.start, g_i.stop, cfg.corr_range_bp)) {
            flj = lj;
          } else if (g_i.start > gj.stop + cfg.corr_range_bp + 5000000ULL) {
            break;
          }
        }
        first_lj_vec[li] = flj;
      }

      // Fast Frobenius Gram-Matrix BLAS-3 Stage 2 for zero-missingness genes when N <= 1024!
      const bool use_gram_chr = (n_indiv <= 1024 && total_early_cols > 0 && chr_n >= 8);
      if (use_gram_chr) {
        const size_t gram_len = (static_cast<size_t>(n_indiv) * static_cast<size_t>(n_indiv + 1)) / 2;
        constexpr float kSqrt2f = 1.4142135623730950488f;

        auto build_packed_gram = [&](size_t li, bool is_late, float* M_scratch, float* out_g) {
          const auto& g = gwork[chr_start + li];
          const auto& dgi = bmeta[li];
          const int nb = static_cast<int>(dgi.size());
          for (int b = 0; b < nb; ++b) {
            const auto& bm = dgi[b];
            const bool use_l = is_late && !bm.same_el;
            const int m = use_l ? bm.m_late : bm.m_early;
            const float* X = use_l
                                 ? bm.X_late.data()
                                 : (X_early_all.data() + bm.early_col_off * static_cast<size_t>(n_indiv));
            const double scale = static_cast<double>(bm.total) / static_cast<double>(m);
            const float alpha = static_cast<float>((scale / g.block_sds[b]) * inv_nm1);
            blas::ssyrk_aat_accum(n_indiv, m, alpha, X, n_indiv, (b == 0) ? 0.0f : 1.0f, M_scratch, n_indiv);
          }
          size_t pos = 0;
          for (int c = 0; c < n_indiv; ++c) {
            const float* col = M_scratch + static_cast<size_t>(c) * n_indiv;
            out_g[pos++] = col[c];
            for (int r = c + 1; r < n_indiv; ++r) {
              out_g[pos++] = col[r] * kSqrt2f;
            }
          }
        };

        std::vector<std::vector<float>> g_early_store(chr_n);
        constexpr size_t kStripe = 256;
        for (size_t s0 = 0; s0 < chr_n; s0 += kStripe) {
          size_t s1 = std::min(s0 + kStripe, chr_n);
          size_t w_min = s1;
          bool any_work = false;
          for (size_t li = s0; li < s1; ++li) {
            if (!gwork[chr_start + li].valid || first_lj_vec[li] >= li || !gram_ok_late[li]) continue;
            // Only resolve via pure Gram if ALL valid neighbors in [flj, li) are also gram_ok_early
            bool all_ok = true;
            for (size_t lj = first_lj_vec[li]; lj < li; ++lj) {
              if (gwork[chr_start + lj].valid && !gram_ok_early[lj]) { all_ok = false; break; }
            }
            if (!all_ok) continue;
            if (first_lj_vec[li] < w_min) w_min = first_lj_vec[li];
            any_work = true;
          }
          if (!any_work) continue;

          for (size_t j = 0; j < w_min; ++j) {
            if (!g_early_store[j].empty()) std::vector<float>().swap(g_early_store[j]);
          }

          std::vector<size_t> to_compute;
          to_compute.reserve(s1 - w_min);
          for (size_t j = w_min; j < s1; ++j) {
            if (gram_ok_early[j] && g_early_store[j].empty()) to_compute.push_back(j);
          }
          if (!to_compute.empty()) {
            for (size_t j : to_compute) g_early_store[j].resize(gram_len);
            std::atomic<size_t> next_k{0};
            auto g_worker = [&]() {
              std::vector<float> M_buf(static_cast<size_t>(n_indiv) * n_indiv);
              while (true) {
                size_t k = next_k.fetch_add(1, std::memory_order_relaxed);
                if (k >= to_compute.size()) break;
                size_t j = to_compute[k];
                build_packed_gram(j, false, M_buf.data(), g_early_store[j].data());
              }
            };
            std::vector<std::thread> pool;
            int nt = std::min<int>(nthreads, static_cast<int>(to_compute.size()));
            for (int t = 0; t < nt; ++t) pool.emplace_back(g_worker);
            for (auto& th : pool) th.join();
          }

          std::vector<int> win_col(s1 - w_min, -1);
          size_t n_win = 0;
          for (size_t j = w_min; j < s1; ++j) {
            if (gram_ok_early[j] && !g_early_store[j].empty()) win_col[j - w_min] = static_cast<int>(n_win++);
          }
          if (n_win == 0) continue;
          std::vector<float> G_win(gram_len * n_win);
          {
            std::atomic<size_t> next_j{w_min};
            auto cp_worker = [&]() {
              while (true) {
                size_t j = next_j.fetch_add(1, std::memory_order_relaxed);
                if (j >= s1) break;
                int wc = win_col[j - w_min];
                if (wc >= 0) {
                  std::memcpy(G_win.data() + static_cast<size_t>(wc) * gram_len,
                              g_early_store[j].data(), gram_len * sizeof(float));
                }
              }
            };
            std::vector<std::thread> pool;
            for (int t = 0; t < nthreads; ++t) pool.emplace_back(cp_worker);
            for (auto& th : pool) th.join();
          }

          std::vector<size_t> gram_targets;
          gram_targets.reserve(s1 - s0);
          for (size_t li = s0; li < s1; ++li) {
            if (!gwork[chr_start + li].valid || first_lj_vec[li] >= li || !gram_ok_late[li]) continue;
            bool all_ok = true;
            for (size_t lj = first_lj_vec[li]; lj < li; ++lj) {
              if (gwork[chr_start + lj].valid && !gram_ok_early[lj]) { all_ok = false; break; }
            }
            if (all_ok) {
              gram_targets.push_back(li);
              row_done[li] = 1;
            }
          }

          constexpr size_t kTileI = 16;
          constexpr size_t kGramChunk = 16384;
          const size_t n_tiles_i = (gram_targets.size() + kTileI - 1) / kTileI;
          std::atomic<size_t> next_ti{0};
          auto dot_worker = [&]() {
            std::vector<float> M_buf(static_cast<size_t>(n_indiv) * n_indiv);
            std::vector<float> G_late_tile(gram_len * kTileI);
            std::vector<float> Dots;
            std::vector<double> Dots_f64;
            while (true) {
              size_t ti = next_ti.fetch_add(1, std::memory_order_relaxed);
              if (ti >= n_tiles_i) break;
              size_t t0 = ti * kTileI;
              size_t t1 = std::min(t0 + kTileI, gram_targets.size());
              int b_cnt = static_cast<int>(t1 - t0);

              int batch_c0 = static_cast<int>(n_win);
              int batch_c1 = 0;
              for (int bi = 0; bi < b_cnt; ++bi) {
                size_t li = gram_targets[t0 + bi];
                for (size_t lj = first_lj_vec[li]; lj < li; ++lj) {
                  int wc = win_col[lj - w_min];
                  if (wc >= 0) {
                    if (wc < batch_c0) batch_c0 = wc;
                    if (wc + 1 > batch_c1) batch_c1 = wc + 1;
                  }
                }
                float* dst = G_late_tile.data() + static_cast<size_t>(bi) * gram_len;
                if (all_same_el[li] && !g_early_store[li].empty()) {
                  std::memcpy(dst, g_early_store[li].data(), gram_len * sizeof(float));
                } else {
                  build_packed_gram(li, true, M_buf.data(), dst);
                }
              }
              if (batch_c0 >= batch_c1) continue;
              int W_g = batch_c1 - batch_c0;
              const size_t n_d = static_cast<size_t>(W_g) * static_cast<size_t>(b_cnt);
              Dots.resize(n_d);
              Dots_f64.assign(n_d, 0.0);
              const float* G_win_base = G_win.data() + static_cast<size_t>(batch_c0) * gram_len;
              for (size_t k0 = 0; k0 < gram_len; k0 += kGramChunk) {
                int klen = static_cast<int>(std::min(kGramChunk, gram_len - k0));
                blas::sgemm_atb(W_g, b_cnt, klen,
                                G_win_base + k0, static_cast<int>(gram_len),
                                G_late_tile.data() + k0, static_cast<int>(gram_len),
                                Dots.data(), W_g);
                for (size_t d = 0; d < n_d; ++d) Dots_f64[d] += static_cast<double>(Dots[d]);
              }

              for (int bi = 0; bi < b_cnt; ++bi) {
                size_t li = gram_targets[t0 + bi];
                size_t first_lj = first_lj_vec[li];
                auto& g_i = gwork[chr_start + li];
                int nb_i = static_cast<int>(bmeta[li].size());
                const double* dcol = Dots_f64.data() + static_cast<size_t>(bi) * W_g;
                g_i.corr_edges.reserve(li - first_lj);

                for (size_t lj = first_lj; lj < li; ++lj) {
                  const auto& g_j = gwork[chr_start + lj];
                  if (!g_j.valid) continue;
                  int wc = win_col[lj - w_min];
                  int nb_j = static_cast<int>(bmeta[lj].size());
                  double dot = dcol[wc - batch_c0];
                  double r = (nb_j == 1 && nb_i == 1) ? dot : (dot / (g_j.full_gene_sd * g_i.full_gene_sd));
                  if (r < 0.0) r = 0.0;
                  else if (r > 1.0) r = 1.0;
                  g_i.corr_edges.push_back({static_cast<uint32_t>(chr_start + lj), static_cast<float>(r)});
                }
              }
            }
          };
          std::vector<std::thread> pool;
          int nt = std::min<int>(nthreads, static_cast<int>(n_tiles_i));
          for (int t = 0; t < nt; ++t) pool.emplace_back(dot_worker);
          for (auto& th : pool) th.join();
        }
      }

      // Exact fallback for any remaining rows (missing genotypes or N > 1024)
      {
        std::vector<size_t> fb_lis;
        for (size_t li = 0; li < chr_n; ++li) {
          if (!row_done[li] && gwork[chr_start + li].valid && first_lj_vec[li] < li) {
            fb_lis.push_back(li);
          }
        }
        if (!fb_lis.empty()) {
          std::atomic<size_t> next_fb{0};
          auto worker = [&]() {
            std::vector<float> C_buf;
            std::vector<double> covs;
            while (true) {
              size_t fi = next_fb.fetch_add(1, std::memory_order_relaxed);
              if (fi >= fb_lis.size()) break;
              size_t li = fb_lis[fi];
              size_t gi = chr_start + li;
              auto& g_i = gwork[gi];
              size_t first_lj = first_lj_vec[li];

              const size_t col0 = gene_col_start[first_lj];
              const size_t col1 = gene_col_end[li - 1];
              const int W = static_cast<int>(col1 - col0);
              if (W <= 0) continue;

              const size_t win_len = li - first_lj;
              covs.assign(win_len, 0.0);
              const auto& dgi = bmeta[li];
              const int nb_i = static_cast<int>(dgi.size());

              for (int bi = 0; bi < nb_i; ++bi) {
                const auto& bmi = dgi[bi];
                const int m_i = bmi.same_el ? bmi.m_early : bmi.m_late;
                const float* X_i = bmi.same_el
                                       ? (X_early_all.data() + bmi.early_col_off * static_cast<size_t>(n_indiv))
                                       : bmi.X_late.data();
                const uint8_t* const* bed_i = bmi.same_el ? bmi.bed_early.data() : bmi.bed_late.data();
                const SnpQcStats* st_i = bmi.same_el ? bmi.st_early.data() : bmi.st_late.data();

                C_buf.resize(static_cast<size_t>(m_i) * W);
                blas::sgemm_atb(m_i, W, n_indiv,
                                X_i, n_indiv,
                                X_early_all.data() + col0 * static_cast<size_t>(n_indiv), n_indiv,
                                C_buf.data(), m_i);

                const double scale_i = static_cast<double>(bmi.total) / static_cast<double>(m_i);

                for (size_t lj = first_lj; lj < li; ++lj) {
                  const auto& g_j = gwork[chr_start + lj];
                  if (!g_j.valid) continue;
                  const auto& dgj = bmeta[lj];
                  const int nb_j = static_cast<int>(dgj.size());
                  const bool multi = (nb_j > 1 || nb_i > 1);
                  double acc = 0.0;

                  for (int bj = 0; bj < nb_j; ++bj) {
                    const auto& bmj = dgj[bj];
                    const int m_j = bmj.m_early;
                    const size_t rel_c = bmj.early_col_off - col0;
                    const float* blk_C = C_buf.data() + rel_c * static_cast<size_t>(m_i);
                    double ssq = 0.0;

                    if (!bmj.has_miss_early && !bmi.has_miss_late) {
                      const size_t len = static_cast<size_t>(m_i) * static_cast<size_t>(m_j);
                      for (size_t k = 0; k < len; ++k) {
                        double v = static_cast<double>(blk_C[k]);
                        ssq += v * v;
                      }
                      ssq *= inv_nm1_sq;
                    } else {
                      for (int cj = 0; cj < m_j; ++cj) {
                        const uint32_t mj_miss = bmj.has_miss_early ? bmj.st_early[cj].n_miss : 0u;
                        const float rj_scale = bmj.has_miss_early ? bmj.st_early[cj].rescale : 1.0f;
                        const float* col_ptr = blk_C + static_cast<size_t>(cj) * m_i;
                        for (int ri = 0; ri < m_i; ++ri) {
                          const uint32_t mi_miss = bmi.has_miss_late ? st_i[ri].n_miss : 0u;
                          float ps;
                          if (mi_miss == 0 || mj_miss == 0) {
                            ps = (bmi.has_miss_late ? st_i[ri].rescale : 1.0f) * rj_scale;
                          } else {
                            uint32_t both = count_both_missing(bed_i[ri], bmj.bed_early[cj], n_indiv);
                            ps = fN / static_cast<float>(n_indiv - static_cast<int>(mi_miss + mj_miss - both));
                          }
                          double v = static_cast<double>(col_ptr[ri]) * static_cast<double>(ps) * inv_nm1;
                          ssq += v * v;
                        }
                      }
                    }

                    double bcov = ssq * (static_cast<double>(bmj.total) / static_cast<double>(m_j)) * scale_i;
                    if (multi) {
                      acc += bcov / (g_j.block_sds[bj] * g_i.block_sds[bi]);
                    } else {
                      acc += bcov;
                    }
                  }
                  covs[lj - first_lj] += acc;
                }
              }

              g_i.corr_edges.reserve(win_len);
              for (size_t lj = first_lj; lj < li; ++lj) {
                const auto& g_j = gwork[chr_start + lj];
                if (!g_j.valid) continue;
                double r = covs[lj - first_lj] / (g_j.full_gene_sd * g_i.full_gene_sd);
                if (r < 0.0) r = 0.0;
                else if (r > 1.0) r = 1.0;
                g_i.corr_edges.push_back({static_cast<uint32_t>(chr_start + lj), static_cast<float>(r)});
              }
            }
          };
          std::vector<std::thread> pool;
          int nt = std::min<int>(nthreads, static_cast<int>(fb_lis.size()));
          for (int t = 0; t < nt; ++t) pool.emplace_back(worker);
          for (auto& th : pool) th.join();
        }
      }

      chr_start = chr_end;
    }
  }

  // Flatten all sections into contiguous arrays & write 16-byte aligned .mldc file
  std::string gene_names_blob;
  std::vector<CachedGene> c_genes(n_genes);
  std::vector<uint32_t> c_gene_snps;
  std::vector<CachedBlock> c_blocks;
  std::vector<double> c_eigs;
  std::vector<double> c_bcorrs;
  std::vector<float> c_rtri;
  std::vector<CachedGeneCorr> c_edges;

  for (size_t i = 0; i < n_genes; ++i) {
    const auto& gw = gwork[i];
    auto& cg = c_genes[i];
    cg.name_off = gene_names_blob.size();
    cg.name_len = static_cast<uint32_t>(gw.name.size());
    gene_names_blob.append(gw.name);
    gene_names_blob.push_back('\0');

    cg.chr = gw.chr;
    cg.start = gw.start;
    cg.stop = gw.stop;

    cg.snp_offset = c_gene_snps.size();
    cg.n_snps = static_cast<uint32_t>(gw.snps.size());
    c_gene_snps.insert(c_gene_snps.end(), gw.snps.begin(), gw.snps.end());

    cg.block_offset = static_cast<uint32_t>(c_blocks.size());
    cg.n_blocks = static_cast<uint32_t>(gw.block_ranges.size());
    cg.full_nparam = static_cast<uint32_t>(gw.full_nparam);
    cg.full_gene_sd = gw.full_gene_sd;
    cg.full_mean_mac = gw.full_mean_mac;
    cg.valid = gw.valid ? 1u : 0u;

    for (size_t b = 0; b < gw.block_ranges.size(); ++b) {
      CachedBlock cb{};
      cb.snp_local_offset = static_cast<uint32_t>(gw.block_ranges[b].first);
      cb.snp_count = static_cast<uint32_t>(gw.block_ranges[b].second);
      cb.eig_offset = c_eigs.size();
      cb.ncomp = static_cast<uint32_t>(gw.block_eigs[b].size());
      cb.nparam = static_cast<uint32_t>(gw.block_nparams[b]);
      cb.block_var = gw.block_vars[b];
      c_eigs.insert(c_eigs.end(), gw.block_eigs[b].begin(), gw.block_eigs[b].end());
      c_blocks.push_back(cb);
    }

    cg.block_corr_offset = c_bcorrs.size();
    c_bcorrs.insert(c_bcorrs.end(), gw.block_corr_mat.begin(), gw.block_corr_mat.end());

    if (!gw.r_tri.empty()) {
      cg.r_tri_offset = c_rtri.size();
      c_rtri.insert(c_rtri.end(), gw.r_tri.begin(), gw.r_tri.end());
    } else if (gw.snps.size() == 1) {
      cg.r_tri_offset = c_rtri.size();  // 0-length valid R_tri
    } else {
      cg.r_tri_offset = kNoRTri;
    }

    cg.corr_edge_offset = c_edges.size();
    cg.corr_edge_count = static_cast<uint32_t>(gw.corr_edges.size());
    c_edges.insert(c_edges.end(), gw.corr_edges.begin(), gw.corr_edges.end());
  }

  auto align16 = [](uint64_t x) -> uint64_t { return (x + 15ULL) & ~15ULL; };
  CacheHeader hdr{};
  std::memcpy(hdr.magic, kCacheMagic, 8);
  hdr.version = kCacheVersion;
  hdr.n_indiv = static_cast<uint32_t>(n_indiv);
  hdr.bytes_per_snp = static_cast<uint32_t>(bps);
  hdr.block_size = static_cast<uint32_t>(block_sz);
  hdr.r_cap = cfg.r_cap;
  hdr.corr_range_bp = cfg.corr_range_bp;
  hdr.human_chr = human_chr ? 1u : 0u;

  hdr.n_unique_snps = n_unique;
  hdr.n_synonym_names = n_syns;
  hdr.n_genes = n_genes;
  hdr.n_gene_snp_entries = c_gene_snps.size();
  hdr.n_blocks = c_blocks.size();
  hdr.n_eigenvalues = c_eigs.size();
  hdr.n_block_corrs = c_bcorrs.size();
  hdr.n_r_tri_floats = c_rtri.size();
  hdr.n_gene_corr_edges = c_edges.size();
  hdr.hash_table_cap = ht_cap;

  uint64_t off = align16(sizeof(CacheHeader));
  auto place = [&](uint64_t bytes) -> uint64_t {
    uint64_t start = off;
    off = align16(off + bytes);
    return start;
  };

  hdr.off_snp_names_blob = place(snp_names_blob.size());
  hdr.size_snp_names_blob = snp_names_blob.size();
  hdr.off_snp_name_offsets = place(snp_name_offsets.size() * sizeof(uint64_t));
  hdr.off_snp_hash_table = place(hash_table.size() * sizeof(CacheHashEntry));
  hdr.off_snp_qc_stats = place(kept_qc.size() * sizeof(SnpQcStats));
  hdr.off_snp_bed_packed = place(packed_bed.size());

  hdr.off_gene_names_blob = place(gene_names_blob.size());
  hdr.size_gene_names_blob = gene_names_blob.size();
  hdr.off_genes = place(c_genes.size() * sizeof(CachedGene));
  hdr.off_gene_snp_indices = place(c_gene_snps.size() * sizeof(uint32_t));
  hdr.off_blocks = place(c_blocks.size() * sizeof(CachedBlock));
  hdr.off_eigenvalues = place(c_eigs.size() * sizeof(double));
  hdr.off_block_corrs = place(c_bcorrs.size() * sizeof(double));
  hdr.off_r_tri_data = place(c_rtri.size() * sizeof(float));
  hdr.off_gene_corr_edges = place(c_edges.size() * sizeof(CachedGeneCorr));
  hdr.total_file_size = off;

  FILE* fp = std::fopen(cfg.out_cache_path.c_str(), "wb");
  if (!fp) throw std::runtime_error("Cannot open output LD cache file: " + cfg.out_cache_path);
  static const uint8_t kZeros[16] = {0};

  auto write_section = [&](uint64_t target_off, const void* ptr, size_t nbytes) {
    uint64_t cur = static_cast<uint64_t>(std::ftell(fp));
    if (cur < target_off) {
      size_t pad = static_cast<size_t>(target_off - cur);
      while (pad > 0) {
        size_t chunk = std::min<size_t>(pad, 16);
        std::fwrite(kZeros, 1, chunk, fp);
        pad -= chunk;
      }
    }
    if (nbytes > 0) {
      if (std::fwrite(ptr, 1, nbytes, fp) != nbytes) {
        throw std::runtime_error("Failed writing LD cache section");
      }
    }
  };

  write_section(0, &hdr, sizeof(hdr));
  write_section(hdr.off_snp_names_blob, snp_names_blob.data(), snp_names_blob.size());
  write_section(hdr.off_snp_name_offsets, snp_name_offsets.data(), snp_name_offsets.size() * sizeof(uint64_t));
  write_section(hdr.off_snp_hash_table, hash_table.data(), hash_table.size() * sizeof(CacheHashEntry));
  write_section(hdr.off_snp_qc_stats, kept_qc.data(), kept_qc.size() * sizeof(SnpQcStats));
  write_section(hdr.off_snp_bed_packed, packed_bed.data(), packed_bed.size());

  write_section(hdr.off_gene_names_blob, gene_names_blob.data(), gene_names_blob.size());
  write_section(hdr.off_genes, c_genes.data(), c_genes.size() * sizeof(CachedGene));
  write_section(hdr.off_gene_snp_indices, c_gene_snps.data(), c_gene_snps.size() * sizeof(uint32_t));
  write_section(hdr.off_blocks, c_blocks.data(), c_blocks.size() * sizeof(CachedBlock));
  write_section(hdr.off_eigenvalues, c_eigs.data(), c_eigs.size() * sizeof(double));
  write_section(hdr.off_block_corrs, c_bcorrs.data(), c_bcorrs.size() * sizeof(double));
  write_section(hdr.off_r_tri_data, c_rtri.data(), c_rtri.size() * sizeof(float));
  write_section(hdr.off_gene_corr_edges, c_edges.data(), c_edges.size() * sizeof(CachedGeneCorr));

  // Pad to total_file_size
  write_section(hdr.total_file_size, kZeros, 0);
  std::fclose(fp);

  std::cerr << "[magma-cache] Wrote LD cache " << cfg.out_cache_path << " ("
            << (static_cast<double>(hdr.total_file_size) / (1024.0 * 1024.0)) << " MB; "
            << n_genes << " genes, " << n_unique << " SNPs, " << n_syns << " synonyms, "
            << c_edges.size() << " cached 5Mb gene-corr edges)\n";
}

}  // namespace mc
