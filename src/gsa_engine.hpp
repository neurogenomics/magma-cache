#pragma once

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <limits>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "blas_lapack.hpp"
#include "io_utils.hpp"
#include "math_stats.hpp"

namespace mc {

struct GsaConfig {
  std::string gene_results_file;  // .genes.raw
  std::string gene_covar_file;    // --gene-covar
  std::string set_annot_file;     // --set-annot (row-based or col-based)
  std::string gsa_cache_file;     // optional: save/load pre-inverted Sigma^{-1} blocks
  std::string out_prefix = "magma";

  // --gene-covar modifiers
  bool fill_missing_genes = false;       // missing-genes=fill (default: drop)
  std::string impute_type = "median";    // median | mean | drop | value
  double impute_value = 0.0;
  double max_miss_prop = 0.05;

  // --model modifiers
  int direction_covar = 0;   // 0 = two-sided (MAGMA default for covar), +1 = pos, -1 = neg
  int direction_sets = 1;    // +1 = pos (MAGMA default for sets)
  bool residualize_core = true;
  bool allow_collinear = false;
  std::string correct_mode = "all";  // all | none | include | exclude
  std::vector<std::string> correct_list;
  std::vector<std::string> condition_list;
  std::vector<std::string> condition_hide_list;
  std::vector<std::string> condition_resid_list;

  // Constants matching MAGMA v1.10 defaults
  double gc_correction = 1.1;
  double pc_prune = 0.1;
  double zstat_trunc_low = 3.0;
  double zstat_trunc_high = 6.0;
  double covar_trunc_sd = 5.0;
  double min_var_sd = 1e-10;
  double det_thresh = 0.025;
  double pc_prune_vars = 1e-5;
  int abbreviate_len = 30;
  int threads = 0;
};

struct RawGeneEntry {
  std::string name;
  int chr = 0;
  uint64_t start = 0;
  uint64_t stop = 0;
  double nsnps = 0.0;
  double nparam = 0.0;
  double nsamp = -1.0;
  double mac = -1.0;
  double zstat = 0.0;
  bool valid_zstat = false;
  std::vector<double> corrs;  // correlations with preceding genes in original .genes.raw
};

struct ParsedGenesRaw {
  std::vector<RawGeneEntry> genes;
  bool has_nsamp = false;
  bool has_mac = false;
  bool human_chr = true;
  uint64_t file_fingerprint = 0;
};

// Parse MAGMA .genes.raw file. When meta_only=true, skips parsing trailing correlation floats
// (fast path for warm --gsa-cache hits, saving ~980k float parses on full-genome inputs).
inline ParsedGenesRaw parse_genes_raw(const std::string& path, bool meta_only = false) {
  MappedFile f(path);
  ParsedGenesRaw out;
  const char* p = f.data();
  const char* end = p + f.size();

  // Compute fast file-content fingerprint (size + first/mid/last 8KB slices)
  {
    uint64_t fp = static_cast<uint64_t>(f.size()) ^ 14695981039346656037ULL;
    auto mix_slice = [&](size_t off, size_t len) {
      if (off >= f.size()) return;
      size_t n = std::min(len, f.size() - off);
      fp ^= fnv1a_64(std::string_view(f.data() + off, n));
      fp *= 1099511628211ULL;
    };
    mix_slice(0, 8192);
    if (f.size() > 16384) mix_slice(f.size() / 2, 8192);
    if (f.size() > 8192) mix_slice(f.size() - 8192, 8192);
    out.file_fingerprint = fp;
  }

  int version_id = 0;
  std::vector<std::string> covar_cols;
  std::vector<std::string_view> toks;
  toks.reserve(meta_only ? 16 : 256);

  int base_cols = -1;
  int col_nsamp = -1;
  int col_mac = -1;
  int col_zstat = -1;

  while (p < end) {
    const char* nl = static_cast<const char*>(std::memchr(p, '\n', static_cast<size_t>(end - p)));
    const char* le = nl ? nl : end;
    std::string_view line(p, static_cast<size_t>(le - p));
    p = nl ? (nl + 1) : end;

    while (!line.empty() && (line.front() == ' ' || line.front() == '\t')) line.remove_prefix(1);
    if (line.empty()) continue;

    if (line.front() == '#') {
      // Parse header params: # VERSION = 110, # COVAR = NSAMP MAC, # NONHUMAN = 1
      line.remove_prefix(1);
      size_t eq = line.find('=');
      if (eq != std::string_view::npos) {
        std::vector<std::string_view> kt, vt;
        split_ws(line.substr(0, eq), kt);
        split_ws(line.substr(eq + 1), vt);
        if (!kt.empty()) {
          std::string key = to_upper(kt[0]);
          if (key == "VERSION" && !vt.empty()) {
            uint64_t v = 0;
            if (parse_u64(vt[0], v)) version_id = static_cast<int>(v);
          } else if (key == "COVAR") {
            for (auto v : vt) covar_cols.push_back(to_upper(v));
          } else if (key == "NONHUMAN") {
            out.human_chr = false;
          }
        }
      }
      continue;
    }

    if (meta_only && base_cols > 0) {
      // Fast partial tokenization: stop right after base_cols (skip all correlation floats!)
      toks.clear();
      const char* cur = line.data();
      const char* lend = cur + line.size();
      while (cur < lend && static_cast<int>(toks.size()) < base_cols) {
        while (cur < lend && (*cur == ' ' || *cur == '\t' || *cur == '\r')) ++cur;
        if (cur >= lend) break;
        const char* t0 = cur;
        while (cur < lend && *cur != ' ' && *cur != '\t' && *cur != '\r') ++cur;
        toks.emplace_back(t0, static_cast<size_t>(cur - t0));
      }
      if (static_cast<int>(toks.size()) < base_cols) continue;
    } else {
      if (split_ws(line, toks) < 7) continue;
    }

    if (base_cols < 0) {
      int col = 6;  // GENE CHR START STOP NSNPS NPARAM
      if (covar_cols.empty() && version_id < 107) {
        // Legacy format fallback
        int rem = static_cast<int>(toks.size()) - col - 1;
        if (rem >= 1) covar_cols.push_back("NSAMP");
        if (rem >= 2) covar_cols.push_back("MAC");
      }
      for (const auto& cname : covar_cols) {
        if (cname == "NSAMP") {
          col_nsamp = col++;
          out.has_nsamp = true;
        } else if (cname == "MAC") {
          col_mac = col++;
          out.has_mac = true;
        } else {
          ++col;
        }
      }
      col_zstat = col++;
      base_cols = col;
    }

    if (static_cast<int>(toks.size()) < base_cols) continue;

    RawGeneEntry e;
    e.name = std::string(toks[0]);
    e.chr = parse_chr(toks[1], out.human_chr);
    parse_u64(toks[2], e.start);
    parse_u64(toks[3], e.stop);
    parse_double_fast(toks[4], e.nsnps);
    parse_double_fast(toks[5], e.nparam);
    if (col_nsamp >= 0) parse_double_fast(toks[col_nsamp], e.nsamp);
    if (col_mac >= 0) parse_double_fast(toks[col_mac], e.mac);
    double z = 0.0;
    if (toks[col_zstat] != "NA" && parse_double_fast(toks[col_zstat], z) && std::isfinite(z)) {
      e.zstat = z;
      e.valid_zstat = true;
    }
    if (!meta_only) {
      int n_corrs = static_cast<int>(toks.size()) - base_cols;
      if (n_corrs > 0) {
        e.corrs.resize(n_corrs);
        for (int c = 0; c < n_corrs; ++c) {
          double cv = 0.0;
          parse_double_fast(toks[base_cols + c], cv);
          e.corrs[c] = cv;
        }
      }
    }
    out.genes.push_back(std::move(e));
  }
  return out;
}

// Block-diagonal gene-gene inverse correlation matrix Sigma^{-1}
struct SigmaBlock {
  int from = 0;
  int size = 0;
  bool is_indep = true;
  int rank = 0;
  std::vector<double> inv;         // owned storage (when computed in-memory)
  const double* inv_ptr = nullptr; // zero-copy mmap pointer (when loaded from .gsac)
  const double* data() const { return inv_ptr ? inv_ptr : inv.data(); }
};

// Binary zero-copy mmap cache for pre-inverted Sigma^{-1} blocks (.gsac v2)
struct GsaInvCacheHeader {
  char magic[8];
  uint64_t signature_hash;
  uint32_t n_genes;
  uint32_t n_blocks;
  int32_t total_rank;
  uint32_t pad;
};
struct GsaInvBlockMeta {
  int32_t from;
  int32_t size;
  int32_t rank;
  uint32_t is_indep;
  uint64_t data_offset;  // in doubles
};

inline uint64_t compute_sigma_signature(uint64_t raw_file_fingerprint,
                                        const std::vector<RawGeneEntry>& all_genes,
                                        const std::vector<int>& active_orig_ids,
                                        double gc_correction, double pc_prune) {
  uint64_t h = 14695981039346656037ULL;
  auto mix = [&](uint64_t v) {
    h ^= v;
    h *= 1099511628211ULL;
  };
  mix(raw_file_fingerprint);
  mix(active_orig_ids.size());
  uint64_t gc_bits = 0, pr_bits = 0;
  std::memcpy(&gc_bits, &gc_correction, 8);
  std::memcpy(&pr_bits, &pc_prune, 8);
  mix(gc_bits);
  mix(pr_bits);
  for (int id : active_orig_ids) {
    mix(static_cast<uint64_t>(id));
    mix(fnv1a_64(all_genes[id].name));
  }
  return h;
}

inline bool load_sigma_inv_cache_mmap(const std::string& path, uint64_t expected_sig, int expected_G,
                                      MappedFile& out_map, std::vector<SigmaBlock>& out_blocks, int& out_rank) {
  struct stat st {};
  if (::stat(path.c_str(), &st) != 0 || !S_ISREG(st.st_mode)) return false;
  try {
    out_map.open(path);
  } catch (...) {
    return false;
  }
  if (out_map.size() < sizeof(GsaInvCacheHeader)) return false;
  const uint8_t* base = out_map.bytes();
  const auto* hdr = reinterpret_cast<const GsaInvCacheHeader*>(base);
  if (std::memcmp(hdr->magic, "GSAC0002", 8) != 0 ||
      hdr->signature_hash != expected_sig ||
      static_cast<int>(hdr->n_genes) != expected_G) {
    return false;
  }
  size_t meta_bytes = static_cast<size_t>(hdr->n_blocks) * sizeof(GsaInvBlockMeta);
  if (out_map.size() < sizeof(GsaInvCacheHeader) + meta_bytes) return false;
  const auto* metas = reinterpret_cast<const GsaInvBlockMeta*>(base + sizeof(GsaInvCacheHeader));
  const size_t data_byte_off = sizeof(GsaInvCacheHeader) + meta_bytes;
  const double* data_base = reinterpret_cast<const double*>(base + data_byte_off);
  const size_t avail_doubles = (out_map.size() - data_byte_off) / sizeof(double);

  out_blocks.clear();
  out_blocks.resize(hdr->n_blocks);
  for (uint32_t i = 0; i < hdr->n_blocks; ++i) {
    auto& sb = out_blocks[i];
    sb.from = metas[i].from;
    sb.size = metas[i].size;
    sb.rank = metas[i].rank;
    sb.is_indep = (metas[i].is_indep != 0);
    if (!sb.is_indep) {
      size_t cnt = static_cast<size_t>(sb.size) * sb.size;
      if (metas[i].data_offset + cnt > avail_doubles) return false;
      sb.inv_ptr = data_base + metas[i].data_offset;
    }
  }
  out_rank = hdr->total_rank;
  return true;
}

inline void save_sigma_inv_cache(const std::string& path, uint64_t sig, int G,
                                 const std::vector<SigmaBlock>& blocks, int total_rank) {
  FILE* fp = std::fopen(path.c_str(), "wb");
  if (!fp) return;
  GsaInvCacheHeader hdr{};
  std::memcpy(hdr.magic, "GSAC0002", 8);
  hdr.signature_hash = sig;
  hdr.n_genes = static_cast<uint32_t>(G);
  hdr.n_blocks = static_cast<uint32_t>(blocks.size());
  hdr.total_rank = total_rank;
  std::fwrite(&hdr, sizeof(hdr), 1, fp);

  std::vector<GsaInvBlockMeta> metas(blocks.size());
  uint64_t off = 0;
  for (size_t i = 0; i < blocks.size(); ++i) {
    metas[i].from = blocks[i].from;
    metas[i].size = blocks[i].size;
    metas[i].rank = blocks[i].rank;
    metas[i].is_indep = blocks[i].is_indep ? 1u : 0u;
    metas[i].data_offset = off;
    if (!blocks[i].is_indep) off += static_cast<uint64_t>(blocks[i].size) * blocks[i].size;
  }
  if (!metas.empty()) std::fwrite(metas.data(), sizeof(GsaInvBlockMeta), metas.size(), fp);
  for (const auto& sb : blocks) {
    if (!sb.is_indep && sb.data() != nullptr) {
      std::fwrite(sb.data(), sizeof(double), static_cast<size_t>(sb.size) * sb.size, fp);
    }
  }
  std::fclose(fp);
}

// Build and invert block-diagonal Sigma (filtered to active_orig_ids in ascending order) in parallel!
inline int build_and_invert_sigma(const std::vector<RawGeneEntry>& all_genes,
                                  const std::vector<int>& active_orig_ids,
                                  double gc_correction, double pc_prune, int nthreads,
                                  std::vector<SigmaBlock>& out_blocks) {
  out_blocks.clear();
  const int G = static_cast<int>(active_orig_ids.size());
  if (G == 0) return 0;

  // Determine where block breaks occur among active genes (matching MAGMA's filtered GeneMatrix logic):
  // Active gene i starts a new block if i == 0 OR its original corr vector does not reach active_orig_ids[i-1].
  std::vector<uint8_t> starts_new(G, 0);
  starts_new[0] = 1;
  for (int i = 1; i < G; ++i) {
    int orig_i = active_orig_ids[i];
    int orig_prev = active_orig_ids[i - 1];
    int csz = static_cast<int>(all_genes[orig_i].corrs.size());
    if (csz < (orig_i - orig_prev)) {
      starts_new[i] = 1;
    }
  }

  // Group into IndepBlocks (size 1 runs merged) and CorrBlocks (size >= 2)
  int from = 0;
  for (int i = 1; i <= G; ++i) {
    if (i == G || starts_new[i]) {
      int sz = i - from;
      if (sz == 1) {
        if (!out_blocks.empty() && out_blocks.back().is_indep) {
          out_blocks.back().size += 1;
          out_blocks.back().rank += 1;
        } else {
          SigmaBlock sb;
          sb.from = from;
          sb.size = 1;
          sb.is_indep = true;
          sb.rank = 1;
          out_blocks.push_back(std::move(sb));
        }
      } else {
        SigmaBlock sb;
        sb.from = from;
        sb.size = sz;
        sb.is_indep = false;
        sb.inv.assign(static_cast<size_t>(sz) * sz, 0.0);
        for (int r = 0; r < sz; ++r) {
          sb.inv[static_cast<size_t>(r) * sz + r] = 1.0;
          int orig_r = active_orig_ids[from + r];
          const auto& rc = all_genes[orig_r].corrs;
          int csz = static_cast<int>(rc.size());
          int corr_base = orig_r - csz;
          for (int c = 0; c < r; ++c) {
            int orig_c = active_orig_ids[from + c];
            int idx = orig_c - corr_base;
            if (idx >= 0 && idx < csz) {
              double v = rc[idx];
              if (gc_correction != 1.0 && v > 0.0) v = std::pow(v, gc_correction);
              else if (gc_correction != 1.0 && v <= 0.0) v = 0.0;
              // Column-major lower triangle: col c, row r
              sb.inv[static_cast<size_t>(c) * sz + r] = v;
              sb.inv[static_cast<size_t>(r) * sz + c] = v;
            }
          }
        }
        out_blocks.push_back(std::move(sb));
      }
      from = i;
    }
  }

  // Collect CorrBlocks and sort descending by size for optimal multi-threaded load balancing!
  std::vector<size_t> corr_indices;
  for (size_t b = 0; b < out_blocks.size(); ++b) {
    if (!out_blocks[b].is_indep) corr_indices.push_back(b);
  }
  std::sort(corr_indices.begin(), corr_indices.end(), [&](size_t a, size_t b) {
    return out_blocks[a].size > out_blocks[b].size;
  });

  std::atomic<size_t> next_c{0};
  auto worker = [&]() {
    while (true) {
      size_t k = next_c.fetch_add(1, std::memory_order_relaxed);
      if (k >= corr_indices.size()) break;
      SigmaBlock& sb = out_blocks[corr_indices[k]];
      sb.rank = blas::invert_sym_matrix_double(sb.size, sb.inv.data(), pc_prune, false);
    }
  };
  int use_threads = std::min<int>(nthreads, std::max<int>(1, static_cast<int>(corr_indices.size())));
  std::vector<std::thread> pool;
  for (int t = 0; t < use_threads; ++t) pool.emplace_back(worker);
  for (auto& th : pool) th.join();

  int total_rank = 0;
  for (const auto& sb : out_blocks) total_rank += sb.rank;
  return total_rank;
}

// Compute U = Sigma^{-1} * V where V is (G x M) col-major double, U is (G x M) col-major double.
// Uses batched BLAS dsymm/dgemm per CorrBlock and parallelizes across blocks!
inline void apply_sigma_inv_batch(const std::vector<SigmaBlock>& blocks, int G, int M,
                                  const double* V, double* U, int nthreads) {
  if (M <= 0 || G <= 0) return;

  // Handle IndepBlocks directly and CorrBlocks with BLAS dgemm
  std::atomic<size_t> next_b{0};
  auto worker = [&]() {
    while (true) {
      size_t bi = next_b.fetch_add(1, std::memory_order_relaxed);
      if (bi >= blocks.size()) break;
      const SigmaBlock& sb = blocks[bi];
      if (sb.is_indep) {
        for (int m = 0; m < M; ++m) {
          std::memcpy(U + static_cast<size_t>(m) * G + sb.from,
                      V + static_cast<size_t>(m) * G + sb.from,
                      static_cast<size_t>(sb.size) * sizeof(double));
        }
      } else {
        // U_blk = sb.inv * V_blk using col-major dgemm with leading dimension G!
        blas::dgemm_cm(false, false, sb.size, M, sb.size,
                       1.0, sb.data(), sb.size,
                       V + sb.from, G,
                       0.0, U + sb.from, G);
      }
    }
  };
  int use_threads = std::min<int>(nthreads, std::max<int>(1, static_cast<int>(blocks.size())));
  if (use_threads <= 1) {
    worker();
  } else {
    std::vector<std::thread> pool;
    for (int t = 0; t < use_threads; ++t) pool.emplace_back(worker);
    for (auto& th : pool) th.join();
  }
}

// Compute Sigma^{-1} * 1 (row sums of Sigma^{-1})
inline void apply_sigma_inv_ones(const std::vector<SigmaBlock>& blocks, int G, double* out) {
  for (const auto& sb : blocks) {
    if (sb.is_indep) {
      for (int i = 0; i < sb.size; ++i) out[sb.from + i] = 1.0;
    } else {
      for (int i = 0; i < sb.size; ++i) {
        double s = 0.0;
        const double* col = sb.data() + static_cast<size_t>(i) * sb.size;
        for (int j = 0; j < sb.size; ++j) s += col[j];
        out[sb.from + i] = s;
      }
    }
  }
}

// Truncate & optionally standardize a vector of length G (matching MAGMA SetVariables::prep_covar)
// Returns false if monotonic or sd < min_sd.
template <typename T>
inline bool prep_vector_magma(T* data, int G, double trunc_low, double trunc_high,
                              bool is_zstat, double min_sd,
                              double& out_orig_mean, double& out_orig_sd) {
  if (G <= 2) return false;
  double sum = 0.0;
  for (int i = 0; i < G; ++i) sum += static_cast<double>(data[i]);
  double mean = sum / static_cast<double>(G);
  double ss = 0.0;
  for (int i = 0; i < G; ++i) {
    double d = static_cast<double>(data[i]) - mean;
    ss += d * d;
  }
  double sd = std::sqrt(ss / static_cast<double>(G - 1));

  double low = is_zstat ? (-trunc_low) : (mean - trunc_low * sd);
  double high = mean + trunc_high * sd;
  int trunc_count = 0;
  bool mono = true;
  T vals[2] = {data[0], data[0]};
  int cnts[2] = {0, 0};

  for (int i = 0; i < G; ++i) {
    double v = static_cast<double>(data[i]);
    if (v > high) {
      sum -= (v - high);
      data[i] = static_cast<T>(high);
      ++trunc_count;
    } else if (v < low) {
      sum += (low - v);
      data[i] = static_cast<T>(low);
      ++trunc_count;
    }
    if (mono) {
      if (data[i] == vals[0]) cnts[0]++;
      else if (cnts[1] == 0) { vals[1] = data[i]; cnts[1]++; }
      else if (data[i] == vals[1]) cnts[1]++;
      else mono = false;
      if (cnts[0] > 1 && cnts[1] > 1) mono = false;
    }
  }
  if (mono) return false;

  if (trunc_count > 0) {
    mean = sum / static_cast<double>(G);
    ss = 0.0;
    for (int i = 0; i < G; ++i) {
      double d = static_cast<double>(data[i]) - mean;
      ss += d * d;
    }
    sd = std::sqrt(ss / static_cast<double>(G - 1));
  }
  out_orig_mean = mean;
  out_orig_sd = (sd > min_sd) ? sd : 0.0;
  if (out_orig_sd < min_sd) return false;

  if (!is_zstat) {
    double inv_sd = 1.0 / sd;
    for (int i = 0; i < G; ++i) {
      data[i] = static_cast<T>((static_cast<double>(data[i]) - mean) * inv_sd);
    }
  }
  return true;
}

struct GsaResultRow {
  std::string name;
  std::string type;  // COVAR or SET
  int ngenes = 0;
  double beta = 0.0;
  double beta_std = 0.0;
  double se = 0.0;
  double pval = 1.0;
  bool valid = false;
};

// Run batched BLAS GLS for --gene-results + --gene-covar / --set-annot
inline void run_gsa_batched(const GsaConfig& cfg) {
  int nthreads = cfg.threads > 0 ? cfg.threads : static_cast<int>(std::thread::hardware_concurrency());
  if (nthreads < 1) nthreads = 1;

  bool try_gsac_fast = false;
  if (!cfg.gsa_cache_file.empty()) {
    struct stat st {};
    if (::stat(cfg.gsa_cache_file.c_str(), &st) == 0 && S_ISREG(st.st_mode)) {
      try_gsac_fast = true;
    }
  }
  ParsedGenesRaw raw = parse_genes_raw(cfg.gene_results_file, try_gsac_fast);
  if (raw.genes.empty()) throw std::runtime_error("No genes read from: " + cfg.gene_results_file);

  // Map gene name -> original index in raw.genes (only valid zstat genes active initially)
  const int n_raw = static_cast<int>(raw.genes.size());
  std::unordered_map<std::string_view, int> gene_to_raw;
  gene_to_raw.reserve(n_raw * 2);
  std::vector<uint8_t> gene_active(n_raw, 0);
  for (int i = 0; i < n_raw; ++i) {
    if (raw.genes[i].valid_zstat) {
      gene_to_raw.emplace(raw.genes[i].name, i);
      gene_active[i] = 1;
    }
  }

  // Load external --gene-covar if provided
  std::vector<std::string> cov_names;
  std::vector<std::vector<float>> cov_raw_cols;  // [n_cov][n_raw]
  std::vector<uint8_t> cov_valid;
  std::vector<uint8_t> in_covar_file(n_raw, 0);
  std::vector<int> row_miss_cnt(n_raw, 0);
  const float kMissFloat = std::numeric_limits<float>::quiet_NaN();
  bool has_covar = !cfg.gene_covar_file.empty();

  if (has_covar) {
    MappedFile cf(cfg.gene_covar_file);
    const char* p = cf.data();
    const char* end = p + cf.size();
    std::vector<std::string_view> toks;
    toks.reserve(256);

    // Header line: GENE cov1 cov2 ...
    while (p < end) {
      const char* nl = static_cast<const char*>(std::memchr(p, '\n', static_cast<size_t>(end - p)));
      const char* le = nl ? nl : end;
      std::string_view line(p, static_cast<size_t>(le - p));
      p = nl ? (nl + 1) : end;
      if (split_ws(line, toks) < 2) continue;
      for (size_t i = 1; i < toks.size(); ++i) cov_names.emplace_back(toks[i]);
      break;
    }
    const int n_cov = static_cast<int>(cov_names.size());
    if (n_cov == 0) throw std::runtime_error("No covariates found in: " + cfg.gene_covar_file);

    cov_raw_cols.assign(n_cov, std::vector<float>(n_raw, kMissFloat));
    cov_valid.assign(n_cov, 1);
    std::vector<int> non_miss(n_cov, 0);
    int total_matched_rows = 0;

    // Parallel chunked parsing across newline boundaries for large CTD covariate files
    const char* data_start = p;
    const size_t data_bytes = static_cast<size_t>(end - data_start);
    int nchunks = (data_bytes >= 256 * 1024 && nthreads > 1) ? std::min(nthreads, 16) : 1;
    std::vector<const char*> bounds(nchunks + 1);
    bounds[0] = data_start;
    bounds[nchunks] = end;
    for (int c = 1; c < nchunks; ++c) {
      const char* guess = data_start + (data_bytes * static_cast<size_t>(c)) / static_cast<size_t>(nchunks);
      const char* nl = static_cast<const char*>(std::memchr(guess, '\n', static_cast<size_t>(end - guess)));
      bounds[c] = nl ? (nl + 1) : end;
    }

    std::vector<std::atomic<uint8_t>> seen_gene(n_raw);
    for (int i = 0; i < n_raw; ++i) seen_gene[i].store(0, std::memory_order_relaxed);
    std::vector<std::vector<int>> chunk_non_miss(nchunks, std::vector<int>(n_cov, 0));
    std::vector<int> chunk_matched(nchunks, 0);
    std::atomic<int> dup_rid{-1};

    auto parse_cov_chunk = [&](int cid) {
      const char* cp = bounds[cid];
      const char* cend = bounds[cid + 1];
      std::vector<std::string_view> ltoks;
      ltoks.reserve(static_cast<size_t>(n_cov) + 4);
      auto& lnm = chunk_non_miss[cid];
      int lmatched = 0;

      while (cp < cend) {
        const char* nl = static_cast<const char*>(std::memchr(cp, '\n', static_cast<size_t>(cend - cp)));
        const char* le = nl ? nl : cend;
        std::string_view line(cp, static_cast<size_t>(le - cp));
        cp = nl ? (nl + 1) : cend;
        if (split_ws(line, ltoks) < static_cast<size_t>(n_cov + 1)) continue;
        auto it = gene_to_raw.find(ltoks[0]);
        if (it == gene_to_raw.end()) continue;
        int rid = it->second;
        if (seen_gene[rid].exchange(1, std::memory_order_relaxed) != 0) {
          dup_rid.store(rid, std::memory_order_relaxed);
          return;
        }
        ++lmatched;
        int rmiss = 0;
        for (int c = 0; c < n_cov; ++c) {
          std::string_view sv = ltoks[c + 1];
          double val = 0.0;
          if (sv == "NA" || sv == "NaN" || sv == "." || !parse_double_fast(sv, val) || !std::isfinite(val)) {
            cov_raw_cols[c][rid] = kMissFloat;
            ++rmiss;
          } else {
            cov_raw_cols[c][rid] = static_cast<float>(val);
            ++lnm[c];
          }
        }
        row_miss_cnt[rid] = rmiss;
      }
      chunk_matched[cid] = lmatched;
    };

    if (nchunks == 1) {
      parse_cov_chunk(0);
    } else {
      std::vector<std::thread> pool;
      pool.reserve(nchunks);
      for (int c = 0; c < nchunks; ++c) pool.emplace_back(parse_cov_chunk, c);
      for (auto& th : pool) th.join();
    }
    int dr = dup_rid.load(std::memory_order_relaxed);
    if (dr >= 0) {
      throw std::runtime_error("Duplicate gene in gene-covar file: " + raw.genes[dr].name);
    }
    for (int i = 0; i < n_raw; ++i) in_covar_file[i] = seen_gene[i].load(std::memory_order_relaxed);
    for (int cid = 0; cid < nchunks; ++cid) {
      total_matched_rows += chunk_matched[cid];
      for (int c = 0; c < n_cov; ++c) non_miss[c] += chunk_non_miss[cid][c];
    }

    int min_obs = std::max(static_cast<int>(std::ceil((1.0 - cfg.max_miss_prop) * total_matched_rows)), 10);
    for (int c = 0; c < n_cov; ++c) {
      if (non_miss[c] < min_obs) cov_valid[c] = 0;
    }

    // Missing gene / value filtering matching MAGMA SetVariables::process_missing
    bool drop_genes = (cfg.impute_type == "drop") || !cfg.fill_missing_genes;
    for (int i = 0; i < n_raw; ++i) {
      if (!gene_active[i]) continue;
      if (!in_covar_file[i]) {
        if (drop_genes) gene_active[i] = 0;
      } else if (cfg.impute_type == "drop") {
        // Check if any valid covariate is missing on gene i
        for (int c = 0; c < n_cov; ++c) {
          if (cov_valid[c] && std::isnan(cov_raw_cols[c][i])) {
            gene_active[i] = 0;
            break;
          }
        }
      }
    }
  }

  // Load external --set-annot if provided (row format: SET_NAME gene1 gene2 ...)
  std::vector<std::string> set_names;
  std::vector<std::vector<int>> set_raw_genes;
  bool has_sets = !cfg.set_annot_file.empty();
  if (has_sets) {
    MappedFile sf(cfg.set_annot_file);
    const char* p = sf.data();
    const char* end = p + sf.size();
    std::vector<std::string_view> toks;
    toks.reserve(512);
    while (p < end) {
      const char* nl = static_cast<const char*>(std::memchr(p, '\n', static_cast<size_t>(end - p)));
      const char* le = nl ? nl : end;
      std::string_view line(p, static_cast<size_t>(le - p));
      p = nl ? (nl + 1) : end;
      if (split_ws(line, toks) < 2) continue;
      if (toks[0].front() == '#') continue;
      std::vector<int> gids;
      for (size_t i = 1; i < toks.size(); ++i) {
        auto it = gene_to_raw.find(toks[i]);
        if (it != gene_to_raw.end()) gids.push_back(it->second);
      }
      std::sort(gids.begin(), gids.end());
      gids.erase(std::unique(gids.begin(), gids.end()), gids.end());
      set_names.emplace_back(toks[0]);
      set_raw_genes.push_back(std::move(gids));
    }
  }

  // Compact active gene list (consecutive indices 0..G-1)
  std::vector<int> active_orig_ids;
  active_orig_ids.reserve(n_raw);
  std::vector<int> orig_to_active(n_raw, -1);
  for (int i = 0; i < n_raw; ++i) {
    if (gene_active[i]) {
      orig_to_active[i] = static_cast<int>(active_orig_ids.size());
      active_orig_ids.push_back(i);
    }
  }
  const int G = static_cast<int>(active_orig_ids.size());
  if (G < 3) throw std::runtime_error("Too few valid genes for gene-level analysis (< 3)");

  // Compact external covariates, impute missing values, truncate & standardize (in float, matching MAGMA)
  const int n_cov = static_cast<int>(cov_names.size());
  std::vector<std::vector<float>> cov_cols(n_cov);
  std::vector<double> cov_orig_sd(n_cov, 0.0);
  std::vector<int> cov_obs_genes(n_cov, 0);
  int req_obs = static_cast<int>(std::ceil(0.5 * G));

  {
    std::atomic<int> next_c{0};
    auto prep_worker = [&]() {
      std::vector<float> obs_vals;
      obs_vals.reserve(G);
      while (true) {
        int c = next_c.fetch_add(1, std::memory_order_relaxed);
        if (c >= n_cov) break;
        if (!cov_valid[c]) continue;
        auto& col = cov_cols[c];
        col.resize(G);
        int nobs = 0;
        obs_vals.clear();
        double obs_sum = 0.0;
        for (int i = 0; i < G; ++i) {
          float v = cov_raw_cols[c][active_orig_ids[i]];
          col[i] = v;
          if (!std::isnan(v)) {
            ++nobs;
            obs_sum += static_cast<double>(v);
            if (cfg.impute_type == "median") obs_vals.push_back(v);
          }
        }
        cov_obs_genes[c] = nobs;
        if (nobs < req_obs || nobs < 3) {
          cov_valid[c] = 0;
          continue;
        }
        if (nobs < G) {
          float fill_val = static_cast<float>(cfg.impute_value);
          if (cfg.impute_type == "mean") {
            fill_val = static_cast<float>(obs_sum / static_cast<double>(nobs));
          } else if (cfg.impute_type == "median") {
            std::sort(obs_vals.begin(), obs_vals.end());
            fill_val = (nobs % 2 == 0) ? 0.5f * (obs_vals[nobs / 2] + obs_vals[nobs / 2 - 1])
                                       : obs_vals[nobs / 2];
          }
          for (int i = 0; i < G; ++i) {
            if (std::isnan(col[i])) col[i] = fill_val;
          }
        }
        double dummy_mean = 0.0;
        if (!prep_vector_magma(col.data(), G, cfg.covar_trunc_sd, cfg.covar_trunc_sd,
                               false, cfg.min_var_sd, dummy_mean, cov_orig_sd[c])) {
          cov_valid[c] = 0;
        }
      }
    };
    int nt = std::min(nthreads, std::max(1, n_cov));
    if (nt <= 1) {
      prep_worker();
    } else {
      std::vector<std::thread> pool;
      for (int t = 0; t < nt; ++t) pool.emplace_back(prep_worker);
      for (auto& th : pool) th.join();
    }
  }

  // Prepare outcome ZSTAT (truncate [-3, mean+6*sd], NOT standardized!)
  std::vector<double> zstat(G);
  for (int i = 0; i < G; ++i) zstat[i] = raw.genes[active_orig_ids[i]].zstat;
  {
    double zm = 0.0, zsd = 0.0;
    if (!prep_vector_magma(zstat.data(), G, cfg.zstat_trunc_low, cfg.zstat_trunc_high,
                           true, cfg.min_var_sd, zm, zsd)) {
      throw std::runtime_error("Gene ZSTAT outcome has zero variance");
    }
  }

  // Build internal covariates (GENESIZE, GENEDENSITY, SAMPLESIZE, INVERSE_MAC + log of each)
  auto use_internal_type = [&](const std::string& code) -> bool {
    if (cfg.correct_mode == "none") return false;
    if (cfg.correct_mode == "all") return true;
    bool in_list = false;
    for (const auto& s : cfg.correct_list) {
      if (to_upper(s) == code) { in_list = true; break; }
    }
    return (cfg.correct_mode == "include") ? in_list : !in_list;
  };

  struct InternalPair {
    std::string code;
    bool avail;
    bool invert;
  };
  std::vector<InternalPair> ipairs = {
      {"NSNPS", true, false},
      {"NPARAM", true, false},
      {"NSAMP", raw.has_nsamp, false},
      {"MAC", raw.has_mac, true},
  };

  std::vector<std::vector<float>> internal_cols;
  constexpr double kInternalMinVal = 0.001;
  for (const auto& ip : ipairs) {
    if (!ip.avail || !use_internal_type(ip.code)) continue;
    std::vector<float> main_v(G), log_v(G);
    for (int i = 0; i < G; ++i) {
      const auto& ge = raw.genes[active_orig_ids[i]];
      double val = 0.0;
      if (ip.code == "NSNPS") val = ge.nsnps;
      else if (ip.code == "NPARAM") val = ge.nparam;
      else if (ip.code == "NSAMP") val = ge.nsamp;
      else if (ip.code == "MAC") val = ge.mac;
      if (val < kInternalMinVal) val = kInternalMinVal;
      if (ip.invert) val = 1.0 / val;
      main_v[i] = static_cast<float>(val);
      log_v[i] = static_cast<float>(std::log(val));
    }
    double m1 = 0.0, s1 = 0.0, m2 = 0.0, s2 = 0.0;
    bool ok1 = prep_vector_magma(main_v.data(), G, cfg.covar_trunc_sd, cfg.covar_trunc_sd,
                                 false, cfg.min_var_sd, m1, s1);
    bool ok2 = prep_vector_magma(log_v.data(), G, cfg.covar_trunc_sd, cfg.covar_trunc_sd,
                                 false, cfg.min_var_sd, m2, s2);
    if (ok1 && ok2) {
      internal_cols.push_back(std::move(main_v));
      internal_cols.push_back(std::move(log_v));
    }
  }

  // Resolve user-conditioned covariates (condition-residualize, condition-hide, condition)
  std::unordered_map<std::string, int> cov_name_to_idx;
  for (int c = 0; c < n_cov; ++c) cov_name_to_idx.emplace(cov_names[c], c);
  std::unordered_set<int> conditioned_cov_set;
  std::vector<int> cond_resid_idx, cond_keep_idx;

  for (const auto& nm : cfg.condition_resid_list) {
    auto it = cov_name_to_idx.find(nm);
    if (it != cov_name_to_idx.end() && cov_valid[it->second]) {
      cond_resid_idx.push_back(it->second);
      conditioned_cov_set.insert(it->second);
    }
  }
  for (const auto& nm : cfg.condition_hide_list) {
    auto it = cov_name_to_idx.find(nm);
    if (it != cov_name_to_idx.end() && cov_valid[it->second] && !conditioned_cov_set.count(it->second)) {
      cond_keep_idx.push_back(it->second);
      conditioned_cov_set.insert(it->second);
    }
  }
  for (const auto& nm : cfg.condition_list) {
    auto it = cov_name_to_idx.find(nm);
    if (it != cov_name_to_idx.end() && cov_valid[it->second] && !conditioned_cov_set.count(it->second)) {
      cond_keep_idx.push_back(it->second);
      conditioned_cov_set.insert(it->second);
    }
  }

  // Step 1: Build & invert block-diagonal Sigma^{-1} in parallel using LAPACK dsyevd (with zero-copy mmap --gsa-cache!)
  MappedFile gsac_map;
  std::vector<SigmaBlock> sigma_blocks;
  int eff_size = 0;
  uint64_t sigma_sig = cfg.gsa_cache_file.empty()
                           ? 0ULL
                           : compute_sigma_signature(raw.file_fingerprint, raw.genes, active_orig_ids,
                                                     cfg.gc_correction, cfg.pc_prune);
  bool gsa_cache_hit = false;
  if (!cfg.gsa_cache_file.empty()) {
    gsa_cache_hit = load_sigma_inv_cache_mmap(cfg.gsa_cache_file, sigma_sig, G, gsac_map, sigma_blocks, eff_size);
  }
  if (!gsa_cache_hit) {
    if (try_gsac_fast) {
      // Cache missed/stale after meta-only parse: load full correlations now
      raw = parse_genes_raw(cfg.gene_results_file, false);
    }
    eff_size = build_and_invert_sigma(raw.genes, active_orig_ids,
                                      cfg.gc_correction, cfg.pc_prune, nthreads, sigma_blocks);
    if (!cfg.gsa_cache_file.empty()) {
      save_sigma_inv_cache(cfg.gsa_cache_file, sigma_sig, G, sigma_blocks, eff_size);
    }
  }

  // Step 2: Residualize internal covariates (and condition-residualize if any)
  int eff_core = 1;
  {
    std::vector<const float*> prune_cols;
    for (const auto& ic : internal_cols) prune_cols.push_back(ic.data());
    for (int ci : cond_resid_idx) prune_cols.push_back(cov_cols[ci].data());

    if (cfg.residualize_core && !prune_cols.empty()) {
      int k0 = 1 + static_cast<int>(prune_cols.size());
      std::vector<double> C0(static_cast<size_t>(G) * k0, 1.0);
      for (int j = 0; j < static_cast<int>(prune_cols.size()); ++j) {
        double* dst = C0.data() + static_cast<size_t>(j + 1) * G;
        for (int i = 0; i < G; ++i) dst[i] = static_cast<double>(prune_cols[j][i]);
      }
      // P0 = Sigma^{-1} * C0 (k0 cols) and o0 = Sigma^{-1} * zstat
      std::vector<double> P0(static_cast<size_t>(G) * k0, 0.0);
      apply_sigma_inv_batch(sigma_blocks, G, k0, C0.data(), P0.data(), nthreads);
      std::vector<double> o0(G, 0.0);
      apply_sigma_inv_batch(sigma_blocks, G, 1, zstat.data(), o0.data(), nthreads);

      // XtX0 = C0^T * P0 (k0 x k0), XtZ0 = C0^T * o0 (k0)
      std::vector<double> XtX0(static_cast<size_t>(k0) * k0, 0.0);
      blas::dgemm_cm(true, false, k0, k0, G, 1.0, C0.data(), G, P0.data(), G, 0.0, XtX0.data(), k0);
      std::vector<double> XtZ0(k0, 0.0);
      blas::dgemm_cm(true, false, k0, 1, G, 1.0, C0.data(), G, o0.data(), G, 0.0, XtZ0.data(), k0);

      // Invert XtX0 with relative cutoff pc_prune_vars = 1e-5
      eff_core = blas::invert_sym_matrix_double(k0, XtX0.data(), cfg.pc_prune_vars, true);
      std::vector<double> beta0(k0, 0.0);
      blas::dgemm_cm(false, false, k0, 1, k0, 1.0, XtX0.data(), k0, XtZ0.data(), k0, 0.0, beta0.data(), k0);

      // zstat <- zstat - C0 * beta0
      for (int i = 0; i < G; ++i) {
        double fit = beta0[0];
        for (int j = 1; j < k0; ++j) fit += C0[static_cast<size_t>(j) * G + i] * beta0[j];
        zstat[i] -= fit;
      }
      // Internal & condition-resid covariates have been residualized out of zstat
      internal_cols.clear();
      cond_resid_idx.clear();
    }
  }

  // Step 3: Build remaining base core C = [1, (non-residualized internal if !resid), cond_keep]
  std::vector<const float*> core_extra;
  for (const auto& ic : internal_cols) core_extra.push_back(ic.data());
  for (int ci : cond_keep_idx) core_extra.push_back(cov_cols[ci].data());
  const int k_core = 1 + static_cast<int>(core_extra.size());

  std::vector<double> C_core(static_cast<size_t>(G) * k_core, 1.0);
  for (int j = 0; j < static_cast<int>(core_extra.size()); ++j) {
    double* dst = C_core.data() + static_cast<size_t>(j + 1) * G;
    for (int i = 0; i < G; ++i) dst[i] = static_cast<double>(core_extra[j][i]);
  }

  std::vector<double> P_core(static_cast<size_t>(G) * k_core, 0.0);
  apply_sigma_inv_batch(sigma_blocks, G, k_core, C_core.data(), P_core.data(), nthreads);
  std::vector<double> outcome(G, 0.0);
  apply_sigma_inv_batch(sigma_blocks, G, 1, zstat.data(), outcome.data(), nthreads);

  std::vector<double> A_mat(static_cast<size_t>(k_core) * k_core, 0.0);
  blas::dgemm_cm(true, false, k_core, k_core, G, 1.0, C_core.data(), G, P_core.data(), G, 0.0, A_mat.data(), k_core);
  std::vector<double> c_to(k_core, 0.0);
  blas::dgemm_cm(true, false, k_core, 1, G, 1.0, C_core.data(), G, outcome.data(), G, 0.0, c_to.data(), k_core);

  std::vector<double> A_inv = A_mat;
  int core_rank = blas::invert_sym_matrix_double(k_core, A_inv.data(), cfg.pc_prune_vars, true);
  // Note: After residualization removes internal covariates from the active design matrix,
  // MAGMA recomputes eff_core as the rank of the remaining prune-core (intercept = 1).
  eff_core = cfg.residualize_core ? 1 : core_rank;
  int extra_cond_df = static_cast<int>(cond_keep_idx.size());
  int df_full = eff_size - eff_core - extra_cond_df - 1;
  if (df_full < 5) throw std::runtime_error("Residual degrees of freedom < 5");

  // Compute SSR_base = z^T Sigma^{-1} z - (C^T o)^T A^{-1} (C^T o)
  double z_t_o = 0.0;
  for (int i = 0; i < G; ++i) z_t_o += zstat[i] * outcome[i];
  std::vector<double> beta_base(k_core, 0.0);
  blas::dgemm_cm(false, false, k_core, 1, k_core, 1.0, A_inv.data(), k_core, c_to.data(), k_core, 0.0, beta_base.data(), k_core);
  double base_quad = 0.0;
  for (int j = 0; j < k_core; ++j) base_quad += c_to[j] * beta_base[j];
  const double ssr_base = z_t_o - base_quad;

  // =========================================================================
  // Step 4: SINGLE BATCHED BLAS PASS FOR ALL TESTED COVARIATES & GENE SETS!
  // =========================================================================
  std::vector<GsaResultRow> out_rows;

  // 4A. Batched --gene-covar solve (200+ cell types in ONE DGEMM!)
  std::vector<int> test_cov_ids;
  for (int c = 0; c < n_cov; ++c) {
    if (cov_valid[c] && !conditioned_cov_set.count(c)) test_cov_ids.push_back(c);
  }
  const int M_cov = static_cast<int>(test_cov_ids.size());
  if (M_cov > 0) {
    std::vector<double> V(static_cast<size_t>(G) * M_cov);
    for (int m = 0; m < M_cov; ++m) {
      const auto& col = cov_cols[test_cov_ids[m]];
      double* dst = V.data() + static_cast<size_t>(m) * G;
      for (int i = 0; i < G; ++i) dst[i] = static_cast<double>(col[i]);
    }

    // U = Sigma^{-1} * V  (batched BLAS across all blocks!)
    std::vector<double> U(static_cast<size_t>(G) * M_cov, 0.0);
    apply_sigma_inv_batch(sigma_blocks, G, M_cov, V.data(), U.data(), nthreads);

    // B = P_core^T * V  (k_core x M_cov)
    std::vector<double> B(static_cast<size_t>(k_core) * M_cov, 0.0);
    blas::dgemm_cm(true, false, k_core, M_cov, G, 1.0, P_core.data(), G, V.data(), G, 0.0, B.data(), k_core);

    // W = A_inv * B  (k_core x M_cov)
    std::vector<double> W(static_cast<size_t>(k_core) * M_cov, 0.0);
    blas::dgemm_cm(false, false, k_core, M_cov, k_core, 1.0, A_inv.data(), k_core, B.data(), k_core, 0.0, W.data(), k_core);

    // g_vec = V^T * outcome  (M_cov)
    std::vector<double> g_vec(M_cov, 0.0);
    blas::dgemm_cm(true, false, M_cov, 1, G, 1.0, V.data(), G, outcome.data(), G, 0.0, g_vec.data(), M_cov);

    for (int m = 0; m < M_cov; ++m) {
      int cid = test_cov_ids[m];
      const double* vm = V.data() + static_cast<size_t>(m) * G;
      const double* um = U.data() + static_cast<size_t>(m) * G;
      double d_m = 0.0;
      for (int i = 0; i < G; ++i) d_m += vm[i] * um[i];

      const double* bm = B.data() + static_cast<size_t>(m) * k_core;
      const double* wm = W.data() + static_cast<size_t>(m) * k_core;
      double bw = 0.0;
      double w_cto = 0.0;
      for (int j = 0; j < k_core; ++j) {
        bw += bm[j] * wm[j];
        w_cto += wm[j] * c_to[j];
      }
      double s_m = d_m - bw;
      if (d_m <= 0.0 || s_m <= 0.0 || (s_m / d_m) < cfg.det_thresh) continue;

      double num = g_vec[m] - w_cto;
      double beta_std = num / s_m;
      double ssr_m = ssr_base - beta_std * num;
      if (ssr_m < 0.0) ssr_m = 0.0;
      double se_std = std::sqrt((ssr_m / static_cast<double>(df_full)) / s_m);
      if (se_std <= 0.0) continue;

      double tstat = beta_std / se_std;
      double pv = 1.0;
      if (cfg.direction_covar > 0) pv = stats::student_t_sf(df_full, tstat);
      else if (cfg.direction_covar < 0) pv = stats::student_t_sf(df_full, -tstat);
      else pv = 2.0 * stats::student_t_sf(df_full, std::abs(tstat));

      double osd = cov_orig_sd[cid];
      GsaResultRow row;
      row.name = cov_names[cid];
      row.type = "COVAR";
      row.ngenes = cov_obs_genes[cid];
      row.beta = (osd > 0.0) ? (beta_std / osd) : 0.0;
      row.beta_std = beta_std;
      row.se = (osd > 0.0) ? (se_std / osd) : 0.0;
      row.pval = pv;
      row.valid = true;
      out_rows.push_back(std::move(row));
    }
  }

  // 4B. Batched --set-annot solve (binary indicator matrix)
  if (has_sets && !set_names.empty()) {
    std::vector<int> valid_sets;
    std::vector<std::vector<int>> set_active_idx(set_names.size());
    for (size_t s = 0; s < set_names.size(); ++s) {
      for (int rid : set_raw_genes[s]) {
        int aid = orig_to_active[rid];
        if (aid >= 0) set_active_idx[s].push_back(aid);
      }
      int ng = static_cast<int>(set_active_idx[s].size());
      if (ng >= 2 && ng <= G - 2) valid_sets.push_back(static_cast<int>(s));
    }
    const int M_set = static_cast<int>(valid_sets.size());
    if (M_set > 0) {
      std::vector<double> V(static_cast<size_t>(G) * M_set, 0.0);
      for (int m = 0; m < M_set; ++m) {
        double* dst = V.data() + static_cast<size_t>(m) * G;
        for (int aid : set_active_idx[valid_sets[m]]) dst[aid] = 1.0;
      }
      std::vector<double> U(static_cast<size_t>(G) * M_set, 0.0);
      apply_sigma_inv_batch(sigma_blocks, G, M_set, V.data(), U.data(), nthreads);
      std::vector<double> B(static_cast<size_t>(k_core) * M_set, 0.0);
      blas::dgemm_cm(true, false, k_core, M_set, G, 1.0, P_core.data(), G, V.data(), G, 0.0, B.data(), k_core);
      std::vector<double> W(static_cast<size_t>(k_core) * M_set, 0.0);
      blas::dgemm_cm(false, false, k_core, M_set, k_core, 1.0, A_inv.data(), k_core, B.data(), k_core, 0.0, W.data(), k_core);
      std::vector<double> g_vec(M_set, 0.0);
      blas::dgemm_cm(true, false, M_set, 1, G, 1.0, V.data(), G, outcome.data(), G, 0.0, g_vec.data(), M_set);

      for (int m = 0; m < M_set; ++m) {
        int sid = valid_sets[m];
        const double* vm = V.data() + static_cast<size_t>(m) * G;
        const double* um = U.data() + static_cast<size_t>(m) * G;
        double d_m = 0.0;
        for (int i = 0; i < G; ++i) d_m += vm[i] * um[i];
        const double* bm = B.data() + static_cast<size_t>(m) * k_core;
        const double* wm = W.data() + static_cast<size_t>(m) * k_core;
        double bw = 0.0, w_cto = 0.0;
        for (int j = 0; j < k_core; ++j) {
          bw += bm[j] * wm[j];
          w_cto += wm[j] * c_to[j];
        }
        double s_m = d_m - bw;
        if (d_m <= 0.0 || s_m <= 0.0 || (s_m / d_m) < cfg.det_thresh) continue;

        double num = g_vec[m] - w_cto;
        double beta_raw = num / s_m;
        double ssr_m = std::max(0.0, ssr_base - beta_raw * num);
        double se_raw = std::sqrt((ssr_m / static_cast<double>(df_full)) / s_m);
        if (se_raw <= 0.0) continue;

        double tstat = beta_raw / se_raw;
        double pv = 1.0;
        if (cfg.direction_sets > 0) pv = stats::student_t_sf(df_full, tstat);
        else if (cfg.direction_sets < 0) pv = stats::student_t_sf(df_full, -tstat);
        else pv = 2.0 * stats::student_t_sf(df_full, std::abs(tstat));

        int ng = static_cast<int>(set_active_idx[sid].size());
        double mean_s = static_cast<double>(ng) / static_cast<double>(G);
        double sd_s = std::sqrt(static_cast<double>(ng) * (1.0 - mean_s) / static_cast<double>(G - 1));

        GsaResultRow row;
        row.name = set_names[sid];
        row.type = "SET";
        row.ngenes = ng;
        row.beta = beta_raw;
        row.beta_std = beta_raw * sd_s;
        row.se = se_raw;
        row.pval = pv;
        row.valid = true;
        out_rows.push_back(std::move(row));
      }
    }
  }

  // Write .gsa.out in exact MAGMA format
  std::string out_path = cfg.out_prefix + ".gsa.out";
  FILE* fp = std::fopen(out_path.c_str(), "wb");
  if (!fp) throw std::runtime_error("Cannot open output file: " + out_path);

  std::fprintf(fp, "# TOTAL_GENES = %d\n", G);
  std::fprintf(fp, "# CONDITIONED_INTERNAL = gene size, gene density, sample size, inverse mac\n");
  if (cfg.direction_covar > 0) std::fprintf(fp, "# DIRECTION_COVAR = one-sided, positive\n");
  else if (cfg.direction_covar < 0) std::fprintf(fp, "# DIRECTION_COVAR = one-sided, negative\n");
  else std::fprintf(fp, "# DIRECTION_COVAR = two-sided\n");

  bool need_full_name = false;
  if (cfg.abbreviate_len > 0) {
    for (const auto& r : out_rows) {
      if (static_cast<int>(r.name.size()) >= cfg.abbreviate_len) {
        need_full_name = true;
        break;
      }
    }
  }

  if (need_full_name) {
    std::fprintf(fp, "%-30s %-6s %6s %10s %10s %10s %12s %s\n",
                 "VARIABLE", "TYPE", "NGENES", "BETA", "BETA_STD", "SE", "P", "FULL_NAME");
  } else {
    std::fprintf(fp, "%-30s %-6s %6s %10s %10s %10s %12s\n",
                 "VARIABLE", "TYPE", "NGENES", "BETA", "BETA_STD", "SE", "P");
  }

  for (const auto& r : out_rows) {
    std::string disp = r.name;
    if (cfg.abbreviate_len > 0 && static_cast<int>(disp.size()) >= cfg.abbreviate_len) {
      disp = disp.substr(0, cfg.abbreviate_len - 2) + "...";
    }
    if (need_full_name) {
      std::fprintf(fp, "%-30s %-6s %6d %10.5g %10.5g %10.5g %12.5g %s\n",
                   disp.c_str(), r.type.c_str(), r.ngenes, r.beta, r.beta_std, r.se, r.pval, r.name.c_str());
    } else {
      std::fprintf(fp, "%-30s %-6s %6d %10.5g %10.5g %10.5g %12.5g\n",
                   disp.c_str(), r.type.c_str(), r.ngenes, r.beta, r.beta_std, r.se, r.pval);
    }
  }
  std::fclose(fp);

  std::cerr << "[magma-cache] GSA done: " << out_rows.size() << " variables tested across "
            << G << " genes (eff_size=" << eff_size << ", df=" << df_full << ") -> " << out_path << "\n";
}

}  // namespace mc
