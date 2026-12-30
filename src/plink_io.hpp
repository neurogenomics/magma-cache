#pragma once

#include <sys/stat.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "blas_lapack.hpp"
#include "io_utils.hpp"

namespace mc {

struct SnpQcParams {
  double max_miss_prop = 0.999;  // Disabled by default (matches MAGMA v1.10; keep SNPs with >=2 obs)
  double min_maf = 0.0;
  double max_maf = 1.0;
  int min_mac = 0;
  int max_mac = -1;  // <0 means 2*N
  double min_var = 1e-8;
};

struct SnpQcStats {
  float mean = 0.0f;
  float inv_sd = 0.0f;
  float rescale = 1.0f;   // N / (N - n_miss)
  float mac = 0.0f;
  uint32_t n_miss = 0;
  uint8_t valid = 0;
};

// 256-entry lookup tables for fast PLINK SNP-major .bed decoding:
// PLINK 2-bit codes: 00 -> 0.0, 01 -> missing (-1.0), 10 -> 1.0, 11 -> 2.0
struct BedLut {
  float val[256][4];
  uint8_t miss_mask[256];  // bit j set if sample j in byte is missing (code 01)
  uint8_t sum_nonmiss[256];
  uint8_t sumsq_nonmiss[256];
  uint8_t count_miss[256];

  BedLut() {
    static constexpr float kCode[4] = {0.0f, -1.0f, 1.0f, 2.0f};
    for (int b = 0; b < 256; ++b) {
      uint8_t mm = 0, s = 0, s2 = 0, cm = 0;
      for (int j = 0; j < 4; ++j) {
        int code = (b >> (2 * j)) & 3;
        val[b][j] = kCode[code];
        if (code == 1) {
          mm |= static_cast<uint8_t>(1u << j);
          ++cm;
        } else {
          uint8_t g = (code == 0) ? 0 : (code == 2 ? 1 : 2);
          s = static_cast<uint8_t>(s + g);
          s2 = static_cast<uint8_t>(s2 + g * g);
        }
      }
      miss_mask[b] = mm;
      sum_nonmiss[b] = s;
      sumsq_nonmiss[b] = s2;
      count_miss[b] = cm;
    }
  }
};

inline const BedLut& get_bed_lut() {
  static const BedLut lut;
  return lut;
}

// Compute QC stats for one SNP directly from its packed PLINK .bed bytes (length = ceil(N/4))
inline SnpQcStats compute_snp_qc_from_bed(const uint8_t* bed_row, int n_indiv,
                                          const SnpQcParams& qc) {
  const auto& lut = get_bed_lut();
  const int full_bytes = n_indiv / 4;
  const int rem = n_indiv & 3;

  uint32_t sum_i = 0;
  uint32_t sumsq_i = 0;
  uint32_t miss_i = 0;
  for (int b = 0; b < full_bytes; ++b) {
    uint8_t byte = bed_row[b];
    sum_i += lut.sum_nonmiss[byte];
    sumsq_i += lut.sumsq_nonmiss[byte];
    miss_i += lut.count_miss[byte];
  }
  if (rem > 0) {
    uint8_t byte = bed_row[full_bytes];
    for (int j = 0; j < rem; ++j) {
      int code = (byte >> (2 * j)) & 3;
      if (code == 1) {
        ++miss_i;
      } else {
        uint32_t g = (code == 0) ? 0 : (code == 2 ? 1 : 2);
        sum_i += g;
        sumsq_i += g * g;
      }
    }
  }

  SnpQcStats st{};
  st.n_miss = miss_i;
  int obs = n_indiv - static_cast<int>(miss_i);
  if (obs <= 1) return st;

  double max_miss = qc.max_miss_prop * static_cast<double>(n_indiv);
  if (static_cast<double>(miss_i) > max_miss) return st;

  double sum_d = static_cast<double>(sum_i);
  double sumsq_d = static_cast<double>(sumsq_i);
  long minor = static_cast<long>(std::llround(std::min(sum_d, 2.0 * obs - sum_d)));
  if (minor <= 0) return st;

  int max_mac = (qc.max_mac < 0) ? (2 * n_indiv) : qc.max_mac;
  if (minor < qc.min_mac || static_cast<double>(minor) < qc.min_maf * 2.0 * obs) return st;
  if (minor > max_mac || static_cast<double>(minor) > qc.max_maf * 2.0 * obs) return st;

  double mean = sum_d / static_cast<double>(obs);
  double var = (sumsq_d / static_cast<double>(obs) - mean * mean) *
               static_cast<double>(n_indiv) / static_cast<double>(n_indiv - 1);
  if (var <= qc.min_var) return st;

  st.mean = static_cast<float>(mean);
  st.inv_sd = static_cast<float>(1.0 / std::sqrt(var));
  st.rescale = static_cast<float>(static_cast<double>(n_indiv) / static_cast<double>(obs));
  st.mac = static_cast<float>(minor);
  st.valid = 1;
  return st;
}

// Decode one SNP's packed 2-bit PLINK .bed bytes into a normalized float column of length n_indiv.
// Missing entries are set to 0.0f.
inline void decode_normalized_snp(const uint8_t* bed_row, int n_indiv,
                                  const SnpQcStats& st, float* out_col) {
  // Precompute the 4 possible normalized values for this SNP!
  const float v0 = (0.0f - st.mean) * st.inv_sd;
  const float v1 = 0.0f;  // missing -> 0 after normalization
  const float v2 = (1.0f - st.mean) * st.inv_sd;
  const float v3 = (2.0f - st.mean) * st.inv_sd;
  const float map4[4] = {v0, v1, v2, v3};

  const int full_bytes = n_indiv / 4;
  float* dst = out_col;
  for (int b = 0; b < full_bytes; ++b) {
    uint8_t byte = bed_row[b];
    dst[0] = map4[byte & 3u];
    dst[1] = map4[(byte >> 2) & 3u];
    dst[2] = map4[(byte >> 4) & 3u];
    dst[3] = map4[(byte >> 6) & 3u];
    dst += 4;
  }
  const int rem = n_indiv & 3;
  if (rem > 0) {
    uint8_t byte = bed_row[full_bytes];
    for (int j = 0; j < rem; ++j) {
      dst[j] = map4[(byte >> (2 * j)) & 3u];
    }
  }
}

// Count samples missing in BOTH bed_row_i and bed_row_j (only called when both n_miss > 0).
inline uint32_t count_both_missing(const uint8_t* row_i, const uint8_t* row_j, int n_indiv) {
  const auto& lut = get_bed_lut();
  const int full_bytes = n_indiv / 4;
  const int rem = n_indiv & 3;
  uint32_t both = 0;
  for (int b = 0; b < full_bytes; ++b) {
    uint8_t m = lut.miss_mask[row_i[b]] & lut.miss_mask[row_j[b]];
    both += static_cast<uint32_t>(__builtin_popcount(m));
  }
  if (rem > 0) {
    uint8_t mask_rem = static_cast<uint8_t>((1u << rem) - 1u);
    uint8_t m = lut.miss_mask[row_i[full_bytes]] & lut.miss_mask[row_j[full_bytes]] & mask_rem;
    both += static_cast<uint32_t>(__builtin_popcount(m));
  }
  return both;
}

// Compute pairwise correlation matrix R (p x p col-major float) from normalized genotype matrix X (N x p)
// with exact MAGMA missingness rescaling.
inline void compute_snp_corr_matrix(int n_indiv, int p, const float* X,
                                    const uint8_t* const* bed_rows,
                                    const SnpQcStats* stats, float* R) {
  if (p <= 0) return;
  if (p == 1) {
    R[0] = 1.0f;
    return;
  }
  blas::ssyrk_ata(n_indiv, p, X, n_indiv, R, p);

  // Diagonal rescaling & exact missingness-adjusted off-diagonal rescaling
  std::vector<float> diag_sqrt(p);
  for (int i = 0; i < p; ++i) {
    float d = R[static_cast<size_t>(i) * p + i] * stats[i].rescale;
    diag_sqrt[i] = (d > 0.0f) ? std::sqrt(d) : 1.0f;
  }
  const float fN = static_cast<float>(n_indiv);
  for (int i = 0; i < p; ++i) {
    R[static_cast<size_t>(i) * p + i] = 1.0f;
    const uint32_t mi = stats[i].n_miss;
    const float ri = stats[i].rescale;
    const float sdi = diag_sqrt[i];
    for (int j = i + 1; j < p; ++j) {
      const uint32_t mj = stats[j].n_miss;
      float pair_scale;
      if (mi == 0 || mj == 0) {
        pair_scale = ri * stats[j].rescale;
      } else {
        uint32_t both = count_both_missing(bed_rows[i], bed_rows[j], n_indiv);
        pair_scale = fN / static_cast<float>(n_indiv - static_cast<int>(mi + mj - both));
      }
      float val = (R[static_cast<size_t>(i) * p + j] * pair_scale) / (sdi * diag_sqrt[j]);
      if (val > 1.0f) val = 1.0f;
      else if (val < -1.0f) val = -1.0f;
      R[static_cast<size_t>(i) * p + j] = val;
      R[static_cast<size_t>(j) * p + i] = val;
    }
  }
}

// Compute cross-correlation matrix C (m x n col-major float) between normalized genotype blocks
// X_a (N x m) and X_b (N x n) with exact MAGMA missingness rescaling.
inline void compute_cross_corr_matrix(int n_indiv, int m, int n,
                                      const float* X_a, const uint8_t* const* bed_a, const SnpQcStats* st_a,
                                      const float* X_b, const uint8_t* const* bed_b, const SnpQcStats* st_b,
                                      float* C) {
  if (m <= 0 || n <= 0) return;
  blas::sgemm_atb(m, n, n_indiv, X_a, n_indiv, X_b, n_indiv, C, m);
  const float fN = static_cast<float>(n_indiv);
  const float inv_nm1 = 1.0f / static_cast<float>(n_indiv - 1);
  for (int j = 0; j < n; ++j) {
    const uint32_t mj = st_b[j].n_miss;
    const float rj = st_b[j].rescale;
    float* col = C + static_cast<size_t>(j) * m;
    for (int i = 0; i < m; ++i) {
      const uint32_t mi = st_a[i].n_miss;
      float pair_scale;
      if (mi == 0 || mj == 0) {
        pair_scale = st_a[i].rescale * rj;
      } else {
        uint32_t both = count_both_missing(bed_a[i], bed_b[j], n_indiv);
        pair_scale = fN / static_cast<float>(n_indiv - static_cast<int>(mi + mj - both));
      }
      col[i] *= pair_scale * inv_nm1;
    }
  }
}

class PlinkDataset {
 public:
  void load(const std::string& prefix) {
    prefix_ = prefix;
    load_fam(prefix + ".fam");
    load_bim(prefix + ".bim");
    bed_.open(prefix + ".bed");
    bed_.advise_random();
    if (bed_.size() < 3) throw std::runtime_error("PLINK .bed file too small");
    const uint8_t* h = bed_.bytes();
    if (h[0] != 0x6c || h[1] != 0x1b || h[2] != 0x01) {
      throw std::runtime_error("PLINK .bed is not valid SNP-major binary format");
    }
    bytes_per_snp_ = static_cast<size_t>((n_indiv_ + 3) / 4);
    size_t expected = 3 + bytes_per_snp_ * snp_ids_.size();
    if (bed_.size() != expected) {
      throw std::runtime_error("PLINK .bed size mismatch with .bim/.fam");
    }
    bim_dropped_.assign(snp_ids_.size(), 0);
  }

  // Load MAGMA-format SNP synonym file (optional "# PREFIX = <pref>", whitespace-separated equivalence lines).
  // Auto-detects <bfile>.synonyms when syn_path is empty; pass "0" to disable.
  void load_synonyms(const std::string& syn_path, const std::string& dup_mode = "skip") {
    synonyms_.clear();
    syn_lookup_.clear();
    if (syn_path == "0" || syn_path == "none" || syn_path == "false") return;

    std::string path = syn_path;
    bool auto_detected = false;
    if (path.empty()) {
      std::string cand = prefix_ + ".synonyms";
      struct stat st {};
      if (::stat(cand.c_str(), &st) == 0 && S_ISREG(st.st_mode)) {
        path = cand;
        auto_detected = true;
      } else {
        return;
      }
    }

    MappedFile sf(path);
    const char* p = sf.data();
    const char* end = p + sf.size();

    std::string id_prefix;
    constexpr uint32_t kConflictBim = 0xFFFFFFFFu;
    std::unordered_map<std::string, uint32_t> syn_map;
    syn_map.reserve(std::min<size_t>(sf.size() / 24 + 1024, 8000000));
    std::vector<uint8_t> bim_conflict(snp_ids_.size(), 0);

    std::vector<std::string_view> toks;
    toks.reserve(16);
    std::vector<uint32_t> in_bim;
    std::vector<std::string> other_ids;
    std::vector<std::string> dropped_bim_ids;
    char stack_buf[256];

    auto make_full = [&](std::string_view raw, std::string& heap_tmp) -> std::string_view {
      if (id_prefix.empty()) return raw;
      size_t tot = id_prefix.size() + raw.size();
      if (tot <= sizeof(stack_buf)) {
        std::memcpy(stack_buf, id_prefix.data(), id_prefix.size());
        std::memcpy(stack_buf + id_prefix.size(), raw.data(), raw.size());
        return std::string_view(stack_buf, tot);
      }
      heap_tmp.clear();
      heap_tmp.reserve(tot);
      heap_tmp.append(id_prefix);
      heap_tmp.append(raw);
      return std::string_view(heap_tmp);
    };

    std::string heap_tmp;
    size_t n_conflict_groups = 0;

    while (p < end) {
      const char* nl = static_cast<const char*>(std::memchr(p, '\n', static_cast<size_t>(end - p)));
      const char* le = nl ? nl : end;
      std::string_view line(p, static_cast<size_t>(le - p));
      p = nl ? (nl + 1) : end;

      while (!line.empty() && (line.front() == ' ' || line.front() == '\t' || line.front() == '\r')) {
        line.remove_prefix(1);
      }
      while (!line.empty() && (line.back() == ' ' || line.back() == '\t' || line.back() == '\r')) {
        line.remove_suffix(1);
      }
      if (line.empty()) continue;

      if (line.front() == '#') {
        // Parse optional "# PREFIX = rs"
        std::string_view body = line.substr(1);
        size_t eq = body.find('=');
        if (eq != std::string_view::npos) {
          std::string_view key = body.substr(0, eq);
          std::string_view val = body.substr(eq + 1);
          while (!key.empty() && (key.front() == ' ' || key.front() == '\t')) key.remove_prefix(1);
          while (!key.empty() && (key.back() == ' ' || key.back() == '\t')) key.remove_suffix(1);
          while (!val.empty() && (val.front() == ' ' || val.front() == '\t')) val.remove_prefix(1);
          while (!val.empty() && (val.back() == ' ' || val.back() == '\t')) val.remove_suffix(1);
          if (to_upper(key) == "PREFIX") {
            id_prefix = std::string(val);
          }
        }
        continue;
      }

      if (split_ws(line, toks) < 2) continue;

      in_bim.clear();
      // Fast first scan: check if ANY token matches .bim (zero heap allocs for non-matching lines!)
      for (size_t i = 0; i < toks.size(); ++i) {
        std::string_view full = make_full(toks[i], heap_tmp);
        auto it = snp_map_.find(full);
        if (it != snp_map_.end()) {
          uint32_t bidx = it->second;
          if (std::find(in_bim.begin(), in_bim.end(), bidx) == in_bim.end()) {
            in_bim.push_back(bidx);
          }
        }
      }
      if (in_bim.empty()) continue;

      // Collect non-.bim tokens on this line
      other_ids.clear();
      for (size_t i = 0; i < toks.size(); ++i) {
        std::string_view full = make_full(toks[i], heap_tmp);
        if (snp_map_.find(full) == snp_map_.end()) {
          other_ids.emplace_back(full);
        }
      }

      if (in_bim.size() >= 2) {
        ++n_conflict_groups;
        if (dup_mode == "error") {
          throw std::runtime_error("Synonymous SNPs detected in PLINK data (synonym-dup=error): " +
                                   snp_ids_[in_bim[0]] + " & " + snp_ids_[in_bim[1]]);
        }
        if (dup_mode == "skip") {
          for (uint32_t b : in_bim) bim_conflict[b] = 1;
          continue;
        }
        if (dup_mode == "drop") {
          for (uint32_t b : in_bim) {
            bim_conflict[b] = 1;
            bim_dropped_[b] = 1;
          }
          continue;
        }
        // skip-dup or drop-dup: map to first .bim SNP on the line
        uint32_t target = in_bim[0];
        for (const std::string& oid : other_ids) {
          auto ins = syn_map.emplace(oid, target);
          if (!ins.second && ins.first->second != target) {
            ins.first->second = kConflictBim;
          }
        }
        if (dup_mode == "drop-dup") {
          for (size_t k = 1; k < in_bim.size(); ++k) {
            bim_dropped_[in_bim[k]] = 1;
            syn_map[snp_ids_[in_bim[k]]] = target;
          }
        }
        continue;
      }

      // Clean line: exactly 1 token in .bim
      uint32_t target = in_bim[0];
      for (const std::string& oid : other_ids) {
        auto ins = syn_map.emplace(oid, target);
        if (!ins.second && ins.first->second != target) {
          uint32_t prev = ins.first->second;
          ++n_conflict_groups;
          if (dup_mode == "error") {
            throw std::runtime_error("Cross-line synonym conflict for " + oid);
          }
          ins.first->second = kConflictBim;
          if (dup_mode == "skip" || dup_mode == "drop") {
            if (prev != kConflictBim) {
              bim_conflict[prev] = 1;
              if (dup_mode == "drop") bim_dropped_[prev] = 1;
            }
            bim_conflict[target] = 1;
            if (dup_mode == "drop") bim_dropped_[target] = 1;
          }
        }
      }
    }

    synonyms_.reserve(syn_map.size());
    syn_lookup_.reserve(syn_map.size());
    for (auto& kv : syn_map) {
      uint32_t bidx = kv.second;
      if (bidx == kConflictBim) continue;
      if (bim_conflict[bidx] || bim_dropped_[bidx]) continue;
      synonyms_.emplace_back(kv.first, bidx);
    }
    // Sort deterministically by (bim_idx, syn_name)
    std::sort(synonyms_.begin(), synonyms_.end(),
              [](const auto& a, const auto& b) {
                return (a.second != b.second) ? (a.second < b.second) : (a.first < b.first);
              });
    for (const auto& kv : synonyms_) {
      syn_lookup_.emplace(std::string_view(kv.first), kv.second);
    }
    std::cerr << "[magma-cache] Loaded " << synonyms_.size() << " SNP synonyms from " << path
              << (auto_detected ? " (auto-detected)" : "")
              << " [dup_mode=" << dup_mode << ", conflicts=" << n_conflict_groups << "]\n";
  }

  int n_indiv() const { return n_indiv_; }
  size_t n_snps() const { return snp_ids_.size(); }
  size_t bytes_per_snp() const { return bytes_per_snp_; }
  const std::string& snp_id(size_t idx) const { return snp_ids_[idx]; }
  const uint8_t* bed_row(size_t idx) const { return bed_.bytes() + 3 + idx * bytes_per_snp_; }
  bool is_bim_dropped(size_t idx) const { return idx < bim_dropped_.size() && bim_dropped_[idx] != 0; }
  const std::vector<std::pair<std::string, uint32_t>>& synonyms() const { return synonyms_; }

  int64_t find_snp(std::string_view rsid) const {
    auto it = snp_map_.find(rsid);
    if (it != snp_map_.end() && !is_bim_dropped(it->second)) {
      return static_cast<int64_t>(it->second);
    }
    auto sit = syn_lookup_.find(rsid);
    return (sit == syn_lookup_.end()) ? -1 : static_cast<int64_t>(sit->second);
  }

 private:
  void load_fam(const std::string& path) {
    MappedFile f(path);
    const char* p = f.data();
    const char* end = p + f.size();
    int cnt = 0;
    while (p < end) {
      const char* nl = static_cast<const char*>(std::memchr(p, '\n', static_cast<size_t>(end - p)));
      const char* le = nl ? nl : end;
      while (p < le && (*p == ' ' || *p == '\t' || *p == '\r')) ++p;
      if (p < le) ++cnt;
      p = nl ? (nl + 1) : end;
    }
    if (cnt <= 0) throw std::runtime_error("Empty .fam file: " + path);
    n_indiv_ = cnt;
  }

  void load_bim(const std::string& path) {
    bim_file_.open(path);
    const char* p = bim_file_.data();
    const char* end = p + bim_file_.size();
    // Estimate number of lines
    size_t est = std::max<size_t>(1024, bim_file_.size() / 28);
    snp_ids_.reserve(est);
    snp_map_.reserve(est);
    while (p < end) {
      const char* nl = static_cast<const char*>(std::memchr(p, '\n', static_cast<size_t>(end - p)));
      const char* le = nl ? nl : end;
      const char* cur = p;
      p = nl ? (nl + 1) : end;

      while (cur < le && (*cur == ' ' || *cur == '\t' || *cur == '\r')) ++cur;
      if (cur >= le) continue;
      // col 0: chr
      while (cur < le && *cur != ' ' && *cur != '\t' && *cur != '\r') ++cur;
      while (cur < le && (*cur == ' ' || *cur == '\t' || *cur == '\r')) ++cur;
      // col 1: rsid
      const char* r0 = cur;
      while (cur < le && *cur != ' ' && *cur != '\t' && *cur != '\r') ++cur;
      if (cur <= r0) continue;
      std::string_view sv(r0, static_cast<size_t>(cur - r0));
      uint32_t idx = static_cast<uint32_t>(snp_ids_.size());
      snp_ids_.emplace_back(sv);
      // Keep first occurrence (matching MAGMA)
      snp_map_.emplace(sv, idx);
    }
    if (snp_ids_.empty()) throw std::runtime_error("Empty .bim file: " + path);
  }

  std::string prefix_;
  int n_indiv_ = 0;
  size_t bytes_per_snp_ = 0;
  MappedFile bim_file_;
  MappedFile bed_;
  std::vector<std::string> snp_ids_;
  std::unordered_map<std::string_view, uint32_t> snp_map_;
  std::vector<uint8_t> bim_dropped_;
  std::vector<std::pair<std::string, uint32_t>> synonyms_;
  std::unordered_map<std::string_view, uint32_t> syn_lookup_;
};

}  // namespace mc
