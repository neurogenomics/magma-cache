#pragma once

#include <sys/stat.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <unordered_set>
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

// Ultra-fast flat open-addressed index for SNP IDs:
// - Numeric "rs<digits>" (~99.8% of human SNPs): 16-byte flat slot, SplitMix64 probe, 0 heap nodes!
// - Non-numeric IDs: compact unordered_map<string_view, uint32_t> fallback.
class FlatSnpIndex {
 public:
  static constexpr uint32_t kEmpty = 0xFFFFFFFFu;
  struct Slot {
    uint64_t key = 0;  // kNumericSnpBit | rs_num
    uint32_t val = kEmpty;
    uint32_t pad = 0;
  };

  void clear() {
    num_slots_.clear();
    mask_ = 0;
    str_map_.clear();
  }

  void reserve_numeric(size_t n_expected) {
    uint64_t cap = 64;
    while (cap < n_expected * 2ULL) cap <<= 1;
    num_slots_.assign(static_cast<size_t>(cap), {0ULL, kEmpty, 0u});
    mask_ = cap - 1;
  }

  inline void insert_if_absent(std::string_view sv, uint32_t val) {
    uint64_t num = 0;
    if (parse_rs_num(sv, num)) {
      insert_num_if_absent(num, val);
    } else {
      str_map_.emplace(sv, val);
    }
  }

  inline void insert_num_if_absent(uint64_t num, uint32_t val) {
    if (num_slots_.empty()) reserve_numeric(1024);
    uint64_t key = kNumericSnpBit | num;
    uint64_t slot = splitmix64(num) & mask_;
    while (true) {
      Slot& e = num_slots_[static_cast<size_t>(slot)];
      if (e.val == kEmpty) {
        e.key = key;
        e.val = val;
        return;
      }
      if (e.key == key) return;  // keep first occurrence
      slot = (slot + 1) & mask_;
    }
  }

  inline int64_t find_rs_num(uint64_t num) const {
    if (num_slots_.empty()) return -1;
    uint64_t key = kNumericSnpBit | num;
    uint64_t slot = splitmix64(num) & mask_;
    while (true) {
      const Slot& e = num_slots_[static_cast<size_t>(slot)];
      if (e.val == kEmpty) return -1;
      if (e.key == key) return static_cast<int64_t>(e.val);
      slot = (slot + 1) & mask_;
    }
  }

  inline int64_t find(std::string_view sv) const {
    uint64_t num = 0;
    if (parse_rs_num(sv, num)) return find_rs_num(num);
    if (str_map_.empty()) return -1;
    auto it = str_map_.find(sv);
    return (it == str_map_.end()) ? -1 : static_cast<int64_t>(it->second);
  }

 private:
  std::vector<Slot> num_slots_;
  uint64_t mask_ = 0;
  std::unordered_map<std::string_view, uint32_t> str_map_;
};

class PlinkDataset {
 public:
  void load(const std::string& prefix, int nthreads = 1) {
    prefix_ = prefix;
    load_fam(prefix + ".fam");
    load_bim(prefix + ".bim", nthreads);
    bed_.open(prefix + ".bed");
    bed_.advise_random();
    if (bed_.size() < 3) throw std::runtime_error("PLINK .bed file too small");
    const uint8_t* h = bed_.bytes();
    if (h[0] != 0x6c || h[1] != 0x1b || h[2] != 0x01) {
      throw std::runtime_error("PLINK .bed is not valid SNP-major binary format");
    }
    bytes_per_snp_ = static_cast<size_t>((n_indiv_ + 3) / 4);
    size_t expected = 3 + bytes_per_snp_ * snp_views_.size();
    if (bed_.size() != expected) {
      throw std::runtime_error("PLINK .bed size mismatch with .bim/.fam");
    }
    bim_dropped_.assign(snp_views_.size(), 0);
  }

  // Parallel mmap MAGMA-format SNP synonym loader (optional "# PREFIX = <pref>").
  // Auto-detects <bfile>.synonyms when syn_path is empty; pass "0" to disable.
  void load_synonyms(const std::string& syn_path, const std::string& dup_mode = "skip", int nthreads = 1) {
    synonyms_.clear();
    syn_index_.clear();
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

    syn_file_.open(path);
    const char* p = syn_file_.data();
    const char* end = p + syn_file_.size();

    // Parse leading header comments (including "# PREFIX = rs")
    std::string id_prefix;
    const char* body_start = p;
    while (p < end) {
      const char* nl = static_cast<const char*>(std::memchr(p, '\n', static_cast<size_t>(end - p)));
      const char* le = nl ? nl : end;
      std::string_view line(p, static_cast<size_t>(le - p));
      while (!line.empty() && (line.front() == ' ' || line.front() == '\t' || line.front() == '\r')) {
        line.remove_prefix(1);
      }
      while (!line.empty() && (line.back() == ' ' || line.back() == '\t' || line.back() == '\r')) {
        line.remove_suffix(1);
      }
      if (line.empty()) {
        p = nl ? (nl + 1) : end;
        body_start = p;
        continue;
      }
      if (line.front() == '#') {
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
        p = nl ? (nl + 1) : end;
        body_start = p;
        continue;
      }
      break;
    }

    const bool rs_prefix = (id_prefix == "rs");
    const size_t body_bytes = static_cast<size_t>(end - body_start);
    int nt = std::max(1, nthreads);
    int nchunks = (body_bytes >= 512 * 1024 && nt > 1) ? std::min(nt, 16) : 1;
    std::vector<const char*> bounds(nchunks + 1);
    bounds[0] = body_start;
    bounds[nchunks] = end;
    for (int c = 1; c < nchunks; ++c) {
      const char* guess = body_start + (body_bytes * static_cast<size_t>(c)) / static_cast<size_t>(nchunks);
      const char* nl = static_cast<const char*>(std::memchr(guess, '\n', static_cast<size_t>(end - guess)));
      bounds[c] = nl ? (nl + 1) : end;
    }

    // Transitive multi-pass parallel discovery:
    // Pass 1 discovers all lines touching .bim directly; Pass 2+ discovers any chained lines sharing
    // an alias token with previously discovered lines (handling arbitrary k-hop chains in any file order!).
    struct RawSynLine {
      uint64_t line_off;  // byte offset in syn_file_ (unique line key + deterministic file order)
      std::vector<std::string_view> raw_toks;
    };
    std::vector<RawSynLine> all_matched;
    std::unordered_set<uint64_t> seen_line_offs;

    auto make_owned = [&](std::string_view raw) -> std::string {
      if (id_prefix.empty()) return std::string(raw);
      std::string out;
      out.reserve(id_prefix.size() + raw.size());
      out.append(id_prefix);
      out.append(raw);
      return out;
    };

    auto lookup_in_index = [&](const FlatSnpIndex& idx, std::string_view raw,
                               char* stack_buf, size_t stack_sz, std::string& heap_tmp) -> int64_t {
      if (rs_prefix) {
        uint64_t num = 0;
        if (parse_bare_rs_digits(raw, num)) {
          return idx.find_rs_num(num);
        }
      }
      if (id_prefix.empty()) return idx.find(raw);
      size_t tot = id_prefix.size() + raw.size();
      if (tot <= stack_sz) {
        std::memcpy(stack_buf, id_prefix.data(), id_prefix.size());
        std::memcpy(stack_buf + id_prefix.size(), raw.data(), raw.size());
        return idx.find(std::string_view(stack_buf, tot));
      }
      heap_tmp.clear();
      heap_tmp.reserve(tot);
      heap_tmp.append(id_prefix);
      heap_tmp.append(raw);
      return idx.find(heap_tmp);
    };

    std::vector<std::string> frontier_storage;
    FlatSnpIndex frontier_index;
    std::unordered_set<std::string> visited_aliases;

    for (int pass = 0; pass < 32; ++pass) {
      const FlatSnpIndex& probe_idx = (pass == 0) ? snp_index_ : frontier_index;
      if (pass > 0 && frontier_storage.empty()) break;

      std::vector<std::vector<RawSynLine>> chunk_hits(nchunks);
      auto scan_chunk = [&](int cid) {
        const char* cp = bounds[cid];
        const char* cend = bounds[cid + 1];
        auto& hits = chunk_hits[cid];
        std::vector<std::string_view> toks;
        toks.reserve(16);
        char stack_buf[256];
        std::string heap_tmp;

        while (cp < cend) {
          const char* line_start = cp;
          const char* nl = static_cast<const char*>(std::memchr(cp, '\n', static_cast<size_t>(cend - cp)));
          const char* le = nl ? nl : cend;
          std::string_view line(cp, static_cast<size_t>(le - cp));
          cp = nl ? (nl + 1) : cend;

          while (!line.empty() && (line.front() == ' ' || line.front() == '\t' || line.front() == '\r')) {
            line.remove_prefix(1);
          }
          if (line.empty() || line.front() == '#') continue;
          if (split_ws(line, toks) < 2) continue;

          bool hit = false;
          for (size_t i = 0; i < toks.size(); ++i) {
            if (lookup_in_index(probe_idx, toks[i], stack_buf, sizeof(stack_buf), heap_tmp) >= 0) {
              hit = true;
              break;
            }
          }
          if (hit) {
            hits.push_back({static_cast<uint64_t>(line_start - body_start), toks});
          }
        }
      };

      if (nchunks == 1) {
        scan_chunk(0);
      } else {
        std::vector<std::thread> pool;
        pool.reserve(nchunks);
        for (int c = 0; c < nchunks; ++c) pool.emplace_back(scan_chunk, c);
        for (auto& th : pool) th.join();
      }

      std::vector<std::string> next_frontier;
      char stack_buf[256];
      std::string heap_tmp;
      size_t newly_added = 0;
      for (auto& ch : chunk_hits) {
        for (auto& rl : ch) {
          if (!seen_line_offs.insert(rl.line_off).second) continue;
          ++newly_added;
          for (std::string_view raw : rl.raw_toks) {
            if (lookup_in_index(snp_index_, raw, stack_buf, sizeof(stack_buf), heap_tmp) < 0) {
              std::string owned = make_owned(raw);
              if (visited_aliases.insert(owned).second) {
                next_frontier.push_back(std::move(owned));
              }
            }
          }
          all_matched.push_back(std::move(rl));
        }
      }
      if (newly_added == 0 || next_frontier.empty()) break;

      frontier_storage = std::move(next_frontier);
      frontier_index.clear();
      frontier_index.reserve_numeric(frontier_storage.size());
      for (uint32_t fi = 0; fi < static_cast<uint32_t>(frontier_storage.size()); ++fi) {
        frontier_index.insert_if_absent(std::string_view(frontier_storage[fi]), fi);
      }
    }

    // Sort all matched lines in exact original file order for 100% deterministic resolution
    std::sort(all_matched.begin(), all_matched.end(),
              [](const RawSynLine& a, const RawSynLine& b) { return a.line_off < b.line_off; });

    // Exact Union-Find equivalence components across all matched lines (handles arbitrary k-hop chains
    // and cross-line .bim conflicts identically to official MAGMA v1.10!)
    constexpr uint32_t kNoBim = 0xFFFFFFFFu;
    std::unordered_map<std::string, uint32_t> tok_to_node;
    tok_to_node.reserve(all_matched.size() * 3 + 64);
    std::vector<std::string> node_names;
    std::vector<uint32_t> node_bim;
    std::vector<uint32_t> uf_parent;
    node_names.reserve(all_matched.size() * 3 + 64);
    node_bim.reserve(all_matched.size() * 3 + 64);
    uf_parent.reserve(all_matched.size() * 3 + 64);

    auto uf_find = [&](uint32_t x) -> uint32_t {
      while (uf_parent[x] != x) {
        uf_parent[x] = uf_parent[uf_parent[x]];
        x = uf_parent[x];
      }
      return x;
    };
    auto uf_unite = [&](uint32_t a, uint32_t b) {
      a = uf_find(a);
      b = uf_find(b);
      if (a != b) {
        if (a < b) uf_parent[b] = a;
        else uf_parent[a] = b;
      }
    };
    auto get_or_add_node = [&](std::string_view raw) -> uint32_t {
      std::string owned = make_owned(raw);
      auto it = tok_to_node.find(owned);
      if (it != tok_to_node.end()) return it->second;
      uint32_t id = static_cast<uint32_t>(node_names.size());
      int64_t bidx = snp_index_.find(std::string_view(owned));
      tok_to_node.emplace(owned, id);
      node_names.push_back(std::move(owned));
      node_bim.push_back(bidx >= 0 ? static_cast<uint32_t>(bidx) : kNoBim);
      uf_parent.push_back(id);
      return id;
    };

    for (const auto& rl : all_matched) {
      uint32_t n0 = get_or_add_node(rl.raw_toks[0]);
      for (size_t i = 1; i < rl.raw_toks.size(); ++i) {
        uint32_t ni = get_or_add_node(rl.raw_toks[i]);
        uf_unite(n0, ni);
      }
    }

    // Group nodes by Union-Find component root (in deterministic first-seen order)
    struct SynComp {
      std::vector<uint32_t> bim_ids;
      std::vector<uint32_t> alias_nodes;
    };
    std::unordered_map<uint32_t, SynComp> comps;
    comps.reserve(node_names.size() / 2 + 16);
    std::vector<uint32_t> comp_order;
    for (uint32_t v = 0; v < static_cast<uint32_t>(node_names.size()); ++v) {
      uint32_t root = uf_find(v);
      auto ins = comps.emplace(root, SynComp{});
      if (ins.second) comp_order.push_back(root);
      if (node_bim[v] != kNoBim) {
        auto& bv = ins.first->second.bim_ids;
        if (std::find(bv.begin(), bv.end(), node_bim[v]) == bv.end()) bv.push_back(node_bim[v]);
      } else {
        ins.first->second.alias_nodes.push_back(v);
      }
    }

    size_t n_conflict_groups = 0;
    synonyms_.reserve(node_names.size());
    for (uint32_t root : comp_order) {
      const auto& c = comps[root];
      if (c.bim_ids.empty()) continue;
      if (c.bim_ids.size() >= 2) {
        ++n_conflict_groups;
        if (dup_mode == "error") {
          throw std::runtime_error("Synonymous SNPs detected in PLINK data (synonym-dup=error): " +
                                   std::string(snp_views_[c.bim_ids[0]]) + " & " +
                                   std::string(snp_views_[c.bim_ids[1]]));
        }
        if (dup_mode == "skip") continue;
        if (dup_mode == "drop") {
          for (uint32_t b : c.bim_ids) bim_dropped_[b] = 1;
          continue;
        }
        uint32_t target = c.bim_ids[0];
        for (uint32_t av : c.alias_nodes) {
          synonyms_.emplace_back(node_names[av], target);
        }
        if (dup_mode == "drop-dup") {
          for (size_t k = 1; k < c.bim_ids.size(); ++k) {
            bim_dropped_[c.bim_ids[k]] = 1;
            synonyms_.emplace_back(std::string(snp_views_[c.bim_ids[k]]), target);
          }
        }
        continue;
      }
      uint32_t target = c.bim_ids[0];
      for (uint32_t av : c.alias_nodes) {
        synonyms_.emplace_back(node_names[av], target);
      }
    }

    std::sort(synonyms_.begin(), synonyms_.end(),
              [](const auto& a, const auto& b) {
                return (a.second != b.second) ? (a.second < b.second) : (a.first < b.first);
              });
    if (!synonyms_.empty()) {
      syn_index_.reserve_numeric(synonyms_.size());
      for (const auto& kv : synonyms_) {
        syn_index_.insert_if_absent(std::string_view(kv.first), kv.second);
      }
    }
    std::cerr << "[magma-cache] Loaded " << synonyms_.size() << " SNP synonyms from " << path
              << (auto_detected ? " (auto-detected)" : "")
              << " [dup_mode=" << dup_mode << ", conflicts=" << n_conflict_groups << "]\n";
  }

  int n_indiv() const { return n_indiv_; }
  size_t n_snps() const { return snp_views_.size(); }
  size_t bytes_per_snp() const { return bytes_per_snp_; }
  std::string_view snp_id(size_t idx) const { return snp_views_[idx]; }
  const uint8_t* bed_row(size_t idx) const { return bed_.bytes() + 3 + idx * bytes_per_snp_; }
  bool is_bim_dropped(size_t idx) const { return idx < bim_dropped_.size() && bim_dropped_[idx] != 0; }
  const std::vector<std::pair<std::string, uint32_t>>& synonyms() const { return synonyms_; }

  inline int64_t find_snp(std::string_view rsid) const {
    int64_t idx = snp_index_.find(rsid);
    if (idx >= 0 && !is_bim_dropped(static_cast<size_t>(idx))) return idx;
    return syn_index_.find(rsid);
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

  void load_bim(const std::string& path, int nthreads) {
    bim_file_.open(path);
    const char* p0 = bim_file_.data();
    const char* end = p0 + bim_file_.size();
    const size_t total_bytes = bim_file_.size();
    int nt = std::max(1, nthreads);
    int nchunks = (total_bytes >= 512 * 1024 && nt > 1) ? std::min(nt, 16) : 1;

    std::vector<const char*> bounds(nchunks + 1);
    bounds[0] = p0;
    bounds[nchunks] = end;
    for (int c = 1; c < nchunks; ++c) {
      const char* guess = p0 + (total_bytes * static_cast<size_t>(c)) / static_cast<size_t>(nchunks);
      const char* nl = static_cast<const char*>(std::memchr(guess, '\n', static_cast<size_t>(end - guess)));
      bounds[c] = nl ? (nl + 1) : end;
    }

    struct BimTok {
      std::string_view sv;
      uint64_t rs_num;
      bool is_rs_num;
    };
    std::vector<std::vector<BimTok>> chunk_toks(nchunks);
    auto parse_chunk = [&](int cid) {
      const char* cp = bounds[cid];
      const char* cend = bounds[cid + 1];
      auto& out = chunk_toks[cid];
      out.reserve(static_cast<size_t>(cend - cp) / 28 + 64);
      while (cp < cend) {
        const char* nl = static_cast<const char*>(std::memchr(cp, '\n', static_cast<size_t>(cend - cp)));
        const char* le = nl ? nl : cend;
        const char* cur = cp;
        cp = nl ? (nl + 1) : cend;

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
        uint64_t num = 0;
        bool is_num = parse_rs_num(sv, num);
        out.push_back({sv, num, is_num});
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

    size_t total_snps = 0;
    for (const auto& ct : chunk_toks) total_snps += ct.size();
    if (total_snps == 0) throw std::runtime_error("Empty .bim file: " + path);

    snp_views_.clear();
    snp_views_.reserve(total_snps);
    snp_index_.clear();
    snp_index_.reserve_numeric(total_snps);
    uint32_t idx = 0;
    for (const auto& ct : chunk_toks) {
      for (const auto& bt : ct) {
        snp_views_.push_back(bt.sv);
        if (bt.is_rs_num) {
          snp_index_.insert_num_if_absent(bt.rs_num, idx);
        } else {
          snp_index_.insert_if_absent(bt.sv, idx);
        }
        ++idx;
      }
    }
  }

  std::string prefix_;
  int n_indiv_ = 0;
  size_t bytes_per_snp_ = 0;
  MappedFile bim_file_;
  MappedFile syn_file_;
  MappedFile bed_;
  std::vector<std::string_view> snp_views_;
  FlatSnpIndex snp_index_;
  std::vector<uint8_t> bim_dropped_;
  std::vector<std::pair<std::string, uint32_t>> synonyms_;
  FlatSnpIndex syn_index_;
};

}  // namespace mc
