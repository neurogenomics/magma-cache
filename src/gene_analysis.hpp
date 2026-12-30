#pragma once

#include <algorithm>
#include <atomic>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <vector>

#include "blas_lapack.hpp"
#include "io_utils.hpp"
#include "ld_cache.hpp"
#include "math_stats.hpp"

namespace mc {

struct GeneAnalysisConfig {
  std::string ld_cache_path;     // Warm path: mmap .mldc cache
  std::string bfile_prefix;      // Cold path (optional): build in-memory/temp or direct PLINK
  std::string gene_annot_file;   // Optional with --ld-cache; required with --bfile
  std::string pval_file;
  std::string out_prefix = "magma";

  // --pval modifiers
  int fixed_n = 0;
  std::string col_snp;           // default "SNP" or col 1
  std::string col_p;             // default "P" or col 2
  std::string col_n;             // ncol=...
  std::string duplicate_mode = "drop";  // drop | first | last | error
  int min_sample_size = 50;

  // Model options
  bool genes_only = false;       // skip .genes.raw gene-gene correlations
  bool exact_imhof = false;      // high-accuracy panelled GK-61+CVZ Imhof mode
  double imhof_pval_cutoff = 1e-25;
  int threads = 0;               // 0 = hardware_concurrency
};

// Parse GWAS .pval file in parallel directly into flat arrays indexed by cache unique_snp_idx [0, n_unique).
// Preserves exact deterministic duplicate handling (drop | first | last | error).
inline size_t load_pval_into_cache(const GeneAnalysisConfig& cfg, const LdCacheReader& cache,
                                   std::vector<double>& snp_pval, std::vector<int>& snp_n,
                                   int nthreads = 1) {
  const size_t M = static_cast<size_t>(cache.n_unique_snps());
  snp_pval.assign(M, -1.0);
  bool use_ncol = !cfg.col_n.empty();
  if (use_ncol) snp_n.assign(M, 0);
  else snp_n.clear();

  MappedFile f(cfg.pval_file);
  const char* p = f.data();
  const char* end = p + f.size();

  // Read first non-empty line to detect header / columns
  std::vector<std::string_view> header_toks;
  const char* data_start = p;
  bool has_header = false;
  int idx_snp = 0, idx_p = 1, idx_n = -1;

  while (p < end) {
    const char* nl = static_cast<const char*>(std::memchr(p, '\n', static_cast<size_t>(end - p)));
    const char* le = nl ? nl : end;
    std::string_view line(p, static_cast<size_t>(le - p));
    p = nl ? (nl + 1) : end;
    if (split_ws(line, header_toks) == 0) continue;
    if (header_toks[0].size() > 0 && header_toks[0][0] == '#') continue;

    // Detect if header: check if column 1 (or specified p col) is non-numeric
    double test_val = 0.0;
    if (header_toks.size() >= 2 && !parse_double_fast(header_toks[1], test_val)) {
      has_header = true;
      data_start = p;
    } else {
      has_header = false;
      data_start = line.data();
    }
    break;
  }

  auto resolve_col = [&](const std::string& spec, const std::string& def_name, int def_idx) -> int {
    std::string target = spec.empty() ? (has_header ? def_name : std::to_string(def_idx + 1)) : spec;
    // Try 1-based integer index first
    uint64_t icol = 0;
    if (parse_u64(target, icol) && icol >= 1 && icol <= header_toks.size()) {
      return static_cast<int>(icol - 1);
    }
    if (has_header) {
      std::string up = to_upper(target);
      for (size_t i = 0; i < header_toks.size(); ++i) {
        if (to_upper(header_toks[i]) == up) return static_cast<int>(i);
      }
    }
    throw std::runtime_error("Cannot find column '" + target + "' in p-value file: " + cfg.pval_file);
  };

  idx_snp = resolve_col(cfg.col_snp, "SNP", 0);
  idx_p = resolve_col(cfg.col_p, "P", 1);
  if (use_ncol) idx_n = resolve_col(cfg.col_n, "N", 2);
  int max_col = std::max(idx_snp, std::max(idx_p, idx_n));

  enum DupMode { kDrop, kFirst, kLast, kError };
  DupMode dmode = kDrop;
  if (cfg.duplicate_mode == "first") dmode = kFirst;
  else if (cfg.duplicate_mode == "last") dmode = kLast;
  else if (cfg.duplicate_mode == "error") dmode = kError;

  struct ParsedRow {
    uint32_t uid;
    int32_t nv;
    double pv;  // <0 means bad/NA/dropped
  };

  const size_t data_bytes = static_cast<size_t>(end - data_start);
  int nchunks = (data_bytes >= 512 * 1024 && nthreads > 1) ? std::min(nthreads, 16) : 1;
  std::vector<const char*> bounds(nchunks + 1);
  bounds[0] = data_start;
  bounds[nchunks] = end;
  for (int c = 1; c < nchunks; ++c) {
    const char* guess = data_start + (data_bytes * static_cast<size_t>(c)) / static_cast<size_t>(nchunks);
    const char* nl = static_cast<const char*>(std::memchr(guess, '\n', static_cast<size_t>(end - guess)));
    bounds[c] = nl ? (nl + 1) : end;
  }

  std::vector<std::vector<ParsedRow>> chunk_rows(nchunks);
  std::vector<size_t> chunk_lines(nchunks, 0);

  auto parse_chunk = [&](int cid) {
    const char* cp = bounds[cid];
    const char* cend = bounds[cid + 1];
    if (cp >= cend) return;
    auto& out = chunk_rows[cid];
    out.reserve((static_cast<size_t>(cend - cp) / 36) + 64);
    std::vector<std::string_view> toks;
    toks.reserve(header_toks.size() + 4);
    size_t lcnt = 0;

    constexpr double kPvalMin = 1e-50;
    constexpr double kPvalMax = 1.0 - 1e-5;

    while (cp < cend) {
      const char* nl = static_cast<const char*>(std::memchr(cp, '\n', static_cast<size_t>(cend - cp)));
      const char* le = nl ? nl : cend;
      const char* cur = cp;
      cp = nl ? (nl + 1) : cend;

      toks.clear();
      while (cur < le && static_cast<int>(toks.size()) <= max_col) {
        while (cur < le && (*cur == ' ' || *cur == '\t' || *cur == '\r')) ++cur;
        if (cur >= le) break;
        const char* t0 = cur;
        while (cur < le && *cur != ' ' && *cur != '\t' && *cur != '\r') ++cur;
        toks.emplace_back(t0, static_cast<size_t>(cur - t0));
      }
      if (static_cast<int>(toks.size()) <= max_col) continue;
      ++lcnt;

      int32_t uid = cache.find_snp(toks[idx_snp]);
      if (uid < 0) continue;

      std::string_view pstr = toks[idx_p];
      double pv = -2.0;
      int32_t nv_i = 0;
      if (!(pstr == "NA" || pstr == "NaN" || pstr == ".")) {
        double tmp_p = -1.0;
        if (parse_double_fast(pstr, tmp_p) && std::isfinite(tmp_p) && tmp_p >= 0.0 && tmp_p <= 1.0) {
          if (tmp_p < kPvalMin) tmp_p = kPvalMin;
          else if (tmp_p > kPvalMax) tmp_p = kPvalMax;
          if (use_ncol) {
            double nv = 0.0;
            if (parse_double_fast(toks[idx_n], nv) && std::isfinite(nv) &&
                static_cast<int>(std::llround(nv)) >= cfg.min_sample_size) {
              pv = tmp_p;
              nv_i = static_cast<int32_t>(std::llround(nv));
            }
          } else {
            pv = tmp_p;
          }
        }
      }
      out.push_back({static_cast<uint32_t>(uid), nv_i, pv});
    }
    chunk_lines[cid] = lcnt;
  };

  if (nchunks == 1) {
    parse_chunk(0);
  } else {
    std::vector<std::thread> pool;
    pool.reserve(nchunks);
    for (int c = 0; c < nchunks; ++c) pool.emplace_back(parse_chunk, c);
    for (auto& th : pool) th.join();
  }

  size_t lines_read = 0;
  for (int c = 0; c < nchunks; ++c) {
    lines_read += chunk_lines[c];
    for (const auto& r : chunk_rows[c]) {
      if (snp_pval[r.uid] != -1.0) {
        if (dmode == kError) {
          throw std::runtime_error("Duplicate SNP in p-value file: " + std::string(cache.snp_name(r.uid)));
        }
        if (dmode == kFirst) continue;
        if (dmode == kDrop) {
          snp_pval[r.uid] = -2.0;
          continue;
        }
      }
      snp_pval[r.uid] = r.pv;
      if (use_ncol && r.pv >= 0.0) snp_n[r.uid] = r.nv;
    }
  }

  size_t matched = 0;
  for (size_t i = 0; i < M; ++i) {
    if (snp_pval[i] >= 0.0) ++matched;
    else snp_pval[i] = -1.0;
  }
  std::cerr << "[magma-cache] Matched " << matched << " GWAS SNPs from " << lines_read
            << " lines against " << M << " cached reference SNPs\n";
  return matched;
}

struct GeneResult {
  uint32_t cache_gene_idx = 0;
  bool valid = false;
  bool full_overlap = false;
  int nsnps = 0;
  int nparam = 0;
  int nsamp = 0;
  double mean_mac = 0.0;
  double pval = -1.0;
  double zstat = 0.0;

  // Kept only for partial-overlap genes (needed for gene-gene correlations)
  std::vector<uint32_t> active_snps;
  std::vector<std::pair<int, int>> active_blocks;
  std::vector<double> active_block_sds;
  double gene_sd = 0.0;

  // Gene-gene correlation row (with earlier valid genes in sliding 5Mb window)
  std::vector<double> corr_row;
};

// Run warm cached SNP-wise Mean (Imhof) gene analysis + banded gene-gene correlations
inline void run_gene_analysis_cached(const GeneAnalysisConfig& cfg) {
  int nthreads = cfg.threads > 0 ? cfg.threads : static_cast<int>(std::thread::hardware_concurrency());
  if (nthreads < 1) nthreads = 1;

  auto t0 = std::chrono::steady_clock::now();
  LdCacheReader cache;
  cache.open(cfg.ld_cache_path);
  const int n_indiv = cache.n_indiv();
  const size_t bps = cache.bytes_per_snp();
  const int block_sz = cache.block_size();
  const uint64_t n_genes = cache.n_genes();
  const bool use_ncol = !cfg.col_n.empty();

  std::vector<double> snp_pval;
  std::vector<int> snp_n;
  size_t n_matched = load_pval_into_cache(cfg, cache, snp_pval, snp_n, nthreads);
  if (n_matched == 0) throw std::runtime_error("No valid GWAS SNPs matched LD cache");
  auto t_pval = std::chrono::steady_clock::now();

  // Optional gene-annot subset filter if user passed --gene-annot alongside --ld-cache
  std::unordered_map<std::string, std::vector<uint32_t>> custom_annot;
  bool has_custom_annot = !cfg.gene_annot_file.empty();
  if (has_custom_annot) {
    MappedFile af(cfg.gene_annot_file);
    const char* p = af.data();
    const char* end = p + af.size();
    std::vector<std::string_view> toks;
    toks.reserve(512);
    while (p < end) {
      const char* nl = static_cast<const char*>(std::memchr(p, '\n', static_cast<size_t>(end - p)));
      const char* le = nl ? nl : end;
      std::string_view line(p, static_cast<size_t>(le - p));
      p = nl ? (nl + 1) : end;
      while (!line.empty() && (line.front() == ' ' || line.front() == '\t')) line.remove_prefix(1);
      if (line.empty() || line.front() == '#') continue;
      if (split_ws(line, toks) < 3) continue;
      std::vector<uint32_t> sids;
      sids.reserve(toks.size() - 2);
      for (size_t i = 2; i < toks.size(); ++i) {
        int32_t uid = cache.find_snp(toks[i]);
        if (uid >= 0 && snp_pval[uid] >= 0.0) sids.push_back(static_cast<uint32_t>(uid));
      }
      if (!sids.empty()) {
        std::sort(sids.begin(), sids.end());
        sids.erase(std::unique(sids.begin(), sids.end()), sids.end());
        custom_annot.emplace(std::string(toks[0]), std::move(sids));
      }
    }
  }

  std::vector<GeneResult> results(n_genes);
  std::atomic<uint64_t> n_fast_full{0}, n_fast_slice{0}, n_fast_bed{0};

  // Stage 1: Parallel per-gene SNP-wise Mean Imhof test (LPT descending n_snps order -> no tail stragglers!)
  {
    std::vector<uint32_t> gene_order(n_genes);
    for (uint64_t i = 0; i < n_genes; ++i) gene_order[i] = static_cast<uint32_t>(i);
    if (nthreads > 1 && n_genes > 32) {
      std::sort(gene_order.begin(), gene_order.end(), [&](uint32_t a, uint32_t b) {
        return cache.gene(a).n_snps > cache.gene(b).n_snps;
      });
    }
    std::atomic<uint64_t> next_idx{0};
    auto worker = [&]() {
      blas::FloatEigenWorkspace eig_ws;
      std::vector<uint32_t> local_pos;  // indices in [0, p_ref) for partial overlap
      std::vector<uint32_t> active_uids;
      std::vector<double> block_pvals;
      std::vector<float> R_blk, X_blk, Xa, Xb, C_buf;
      std::vector<const uint8_t*> bed_ptrs, ba_ptrs, bb_ptrs;
      std::vector<SnpQcStats> st_vec, st_a, st_b;
      std::vector<double> lam_buf;

      while (true) {
        uint64_t idx = next_idx.fetch_add(1, std::memory_order_relaxed);
        if (idx >= n_genes) break;
        uint64_t gi = gene_order[idx];

        const CachedGene& cg = cache.gene(gi);
        GeneResult& res = results[gi];
        res.cache_gene_idx = static_cast<uint32_t>(gi);

        const uint32_t* ref_snps = cache.gene_snps(gi);
        const int p_ref = static_cast<int>(cg.n_snps);
        if (p_ref == 0) continue;

        local_pos.clear();
        active_uids.clear();

        if (!has_custom_annot) {
          for (int k = 0; k < p_ref; ++k) {
            uint32_t uid = ref_snps[k];
            if (snp_pval[uid] >= 0.0) {
              local_pos.push_back(static_cast<uint32_t>(k));
              active_uids.push_back(uid);
            }
          }
        } else {
          auto it = custom_annot.find(std::string(cache.gene_name(gi)));
          if (it == custom_annot.end()) continue;
          const auto& cs = it->second;
          // Intersect ref_snps with cs (note: ref_snps is sorted by bim_idx, which equals uid order!)
          // Wait: kept_bim was sorted ascending so uid is strictly increasing with bim_idx!
          size_t ci = 0;
          for (int k = 0; k < p_ref && ci < cs.size(); ++k) {
            uint32_t uid = ref_snps[k];
            while (ci < cs.size() && cs[ci] < uid) ++ci;
            if (ci < cs.size() && cs[ci] == uid) {
              local_pos.push_back(static_cast<uint32_t>(k));
              active_uids.push_back(uid);
              ++ci;
            }
          }
        }

        const int p_obs = static_cast<int>(active_uids.size());
        if (p_obs == 0) continue;

        // Compute N and mean MAC for active SNPs
        res.nsnps = p_obs;
        if (use_ncol) {
          double sum_n = 0.0;
          for (uint32_t uid : active_uids) sum_n += static_cast<double>(snp_n[uid]);
          res.nsamp = static_cast<int>(std::llround(sum_n / static_cast<double>(p_obs)));
        } else {
          res.nsamp = (cfg.fixed_n > 0) ? cfg.fixed_n : n_indiv;
        }

        // =====================================================================
        // FAST PATH A: 100% SNP overlap -> O(p) stat + cached eigenvalues Imhof!
        // =====================================================================
        if (p_obs == p_ref && cg.valid) {
          n_fast_full.fetch_add(1, std::memory_order_relaxed);
          res.full_overlap = true;
          res.nparam = static_cast<int>(cg.full_nparam);
          res.mean_mac = cg.full_mean_mac;
          res.gene_sd = cg.full_gene_sd;

          const CachedBlock* cblocks = cache.gene_blocks(gi);
          const int nb = static_cast<int>(cg.n_blocks);
          block_pvals.resize(nb);

          for (int b = 0; b < nb; ++b) {
            const CachedBlock& cb = cblocks[b];
            double stat_b = 0.0;
            for (uint32_t k = 0; k < cb.snp_count; ++k) {
              uint32_t uid = ref_snps[cb.snp_local_offset + k];
              stat_b += stats::chi2_df1_isf(snp_pval[uid]);
            }
            if (cb.snp_count == 1) {
              block_pvals[b] = stats::chi2_sf(1.0, stat_b);
            } else {
              block_pvals[b] = stats::imhof_pvalue(cache.block_eigenvalues(cb),
                                                   static_cast<int>(cb.ncomp), stat_b,
                                                   cfg.imhof_pval_cutoff, cfg.exact_imhof);
            }
          }

          if (nb == 1) {
            res.pval = block_pvals[0];
          } else {
            res.pval = stats::brown_df2_aggregate(block_pvals.data(), cache.gene_block_corrs(gi), nb);
          }
          res.zstat = stats::normal_isf(res.pval);
          res.valid = true;
          continue;
        }

        // =====================================================================
        // PARTIAL OVERLAP: Fast Path B (slice cached R_g) or Path C (cached 2-bit bed)
        // =====================================================================
        double mac_sum = 0.0;
        const SnpQcStats* qc_all = cache.snp_qc_stats();
        for (uint32_t uid : active_uids) mac_sum += static_cast<double>(qc_all[uid].mac);
        res.mean_mac = mac_sum / static_cast<double>(p_obs);
        res.active_snps = active_uids;
        res.active_blocks = partition_gene_blocks(p_obs, block_sz);
        const int nb = static_cast<int>(res.active_blocks.size());
        res.active_block_sds.resize(nb, 0.0);

        const float* r_tri = cache.gene_r_tri(gi);
        if (r_tri != nullptr) {
          n_fast_slice.fetch_add(1, std::memory_order_relaxed);
        } else {
          n_fast_bed.fetch_add(1, std::memory_order_relaxed);
        }

        block_pvals.resize(nb);
        std::vector<int> blk_nparams(nb, 0);
        bool ok = true;

        for (int b = 0; b < nb; ++b) {
          int boff = res.active_blocks[b].first;
          int bsz = res.active_blocks[b].second;
          double stat_b = 0.0;
          for (int k = 0; k < bsz; ++k) {
            stat_b += stats::chi2_df1_isf(snp_pval[active_uids[boff + k]]);
          }

          if (bsz == 1) {
            blk_nparams[b] = 1;
            res.active_block_sds[b] = 1.0;
            block_pvals[b] = stats::chi2_sf(1.0, stat_b);
            continue;
          }

          R_blk.resize(static_cast<size_t>(bsz) * bsz);
          if (r_tri != nullptr) {
            // FAST PATH B: Slice directly from mmap'd upper-triangle R_g in O(bsz^2)!
            for (int c = 0; c < bsz; ++c) {
              int ic = static_cast<int>(local_pos[boff + c]);
              R_blk[static_cast<size_t>(c) * bsz + c] = 1.0f;
              for (int r = c + 1; r < bsz; ++r) {
                int ir = static_cast<int>(local_pos[boff + r]);
                float val = LdCacheReader::get_tri(r_tri, p_ref, ic, ir);
                R_blk[static_cast<size_t>(c) * bsz + r] = val;
                R_blk[static_cast<size_t>(r) * bsz + c] = val;
              }
            }
          } else {
            // FAST PATH C: Decode active SNPs from mmap'd packed bed + BLAS ssyrk
            X_blk.resize(static_cast<size_t>(n_indiv) * bsz);
            bed_ptrs.resize(bsz);
            st_vec.resize(bsz);
            for (int k = 0; k < bsz; ++k) {
              uint32_t uid = active_uids[boff + k];
              bed_ptrs[k] = cache.snp_bed_row(uid);
              st_vec[k] = qc_all[uid];
              decode_normalized_snp(bed_ptrs[k], n_indiv, st_vec[k], X_blk.data() + static_cast<size_t>(k) * n_indiv);
            }
            compute_snp_corr_matrix(n_indiv, bsz, X_blk.data(), bed_ptrs.data(), st_vec.data(), R_blk.data());
          }

          double bvar = 0.0;
          analyze_corr_block(bsz, R_blk.data(), eig_ws, lam_buf, blk_nparams[b], bvar);
          if (lam_buf.empty() || bvar <= 0.0) {
            ok = false;
            break;
          }
          res.active_block_sds[b] = std::sqrt(bvar);
          block_pvals[b] = stats::imhof_pvalue(lam_buf.data(), static_cast<int>(lam_buf.size()),
                                               stat_b, cfg.imhof_pval_cutoff, cfg.exact_imhof);
        }

        if (!ok) continue;

        if (nb == 1) {
          res.nparam = blk_nparams[0];
          res.gene_sd = res.active_block_sds[0];
          res.pval = block_pvals[0];
        } else {
          std::vector<double> bcor(static_cast<size_t>(nb) * nb, 0.0);
          double sum_corr = 0.0;
          for (int b = 0; b < nb; ++b) {
            bcor[b * nb + b] = 1.0;
            sum_corr += 1.0;
          }
          for (int b1 = 0; b1 < nb; ++b1) {
            for (int b2 = b1 + 1; b2 < nb; ++b2) {
              double bcov = 0.0;
              if (r_tri != nullptr) {
                // Exact subsampled cross-cov directly from cached R_g!
                int tot1 = res.active_blocks[b1].second;
                int tot2 = res.active_blocks[b2].second;
                int step1 = corr_step_size(tot1);
                int step2 = corr_step_size(tot2);
                int off1 = (step1 > 1) ? ((tot1 - 1) % step1) : 0;
                int m1 = (tot1 - off1 + step1 - 1) / step1;
                int m2 = (tot2 + step2 - 1) / step2;
                double ssq = 0.0;
                for (int i1 = 0; i1 < m1; ++i1) {
                  int ref1 = static_cast<int>(local_pos[res.active_blocks[b1].first + off1 + i1 * step1]);
                  for (int i2 = 0; i2 < m2; ++i2) {
                    int ref2 = static_cast<int>(local_pos[res.active_blocks[b2].first + i2 * step2]);
                    double rv = static_cast<double>(LdCacheReader::get_tri(r_tri, p_ref, ref1, ref2));
                    ssq += rv * rv;
                  }
                }
                bcov = ssq * (static_cast<double>(tot1) / m1) * (static_cast<double>(tot2) / m2);
              } else {
                bcov = compute_subsampled_cross_cov(
                    n_indiv, active_uids.data() + res.active_blocks[b1].first, res.active_blocks[b1].second,
                    active_uids.data() + res.active_blocks[b2].first, res.active_blocks[b2].second,
                    cache.snp_bed_packed(), bps, qc_all,
                    Xa, Xb, C_buf, ba_ptrs, bb_ptrs, st_a, st_b);
              }
              double r = bcov / (res.active_block_sds[b1] * res.active_block_sds[b2]);
              if (r > 1.0) r = 1.0;
              else if (r < -1.0) r = -1.0;
              bcor[b1 * nb + b2] = r;
              bcor[b2 * nb + b1] = r;
              sum_corr += 2.0 * r;
            }
          }
          res.gene_sd = (sum_corr > 0.0) ? std::sqrt(sum_corr) : -1.0;
          if (res.gene_sd <= 0.0) continue;
          double scale = static_cast<double>(nb) / sum_corr;
          int sum_np = 0, max_np = 0;
          for (int b = 0; b < nb; ++b) {
            sum_np += blk_nparams[b];
            if (blk_nparams[b] > max_np) max_np = blk_nparams[b];
          }
          res.nparam = std::max(max_np, static_cast<int>(std::ceil(static_cast<double>(sum_np) * scale)));
          res.pval = stats::brown_df2_aggregate(block_pvals.data(), bcor.data(), nb);
        }

        res.zstat = stats::normal_isf(res.pval);
        res.valid = true;
      }
    };
    std::vector<std::thread> pool;
    for (int t = 0; t < nthreads; ++t) pool.emplace_back(worker);
    for (auto& th : pool) th.join();
  }

  auto t_s1 = std::chrono::steady_clock::now();
  // Build compact list of valid genes in exact deterministic order
  std::vector<uint32_t> valid_genes;
  valid_genes.reserve(n_genes);
  for (uint64_t i = 0; i < n_genes; ++i) {
    if (results[i].valid) valid_genes.push_back(static_cast<uint32_t>(i));
  }
  const size_t n_valid = valid_genes.size();
  if (n_valid == 0) throw std::runtime_error("Gene analysis produced 0 valid genes");

  // Stage 2: Banded 5 Mb gene-gene correlations (for .genes.raw)
  // Processed chromosome-by-chromosome with a single contiguous X_early_all matrix so every partial-overlap
  // gene computes ALL 5 Mb neighbor correlations in ONE fat BLAS sgemm call (peak RAM ~150 MB genome-wide)!
  std::atomic<uint64_t> n_corr_cached{0}, n_corr_recomp{0};
  if (!cfg.genes_only) {
    // Compute exact MAGMA sliding-window start index for each valid gene deterministically
    std::vector<size_t> window_start(n_valid, 0);
    std::deque<size_t> win;
    const uint64_t range_bp = cache.corr_range_bp();
    for (size_t vi = 0; vi < n_valid; ++vi) {
      const CachedGene& gi = cache.gene(valid_genes[vi]);
      while (!win.empty()) {
        const CachedGene& gf = cache.gene(valid_genes[win.front()]);
        if (!genes_in_range(gf.chr, gf.start, gf.stop, gi.chr, gi.start, gi.stop, range_bp)) {
          win.pop_front();
        } else {
          break;
        }
      }
      window_start[vi] = win.empty() ? vi : win.front();
      win.push_back(vi);
    }

    // Identify which valid genes actually participate in any non-cached (partial-overlap) pair
    std::vector<uint8_t> need_decode(n_valid, 0);
    for (size_t vi = 0; vi < n_valid; ++vi) {
      size_t w0 = window_start[vi];
      if (w0 >= vi) continue;
      bool full_i = results[valid_genes[vi]].full_overlap;
      for (size_t vj = w0; vj < vi; ++vj) {
        if (!full_i || !results[valid_genes[vj]].full_overlap) {
          need_decode[vi] = 1;
          need_decode[vj] = 1;
        }
      }
    }

    struct SubBlockMeta {
      int total = 0;
      int m_early = 0;
      int m_late = 0;
      size_t early_col_off = 0;
      bool same_early_late = false;
      bool has_miss_early = false;
      bool has_miss_late = false;
      std::vector<float> X_late;
      std::vector<const uint8_t*> bed_early, bed_late;
      std::vector<SnpQcStats> st_early, st_late;
    };
    struct SubGeneMeta {
      std::vector<SubBlockMeta> blocks;
      std::vector<double> block_sds;
      std::vector<std::pair<int, int>> blks;
    };

    const SnpQcStats* qc_all = cache.snp_qc_stats();
    const double inv_nm1 = 1.0 / static_cast<double>(n_indiv - 1);
    const double inv_nm1_sq = inv_nm1 * inv_nm1;
    const float fN = static_cast<float>(n_indiv);

    size_t chr_v0 = 0;
    while (chr_v0 < n_valid) {
      int cur_chr = cache.gene(valid_genes[chr_v0]).chr;
      size_t chr_v1 = chr_v0 + 1;
      while (chr_v1 < n_valid && cache.gene(valid_genes[chr_v1]).chr == cur_chr) ++chr_v1;
      const size_t chr_nv = chr_v1 - chr_v0;

      std::vector<SubGeneMeta> gmeta(chr_nv);
      std::vector<size_t> gene_col_start(chr_nv, 0);
      std::vector<size_t> gene_col_end(chr_nv, 0);
      size_t total_early_cols = 0;

      for (size_t lvi = 0; lvi < chr_nv; ++lvi) {
        size_t vi = chr_v0 + lvi;
        gene_col_start[lvi] = total_early_cols;
        if (need_decode[vi]) {
          uint32_t gi_idx = valid_genes[vi];
          const GeneResult& r = results[gi_idx];
          auto& gm = gmeta[lvi];
          int nb = 0;
          if (r.full_overlap) {
            const CachedGene& cg = cache.gene(gi_idx);
            const CachedBlock* cb = cache.gene_blocks(gi_idx);
            nb = static_cast<int>(cg.n_blocks);
            gm.blks.resize(nb);
            gm.block_sds.resize(nb);
            for (int b = 0; b < nb; ++b) {
              gm.blks[b] = {static_cast<int>(cb[b].snp_local_offset), static_cast<int>(cb[b].snp_count)};
              gm.block_sds[b] = std::sqrt(cb[b].block_var);
            }
          } else {
            nb = static_cast<int>(r.active_blocks.size());
            gm.blks = r.active_blocks;
            gm.block_sds = r.active_block_sds;
          }
          gm.blocks.resize(nb);
          for (int b = 0; b < nb; ++b) {
            int tot = gm.blks[b].second;
            int step = corr_step_size(tot);
            int off_e = (step > 1) ? ((tot - 1) % step) : 0;
            int me = (tot - off_e + step - 1) / step;
            int ml = (tot + step - 1) / step;
            auto& bm = gm.blocks[b];
            bm.total = tot;
            bm.m_early = me;
            bm.m_late = ml;
            bm.early_col_off = total_early_cols;
            bm.same_early_late = (off_e == 0);
            total_early_cols += static_cast<size_t>(me);
          }
        }
        gene_col_end[lvi] = total_early_cols;
      }

      std::vector<float> X_early_all;
      if (total_early_cols > 0) {
        X_early_all.resize(static_cast<size_t>(n_indiv) * total_early_cols);
        std::atomic<size_t> next_d{0};
        auto dec_worker = [&]() {
          while (true) {
            size_t lvi = next_d.fetch_add(1, std::memory_order_relaxed);
            if (lvi >= chr_nv) break;
            size_t vi = chr_v0 + lvi;
            if (!need_decode[vi]) continue;
            uint32_t gi_idx = valid_genes[vi];
            const GeneResult& r = results[gi_idx];
            const uint32_t* snps = r.full_overlap ? cache.gene_snps(gi_idx) : r.active_snps.data();
            auto& gm = gmeta[lvi];
            const int nb = static_cast<int>(gm.blocks.size());
            for (int b = 0; b < nb; ++b) {
              int boff = gm.blks[b].first;
              int tot = gm.blks[b].second;
              int step = corr_step_size(tot);
              int off_e = (step > 1) ? ((tot - 1) % step) : 0;
              auto& bm = gm.blocks[b];
              float* dst_e = X_early_all.data() + bm.early_col_off * static_cast<size_t>(n_indiv);
              bool hm_e = false;
              for (int k = 0; k < bm.m_early; ++k) {
                uint32_t sid = snps[boff + off_e + k * step];
                const uint8_t* brow = cache.snp_bed_row(sid);
                const SnpQcStats& st = qc_all[sid];
                if (st.n_miss > 0) hm_e = true;
                decode_normalized_snp(brow, n_indiv, st, dst_e + static_cast<size_t>(k) * n_indiv);
              }
              bm.has_miss_early = hm_e;
              if (hm_e) {
                bm.bed_early.resize(bm.m_early);
                bm.st_early.resize(bm.m_early);
                for (int k = 0; k < bm.m_early; ++k) {
                  uint32_t sid = snps[boff + off_e + k * step];
                  bm.bed_early[k] = cache.snp_bed_row(sid);
                  bm.st_early[k] = qc_all[sid];
                }
              }
              if (!bm.same_early_late) {
                bm.X_late.resize(static_cast<size_t>(n_indiv) * bm.m_late);
                bool hm_l = false;
                for (int k = 0; k < bm.m_late; ++k) {
                  uint32_t sid = snps[boff + k * step];
                  const uint8_t* brow = cache.snp_bed_row(sid);
                  const SnpQcStats& st = qc_all[sid];
                  if (st.n_miss > 0) hm_l = true;
                  decode_normalized_snp(brow, n_indiv, st,
                                        bm.X_late.data() + static_cast<size_t>(k) * n_indiv);
                }
                bm.has_miss_late = hm_l;
                if (hm_l) {
                  bm.bed_late.resize(bm.m_late);
                  bm.st_late.resize(bm.m_late);
                  for (int k = 0; k < bm.m_late; ++k) {
                    uint32_t sid = snps[boff + k * step];
                    bm.bed_late[k] = cache.snp_bed_row(sid);
                    bm.st_late[k] = qc_all[sid];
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

      // Resolve all O(1) full-overlap cached edges first, and mark per-gene Gram eligibility
      std::vector<std::vector<uint8_t>> row_is_cached(chr_nv);
      std::vector<size_t> row_need_recomp(chr_nv, 0);
      std::vector<uint8_t> gram_ok_early(chr_nv, 0);
      std::vector<uint8_t> gram_ok_late(chr_nv, 0);
      std::vector<uint8_t> all_same_el(chr_nv, 0);

      for (size_t lvi = 0; lvi < chr_nv; ++lvi) {
        size_t vi = chr_v0 + lvi;
        if (need_decode[vi]) {
          const auto& gm = gmeta[lvi];
          bool hm_e = false, hm_l = false, same = true;
          for (const auto& bm : gm.blocks) {
            if (bm.has_miss_early) hm_e = true;
            if (bm.has_miss_late) hm_l = true;
            if (!bm.same_early_late) same = false;
          }
          gram_ok_early[lvi] = (!hm_e && !gm.blocks.empty()) ? 1 : 0;
          gram_ok_late[lvi] = (!hm_l && !gm.blocks.empty()) ? 1 : 0;
          all_same_el[lvi] = same ? 1 : 0;
        }
        size_t w0 = window_start[vi];
        if (w0 >= vi) continue;
        uint32_t gi_idx = valid_genes[vi];
        GeneResult& ri = results[gi_idx];
        const CachedGene& cgi = cache.gene(gi_idx);
        const size_t row_len = vi - w0;
        ri.corr_row.assign(row_len, 0.0);
        row_is_cached[lvi].assign(row_len, 0);

        const CachedGeneCorr* edges = cache.gene_corr_edges(gi_idx);
        const uint32_t n_edges = cgi.corr_edge_count;
        uint32_t edge_ptr = 0;
        size_t n_rec = 0;
        if (ri.full_overlap) {
          for (size_t vj = w0; vj < vi; ++vj) {
            uint32_t gj_idx = valid_genes[vj];
            if (results[gj_idx].full_overlap) {
              while (edge_ptr < n_edges && edges[edge_ptr].other_gene_idx < gj_idx) ++edge_ptr;
              if (edge_ptr < n_edges && edges[edge_ptr].other_gene_idx == gj_idx) {
                ri.corr_row[vj - w0] = static_cast<double>(edges[edge_ptr].corr);
                row_is_cached[lvi][vj - w0] = 1;
                n_corr_cached.fetch_add(1, std::memory_order_relaxed);
                continue;
              }
            }
            ++n_rec;
          }
        } else {
          n_rec = row_len;
        }
        row_need_recomp[lvi] = n_rec;
        if (n_rec > 0) n_corr_recomp.fetch_add(n_rec, std::memory_order_relaxed);
      }

      // Fast Frobenius Gram-Matrix BLAS-3 path for zero-missingness genes when N <= 1024!
      // Identity: ||X_i^T X_j / (N-1)||_F^2 = tr((X_i X_i^T)(X_j X_j^T)) / (N-1)^2 = <g_i, g_j>.
      // Reduces O(m_i * m_j * N) to O(N^2/2) batched across 16-gene tiles via level-3 cblas_sgemm!
      const bool use_gram_chr = (n_indiv <= 1024 && total_early_cols > 0 && chr_nv >= 8);
      if (use_gram_chr) {
        const size_t gram_len = (static_cast<size_t>(n_indiv) * static_cast<size_t>(n_indiv + 1)) / 2;
        constexpr float kSqrt2f = 1.4142135623730950488f;

        auto build_packed_gram = [&](size_t lvi, bool is_late, float* M_scratch, float* out_g) {
          const auto& gm = gmeta[lvi];
          const int nb = static_cast<int>(gm.blocks.size());
          for (int b = 0; b < nb; ++b) {
            const auto& bm = gm.blocks[b];
            const bool use_l = is_late && !bm.same_early_late;
            const int m = use_l ? bm.m_late : bm.m_early;
            const float* X = use_l
                                 ? bm.X_late.data()
                                 : (X_early_all.data() + bm.early_col_off * static_cast<size_t>(n_indiv));
            const double scale = static_cast<double>(bm.total) / static_cast<double>(m);
            const float alpha = static_cast<float>((scale / gm.block_sds[b]) * inv_nm1);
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

        std::vector<std::vector<float>> g_early_store(chr_nv);
        constexpr size_t kStripe = 256;
        for (size_t s0 = 0; s0 < chr_nv; s0 += kStripe) {
          size_t s1 = std::min(s0 + kStripe, chr_nv);
          size_t w_min = s1;
          bool any_gram_work = false;
          for (size_t lvi = s0; lvi < s1; ++lvi) {
            if (row_need_recomp[lvi] == 0 || !gram_ok_late[lvi]) continue;
            size_t lw0 = window_start[chr_v0 + lvi] - chr_v0;
            if (lw0 < w_min) w_min = lw0;
            any_gram_work = true;
          }
          if (!any_gram_work) continue;

          // Evict Gram vectors that fell behind the sliding window (keeps peak RAM <= 250 MB!)
          for (size_t j = 0; j < w_min; ++j) {
            if (!g_early_store[j].empty()) {
              std::vector<float>().swap(g_early_store[j]);
            }
          }

          // Compute missing g_early vectors for [w_min, s1) in parallel via ssyrk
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

          // Pack contiguous G_win (gram_len x n_win) for [w_min, s1)
          std::vector<int> win_col(s1 - w_min, -1);
          size_t n_win = 0;
          for (size_t j = w_min; j < s1; ++j) {
            if (gram_ok_early[j] && !g_early_store[j].empty()) {
              win_col[j - w_min] = static_cast<int>(n_win++);
            }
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

          // Collect gram-ok target genes in [s0, s1) and batch into 16-gene BLAS-3 sgemm tiles!
          std::vector<size_t> gram_targets;
          gram_targets.reserve(s1 - s0);
          for (size_t lvi = s0; lvi < s1; ++lvi) {
            if (row_need_recomp[lvi] > 0 && gram_ok_late[lvi]) gram_targets.push_back(lvi);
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
                size_t lvi = gram_targets[t0 + bi];
                size_t lw0 = window_start[chr_v0 + lvi] - chr_v0;
                for (size_t lvj = lw0; lvj < lvi; ++lvj) {
                  int wc = win_col[lvj - w_min];
                  if (wc >= 0) {
                    if (wc < batch_c0) batch_c0 = wc;
                    if (wc + 1 > batch_c1) batch_c1 = wc + 1;
                  }
                }
                float* dst = G_late_tile.data() + static_cast<size_t>(bi) * gram_len;
                if (all_same_el[lvi] && !g_early_store[lvi].empty()) {
                  std::memcpy(dst, g_early_store[lvi].data(), gram_len * sizeof(float));
                } else {
                  build_packed_gram(lvi, true, M_buf.data(), dst);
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
                size_t lvi = gram_targets[t0 + bi];
                size_t vi = chr_v0 + lvi;
                size_t lw0 = window_start[vi] - chr_v0;
                GeneResult& ri = results[valid_genes[vi]];
                int nb_i = static_cast<int>(gmeta[lvi].blocks.size());
                const double* dcol = Dots_f64.data() + static_cast<size_t>(bi) * W_g;

                for (size_t lvj = lw0; lvj < lvi; ++lvj) {
                  size_t ridx = lvj - lw0;
                  if (row_is_cached[lvi][ridx]) continue;
                  int wc = win_col[lvj - w_min];
                  if (wc < 0) continue;
                  const GeneResult& rj = results[valid_genes[chr_v0 + lvj]];
                  int nb_j = static_cast<int>(gmeta[lvj].blocks.size());
                  double dot = dcol[wc - batch_c0];
                  double r = 0.0;
                  if (nb_j == 1 && nb_i == 1) {
                    r = dot;
                  } else if (rj.gene_sd > 0.0 && ri.gene_sd > 0.0) {
                    r = dot / (rj.gene_sd * ri.gene_sd);
                  }
                  if (r < 0.0) r = 0.0;
                  else if (r > 1.0) r = 1.0;
                  ri.corr_row[ridx] = static_cast<double>(static_cast<float>(r));
                  row_is_cached[lvi][ridx] = 1;  // mark resolved!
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

      // Exact fallback for any remaining unresolved pairs (missing-genotype genes or N > 1024)
      {
        std::vector<size_t> fallback_lvis;
        for (size_t lvi = 0; lvi < chr_nv; ++lvi) {
          if (row_need_recomp[lvi] == 0) continue;
          bool any_rem = false;
          for (uint8_t c : row_is_cached[lvi]) {
            if (!c) { any_rem = true; break; }
          }
          if (any_rem) fallback_lvis.push_back(lvi);
        }

        if (!fallback_lvis.empty()) {
          std::atomic<size_t> next_fb{0};
          auto worker = [&]() {
            std::vector<float> C_buf;
            std::vector<double> covs;
            while (true) {
              size_t fi = next_fb.fetch_add(1, std::memory_order_relaxed);
              if (fi >= fallback_lvis.size()) break;
              size_t lvi = fallback_lvis[fi];
              size_t vi = chr_v0 + lvi;
              size_t w0 = window_start[vi];
              size_t lw0 = w0 - chr_v0;

              uint32_t gi_idx = valid_genes[vi];
              GeneResult& ri = results[gi_idx];
              const size_t row_len = vi - w0;
              const auto& is_cached = row_is_cached[lvi];

              const size_t col0 = gene_col_start[lw0];
              const size_t col1 = gene_col_end[lvi - 1];
              const int W = static_cast<int>(col1 - col0);
              if (W <= 0) continue;

              covs.assign(row_len, 0.0);
              const auto& gmi = gmeta[lvi];
              const int nb_i = static_cast<int>(gmi.blocks.size());

              for (int bi = 0; bi < nb_i; ++bi) {
                const auto& bmi = gmi.blocks[bi];
                const int m_i = bmi.same_early_late ? bmi.m_early : bmi.m_late;
                const float* X_i = bmi.same_early_late
                                       ? (X_early_all.data() + bmi.early_col_off * static_cast<size_t>(n_indiv))
                                       : bmi.X_late.data();
                const uint8_t* const* bed_i = bmi.same_early_late ? bmi.bed_early.data() : bmi.bed_late.data();
                const SnpQcStats* st_i = bmi.same_early_late ? bmi.st_early.data() : bmi.st_late.data();

                C_buf.resize(static_cast<size_t>(m_i) * W);
                blas::sgemm_atb(m_i, W, n_indiv,
                                X_i, n_indiv,
                                X_early_all.data() + col0 * static_cast<size_t>(n_indiv), n_indiv,
                                C_buf.data(), m_i);

                const double scale_i = static_cast<double>(bmi.total) / static_cast<double>(m_i);

                for (size_t lvj = lw0; lvj < lvi; ++lvj) {
                  const size_t ridx = lvj - lw0;
                  if (is_cached[ridx]) continue;
                  const auto& gmj = gmeta[lvj];
                  const int nb_j = static_cast<int>(gmj.blocks.size());
                  const bool multi = (nb_j > 1 || nb_i > 1);
                  double acc = 0.0;

                  for (int bj = 0; bj < nb_j; ++bj) {
                    const auto& bmj = gmj.blocks[bj];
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
                        for (int rrow = 0; rrow < m_i; ++rrow) {
                          const uint32_t mi_miss = bmi.has_miss_late ? st_i[rrow].n_miss : 0u;
                          float ps;
                          if (mi_miss == 0 || mj_miss == 0) {
                            ps = (bmi.has_miss_late ? st_i[rrow].rescale : 1.0f) * rj_scale;
                          } else {
                            uint32_t both = count_both_missing(bed_i[rrow], bmj.bed_early[cj], n_indiv);
                            ps = fN / static_cast<float>(n_indiv - static_cast<int>(mi_miss + mj_miss - both));
                          }
                          double v = static_cast<double>(col_ptr[rrow]) * static_cast<double>(ps) * inv_nm1;
                          ssq += v * v;
                        }
                      }
                    }

                    double bcov = ssq * (static_cast<double>(bmj.total) / static_cast<double>(m_j)) * scale_i;
                    if (multi) {
                      acc += bcov / (gmj.block_sds[bj] * gmi.block_sds[bi]);
                    } else {
                      acc += bcov;
                    }
                  }
                  covs[ridx] += acc;
                }
              }

              for (size_t lvj = lw0; lvj < lvi; ++lvj) {
                const size_t ridx = lvj - lw0;
                if (is_cached[ridx]) continue;
                const GeneResult& rj = results[valid_genes[chr_v0 + lvj]];
                double r = (rj.gene_sd > 0.0 && ri.gene_sd > 0.0)
                               ? (covs[ridx] / (rj.gene_sd * ri.gene_sd))
                               : 0.0;
                if (r < 0.0) r = 0.0;
                else if (r > 1.0) r = 1.0;
                ri.corr_row[ridx] = static_cast<double>(static_cast<float>(r));
              }
            }
          };
          std::vector<std::thread> pool;
          int nt = std::min<int>(nthreads, static_cast<int>(fallback_lvis.size()));
          for (int t = 0; t < nt; ++t) pool.emplace_back(worker);
          for (auto& th : pool) th.join();
        }
      }

      chr_v0 = chr_v1;
    }
  }

  auto t_s2 = std::chrono::steady_clock::now();
  // Write .genes.out in exact MAGMA column format
  const bool human = cache.human_chr();
  {
    std::string out_path = cfg.out_prefix + ".genes.out";
    FILE* fp = std::fopen(out_path.c_str(), "wb");
    if (!fp) throw std::runtime_error("Cannot open output file: " + out_path);
    std::vector<char> buf(1 << 20);
    std::setvbuf(fp, buf.data(), _IOFBF, buf.size());

    if (!human) std::fprintf(fp, "# nonhuman = 1\n");
    std::fprintf(fp, "%-15s %3s %10s %10s %6s %6s %8s %10s %12s\n",
                 "GENE", "CHR", "START", "STOP", "NSNPS", "NPARAM", "N", "ZSTAT", "P");
    for (uint32_t gi : valid_genes) {
      const CachedGene& cg = cache.gene(gi);
      const GeneResult& r = results[gi];
      std::string gname(cache.gene_name(gi));
      std::string cstr = chr_to_string(cg.chr, human);
      std::fprintf(fp, "%-15s %3s %10llu %10llu %6d %6d %8d %10.5g %12.5g\n",
                   gname.c_str(), cstr.c_str(),
                   static_cast<unsigned long long>(cg.start),
                   static_cast<unsigned long long>(cg.stop),
                   r.nsnps, r.nparam, r.nsamp, r.zstat, r.pval);
    }
    std::fclose(fp);
  }

  // Write .genes.raw in exact MAGMA v1.10 format (parallel chunked formatting -> sequential fwrite!)
  if (!cfg.genes_only) {
    std::string raw_path = cfg.out_prefix + ".genes.raw";
    FILE* fp = std::fopen(raw_path.c_str(), "wb");
    if (!fp) throw std::runtime_error("Cannot open output file: " + raw_path);
    std::vector<char> buf(1 << 20);
    std::setvbuf(fp, buf.data(), _IOFBF, buf.size());

    std::fprintf(fp, "# VERSION = 110\n");
    std::fprintf(fp, "# COVAR = NSAMP MAC\n");
    if (!human) std::fprintf(fp, "# NONHUMAN = 1\n");

    int nchunks = (n_valid >= 256 && nthreads > 1) ? std::min(nthreads, 16) : 1;
    std::vector<std::string> chunk_out(nchunks);
    auto fmt_chunk = [&](int cid) {
      size_t a = (n_valid * static_cast<size_t>(cid)) / static_cast<size_t>(nchunks);
      size_t b = (n_valid * static_cast<size_t>(cid + 1)) / static_cast<size_t>(nchunks);
      std::string& s = chunk_out[cid];
      s.reserve((b - a) * 600);
      char lbuf[256];
      for (size_t idx = a; idx < b; ++idx) {
        uint32_t gi = valid_genes[idx];
        const CachedGene& cg = cache.gene(gi);
        const GeneResult& r = results[gi];
        std::string_view gname = cache.gene_name(gi);
        std::string cstr = chr_to_string(cg.chr, human);
        s.append(gname.data(), gname.size());
        int n = std::snprintf(lbuf, sizeof(lbuf), " %s %llu %llu %d %d %d %.6g %.6g",
                              cstr.c_str(),
                              static_cast<unsigned long long>(cg.start),
                              static_cast<unsigned long long>(cg.stop),
                              r.nsnps, r.nparam, r.nsamp, r.mean_mac, r.zstat);
        s.append(lbuf, static_cast<size_t>(n));
        for (double c : r.corr_row) {
          lbuf[0] = ' ';
          auto res = std::to_chars(lbuf + 1, lbuf + sizeof(lbuf), c, std::chars_format::general, 6);
          s.append(lbuf, static_cast<size_t>(res.ptr - lbuf));
        }
        s.push_back('\n');
      }
    };
    if (nchunks == 1) {
      fmt_chunk(0);
    } else {
      std::vector<std::thread> pool;
      pool.reserve(nchunks);
      for (int c = 0; c < nchunks; ++c) pool.emplace_back(fmt_chunk, c);
      for (auto& th : pool) th.join();
    }
    for (int c = 0; c < nchunks; ++c) {
      if (!chunk_out[c].empty()) {
        std::fwrite(chunk_out[c].data(), 1, chunk_out[c].size(), fp);
      }
    }
    std::fclose(fp);
  }

  auto t_out = std::chrono::steady_clock::now();
  stats::imhof_prof().print_and_reset();
  auto sec = [](auto a, auto b) { return std::chrono::duration<double>(b - a).count(); };
  std::cerr << "[magma-cache] Phase breakdown: pval=" << sec(t0, t_pval)
            << "s, stage1_genes=" << sec(t_pval, t_s1)
            << "s, stage2_corr=" << sec(t_s1, t_s2)
            << "s, write_out=" << sec(t_s2, t_out) << "s\n";
  std::cerr << "[magma-cache] Gene analysis done: " << n_valid << " genes "
            << "(full-cache-hit=" << n_fast_full.load()
            << ", R-slice=" << n_fast_slice.load()
            << ", bed-fallback=" << n_fast_bed.load()
            << "; gene-corr cached=" << n_corr_cached.load()
            << ", recomputed=" << n_corr_recomp.load() << ")\n";
}

}  // namespace mc
