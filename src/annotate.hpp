#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>

#include "io_utils.hpp"

namespace mc {

struct AnnotConfig {
  std::string gene_loc_file;
  std::string snp_loc_file;
  std::string out_prefix = "magma";
  uint64_t window_up = 0;    // bp
  uint64_t window_down = 0;  // bp
  bool ignore_strand = false;
  bool nonhuman = false;
};

struct AnnotGene {
  std::string id;
  int chr = 0;
  uint64_t start = 0;
  uint64_t stop = 0;
  std::vector<std::string_view> snps;
};

// Clean-room sweep-line interval annotator producing exact MAGMA .genes.annot format.
// Algorithm:
//   1. Parse gene-loc, apply strand-aware [start - up, stop + down] window, sort genes per chr by (start, stop).
//   2. Precompute prefix-max stop array per chr so binary search + backward scan finds ALL overlapping genes
//      in O(log G + k) per SNP (even when SNPs are unsorted!).
//   3. Stream mmap'd snp-loc (.bim or 3-col), map each SNP to all covering genes, write .genes.annot.
inline void run_annotate(const AnnotConfig& cfg) {
  MappedFile gfile(cfg.gene_loc_file);
  bool human = !cfg.nonhuman;
  bool do_window = (cfg.window_up > 0 || cfg.window_down > 0);
  bool read_strand = do_window && (cfg.window_up != cfg.window_down) && !cfg.ignore_strand;

  std::map<int, std::vector<AnnotGene>> by_chr;
  std::unordered_set<std::string> seen_genes;
  std::vector<std::string_view> cols;
  cols.reserve(8);

  const char* p = gfile.data();
  const char* end = p + gfile.size();
  size_t total_genes = 0;
  constexpr uint64_t kMaxU64 = std::numeric_limits<uint64_t>::max();

  while (p < end) {
    const char* nl = static_cast<const char*>(std::memchr(p, '\n', static_cast<size_t>(end - p)));
    const char* line_end = nl ? nl : end;
    std::string_view line(p, static_cast<size_t>(line_end - p));
    p = nl ? (nl + 1) : end;

    if (split_ws(line, cols) == 0) continue;
    if (cols.size() < 4) throw std::runtime_error("Too few columns in gene-loc file");

    bool strand_flip = false;
    if (read_strand) {
      if (cols.size() >= 5 && (cols[4] == "+" || cols[4] == "-")) {
        strand_flip = (cols[4] == "-");
      } else if (total_genes == 0) {
        read_strand = false;
      } else {
        continue;
      }
    }

    int chr = parse_chr(cols[1], human);
    if (chr <= 0) continue;

    uint64_t gstart = 0, gstop = 0;
    if (!parse_u64(cols[2], gstart) || !parse_u64(cols[3], gstop)) continue;
    if (gstop <= gstart || gstop == kMaxU64) continue;

    std::string gid(cols[0]);
    if (!seen_genes.insert(gid).second) {
      throw std::runtime_error("Duplicate gene ID in gene-loc file: " + gid);
    }

    if (do_window) {
      uint64_t up = strand_flip ? cfg.window_down : cfg.window_up;
      uint64_t dn = strand_flip ? cfg.window_up : cfg.window_down;
      gstart = (gstart < up) ? 0 : (gstart - up);
      gstop = (kMaxU64 - gstop < dn) ? kMaxU64 : (gstop + dn);
    }

    AnnotGene g;
    g.id = std::move(gid);
    g.chr = chr;
    g.start = gstart;
    g.stop = gstop;
    by_chr[chr].push_back(std::move(g));
    ++total_genes;
  }

  if (total_genes == 0) throw std::runtime_error("No valid genes found in gene-loc file");

  // Sort genes per chr by (start, stop) and build search structures (starts + prefix max_stop)
  struct ChrIndex {
    std::vector<AnnotGene>* genes = nullptr;
    std::vector<uint64_t> starts;
    std::vector<uint64_t> max_stop;
  };
  std::map<int, ChrIndex> chr_index;
  for (auto& kv : by_chr) {
    auto& gv = kv.second;
    std::sort(gv.begin(), gv.end(), [](const AnnotGene& a, const AnnotGene& b) {
      if (a.start != b.start) return a.start < b.start;
      return a.stop < b.stop;
    });
    ChrIndex ci;
    ci.genes = &gv;
    ci.starts.resize(gv.size());
    ci.max_stop.resize(gv.size());
    uint64_t running_max = 0;
    for (size_t i = 0; i < gv.size(); ++i) {
      ci.starts[i] = gv[i].start;
      if (gv[i].stop > running_max) running_max = gv[i].stop;
      ci.max_stop[i] = running_max;
    }
    chr_index[kv.first] = std::move(ci);
  }

  // Stream SNP location file (keep mmap alive until output is written since snps holds string_views!)
  MappedFile sfile(cfg.snp_loc_file);
  bool is_bim = ends_with(cfg.snp_loc_file, ".bim");

  const char* sp = sfile.data();
  const char* send = sp + sfile.size();
  int cached_chr = -1;
  ChrIndex* active_ci = nullptr;
  size_t n_snps = 0, n_mapped = 0;

  while (sp < send) {
    const char* nl = static_cast<const char*>(std::memchr(sp, '\n', static_cast<size_t>(send - sp)));
    const char* line_end = nl ? nl : send;
    std::string_view line(sp, static_cast<size_t>(line_end - sp));
    sp = nl ? (nl + 1) : send;

    // Fast column extraction without vector churn
    const char* cur = line.data();
    const char* lend = cur + line.size();
    auto next_tok = [&]() -> std::string_view {
      while (cur < lend && (*cur == ' ' || *cur == '\t' || *cur == '\r')) ++cur;
      const char* t0 = cur;
      while (cur < lend && *cur != ' ' && *cur != '\t' && *cur != '\r') ++cur;
      return std::string_view(t0, static_cast<size_t>(cur - t0));
    };

    std::string_view rsid, chr_s, pos_s;
    if (is_bim) {
      chr_s = next_tok();
      if (chr_s.empty()) continue;
      rsid = next_tok();
      (void)next_tok();  // cm
      pos_s = next_tok();
    } else {
      rsid = next_tok();
      if (rsid.empty()) continue;
      chr_s = next_tok();
      pos_s = next_tok();
    }
    if (pos_s.empty()) continue;

    int chr = parse_chr(chr_s, human);
    if (chr <= 0) continue;

    uint64_t pos = 0;
    if (!parse_u64(pos_s, pos) || pos == kMaxU64) continue;
    ++n_snps;

    if (chr != cached_chr) {
      cached_chr = chr;
      auto it = chr_index.find(chr);
      active_ci = (it == chr_index.end()) ? nullptr : &it->second;
    }
    if (!active_ci) continue;

    // Upper bound on start <= pos
    const auto& starts = active_ci->starts;
    const auto& max_stop = active_ci->max_stop;
    auto it_ub = std::upper_bound(starts.begin(), starts.end(), pos);
    if (it_ub == starts.begin()) continue;
    size_t idx = static_cast<size_t>(it_ub - starts.begin()) - 1;
    if (max_stop[idx] < pos) continue;

    auto& gv = *(active_ci->genes);
    bool hit = false;
    // Walk backward while max_stop[i] >= pos (terminates immediately once no earlier gene can reach pos!)
    for (size_t i = idx + 1; i-- > 0;) {
      if (max_stop[i] < pos) break;
      if (gv[i].stop >= pos) {
        gv[i].snps.push_back(rsid);
        hit = true;
      }
    }
    if (hit) ++n_mapped;
  }

  // Write .genes.annot using a large stdio buffer
  std::string out_path = cfg.out_prefix + ".genes.annot";
  FILE* fp = std::fopen(out_path.c_str(), "wb");
  if (!fp) throw std::runtime_error("Cannot open output file: " + out_path);
  static thread_local std::vector<char> out_buf(1 << 20);
  std::setvbuf(fp, out_buf.data(), _IOFBF, out_buf.size());

  std::fprintf(fp, "# window_up = %llu\n", static_cast<unsigned long long>(cfg.window_up));
  std::fprintf(fp, "# window_down = %llu\n", static_cast<unsigned long long>(cfg.window_down));
  if (cfg.nonhuman) std::fprintf(fp, "# nonhuman = 1\n");

  size_t written_genes = 0;
  for (const auto& kv : by_chr) {
    std::string chr_str = chr_to_string(kv.first, human);
    for (const auto& g : kv.second) {
      if (g.snps.empty()) continue;
      std::fwrite(g.id.data(), 1, g.id.size(), fp);
      std::fprintf(fp, "\t%s:%llu:%llu", chr_str.c_str(),
                   static_cast<unsigned long long>(g.start),
                   static_cast<unsigned long long>(g.stop));
      for (const auto& s : g.snps) {
        std::fputc('\t', fp);
        std::fwrite(s.data(), 1, s.size(), fp);
      }
      std::fputc('\n', fp);
      ++written_genes;
    }
  }
  std::fclose(fp);

  std::cerr << "[magma-cache] Annotated " << n_mapped << "/" << n_snps
            << " SNPs onto " << written_genes << "/" << total_genes
            << " genes -> " << out_path << "\n";
}

}  // namespace mc
