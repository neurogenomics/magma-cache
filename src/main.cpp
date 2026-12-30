#include <chrono>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

#include "annotate.hpp"
#include "gene_analysis.hpp"
#include "gsa_engine.hpp"
#include "ld_cache.hpp"

namespace {

void print_usage() {
  std::cerr
      << "magma-cache (clean-room MIT-licensed cached MAGMA engine)\n"
      << "Usage:\n"
      << "  1. Annotate SNPs to genes:\n"
      << "     magma-cache --annotate [window=UP[,DOWN]] --snp-loc <file> --gene-loc <file> --out <prefix>\n"
      << "  2. Build reusable mmap binary LD reference cache (.mldc):\n"
      << "     magma-cache --build-ld-cache <out.mldc> --bfile <plink> --gene-annot <file.genes.annot> [--r-cap 0] [--threads N]\n"
      << "  3. Fast cached gene analysis (warm cache -> 50x-500x multi-GWAS speedup):\n"
      << "     magma-cache --ld-cache <ref.mldc> --pval <gwas> [N=...|ncol=...] [use=SNP,P] [duplicate=drop|first|last|error]\n"
      << "                 [--gene-model snp-wise=mean|top,1|multi] [--seed N] [--gene-annot <file>] [--genes-only]\n"
      << "                 [--exact-imhof] [--out <prefix>] [--threads N]\n"
      << "     (Also supports cold --bfile <plink> --gene-annot <file> --pval <gwas> by building a temporary LD store)\n"
      << "  4. Batched BLAS gene-set / gene-covar GLS analysis:\n"
      << "     magma-cache --gene-results <file.genes.raw> --gene-covar <ctd.txt> [--set-annot <sets.txt>]\n"
      << "                 [--gsa-cache <inv.gsac>] [--model direction=pos|neg|twosided condition=... condition-residualize=...]\n"
      << "                 --out <prefix> [--threads N]\n";
}

std::vector<std::string> split_comma(const std::string& s) {
  std::vector<std::string> out;
  size_t pos = 0;
  while (pos <= s.size()) {
    size_t c = s.find(',', pos);
    if (c == std::string::npos) {
      if (pos < s.size()) out.push_back(s.substr(pos));
      break;
    }
    out.push_back(s.substr(pos, c - pos));
    pos = c + 1;
  }
  return out;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    print_usage();
    return 1;
  }

  // Prevent nested BLAS/LAPACK thread oversubscription when outer gene/block loops run in parallel.
  // Users can still override explicitly via environment variables (overwrite = 0).
  ::setenv("VECLIB_MAXIMUM_THREADS", "1", 0);
  ::setenv("OPENBLAS_NUM_THREADS", "1", 0);
  ::setenv("OMP_NUM_THREADS", "1", 0);

  auto t_start = std::chrono::steady_clock::now();

  bool do_annotate = false;
  bool do_build_cache = false;
  std::string out_prefix = "magma";
  int threads = 0;

  mc::AnnotConfig annot_cfg;
  mc::BuildCacheConfig cache_cfg;
  mc::GeneAnalysisConfig gene_cfg;
  mc::GsaConfig gsa_cfg;

  // Group CLI flags and their arguments (MAGMA style: --flag val mod1=v1 mod2=v2)
  struct FlagArgs {
    std::string name;
    std::vector<std::string> args;
  };
  std::vector<FlagArgs> flags;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "-h" || a == "--help") {
      print_usage();
      return 0;
    }
    if (a.size() >= 2 && a[0] == '-' && a[1] == '-') {
      flags.push_back({a.substr(2), {}});
    } else if (!flags.empty()) {
      flags.back().args.push_back(a);
    } else {
      std::cerr << "Error: unexpected positional argument: " << a << "\n";
      return 1;
    }
  }

  try {
    for (const auto& f : flags) {
      if (f.name == "out" && !f.args.empty()) {
        out_prefix = f.args[0];
      } else if (f.name == "threads" && !f.args.empty()) {
        threads = std::atoi(f.args[0].c_str());
      } else if (f.name == "r-cap" && !f.args.empty()) {
        cache_cfg.r_cap = static_cast<uint32_t>(std::atoi(f.args[0].c_str()));
      } else if (f.name == "annotate") {
        do_annotate = true;
        for (const auto& mod : f.args) {
          if (mod.rfind("window=", 0) == 0) {
            auto parts = split_comma(mod.substr(7));
            double up_kb = std::atof(parts[0].c_str());
            double dn_kb = (parts.size() > 1) ? std::atof(parts[1].c_str()) : up_kb;
            annot_cfg.window_up = static_cast<uint64_t>(up_kb * 1000.0);
            annot_cfg.window_down = static_cast<uint64_t>(dn_kb * 1000.0);
          } else if (mod == "ignore-strand") {
            annot_cfg.ignore_strand = true;
          } else if (mod == "nonhuman") {
            annot_cfg.nonhuman = true;
          }
        }
      } else if (f.name == "snp-loc" && !f.args.empty()) {
        annot_cfg.snp_loc_file = f.args[0];
      } else if (f.name == "gene-loc" && !f.args.empty()) {
        annot_cfg.gene_loc_file = f.args[0];
      } else if (f.name == "build-ld-cache" && !f.args.empty()) {
        do_build_cache = true;
        cache_cfg.out_cache_path = f.args[0];
      } else if (f.name == "ld-cache" && !f.args.empty()) {
        gene_cfg.ld_cache_path = f.args[0];
      } else if (f.name == "bfile" && !f.args.empty()) {
        cache_cfg.bfile_prefix = f.args[0];
        gene_cfg.bfile_prefix = f.args[0];
        for (size_t i = 1; i < f.args.size(); ++i) {
          const auto& mod = f.args[i];
          if (mod.rfind("synonyms=", 0) == 0) {
            std::string val = mod.substr(9);
            if (val == "1" || val == "true") cache_cfg.synonyms_file.clear();  // auto-detect
            else cache_cfg.synonyms_file = val;
          } else if (mod.rfind("synonym-dup=", 0) == 0) {
            cache_cfg.synonym_dup = mod.substr(12);
          }
        }
      } else if (f.name == "synonyms" && !f.args.empty()) {
        cache_cfg.synonyms_file = f.args[0];
      } else if (f.name == "synonym-dup" && !f.args.empty()) {
        cache_cfg.synonym_dup = f.args[0];
      } else if (f.name == "gene-annot" && !f.args.empty()) {
        cache_cfg.gene_annot_file = f.args[0];
        gene_cfg.gene_annot_file = f.args[0];
      } else if (f.name == "genes-only") {
        gene_cfg.genes_only = true;
      } else if (f.name == "exact-imhof") {
        gene_cfg.exact_imhof = true;
      } else if (f.name == "gene-model") {
        // Supports snp-wise=mean[,P], snp-wise=top[,1], snp-wise=multi, multi=snp-wise
        for (const auto& mod : f.args) {
          if (mod.rfind("snp-wise=", 0) == 0) {
            auto parts = split_comma(mod.substr(9));
            if (!parts.empty()) {
              if (parts[0] == "mean") {
                gene_cfg.gene_model = mc::GeneAnalysisConfig::GeneModel::kMean;
                if (parts.size() > 1) {
                  double pexp = std::atof(parts[1].c_str());
                  if (pexp > 0) gene_cfg.imhof_pval_cutoff = std::pow(10.0, -pexp);
                }
              } else if (parts[0] == "top") {
                gene_cfg.gene_model = mc::GeneAnalysisConfig::GeneModel::kTop1;
              } else if (parts[0] == "multi") {
                gene_cfg.gene_model = mc::GeneAnalysisConfig::GeneModel::kMulti;
              }
            }
          } else if (mod == "multi=snp-wise" || mod == "multi=all" || mod == "multi") {
            gene_cfg.gene_model = mc::GeneAnalysisConfig::GeneModel::kMulti;
          }
        }
      } else if (f.name == "seed" && !f.args.empty()) {
        gene_cfg.seed = static_cast<uint64_t>(std::strtoull(f.args[0].c_str(), nullptr, 10));
      } else if (f.name == "pval" && !f.args.empty()) {
        gene_cfg.pval_file = f.args[0];
        for (size_t i = 1; i < f.args.size(); ++i) {
          const auto& mod = f.args[i];
          if (mod.rfind("N=", 0) == 0 || mod.rfind("n=", 0) == 0) {
            gene_cfg.fixed_n = std::atoi(mod.substr(2).c_str());
          } else if (mod.rfind("ncol=", 0) == 0) {
            gene_cfg.col_n = mod.substr(5);
          } else if (mod.rfind("use=", 0) == 0) {
            auto parts = split_comma(mod.substr(4));
            if (!parts.empty()) gene_cfg.col_snp = parts[0];
            if (parts.size() > 1) gene_cfg.col_p = parts[1];
          } else if (mod.rfind("snp-id=", 0) == 0) {
            gene_cfg.col_snp = mod.substr(7);
          } else if (mod.rfind("pval=", 0) == 0) {
            gene_cfg.col_p = mod.substr(5);
          } else if (mod.rfind("duplicate=", 0) == 0) {
            gene_cfg.duplicate_mode = mod.substr(10);
          }
        }
      } else if (f.name == "gene-results" && !f.args.empty()) {
        gsa_cfg.gene_results_file = f.args[0];
      } else if (f.name == "gsa-cache" && !f.args.empty()) {
        gsa_cfg.gsa_cache_file = f.args[0];
      } else if (f.name == "gene-covar" && !f.args.empty()) {
        gsa_cfg.gene_covar_file = f.args[0];
        for (size_t i = 1; i < f.args.size(); ++i) {
          const auto& mod = f.args[i];
          if (mod.rfind("missing-genes=", 0) == 0) {
            gsa_cfg.fill_missing_genes = (mod.substr(14) == "fill");
          } else if (mod.rfind("missing-values=", 0) == 0) {
            std::string v = mod.substr(15);
            if (v == "median" || v == "mean" || v == "drop") {
              gsa_cfg.impute_type = v;
            } else {
              gsa_cfg.impute_type = "value";
              gsa_cfg.impute_value = std::atof(v.c_str());
            }
          } else if (mod.rfind("max-miss=", 0) == 0) {
            gsa_cfg.max_miss_prop = std::atof(mod.substr(9).c_str());
          }
        }
      } else if (f.name == "set-annot" && !f.args.empty()) {
        gsa_cfg.set_annot_file = f.args[0];
      } else if (f.name == "model") {
        for (const auto& mod : f.args) {
          auto parse_dir = [](const std::string& v) -> int {
            if (v == "pos" || v == "positive" || v == "greater") return 1;
            if (v == "neg" || v == "negative" || v == "smaller") return -1;
            return 0;
          };
          if (mod.rfind("direction=", 0) == 0) {
            int d = parse_dir(mod.substr(10));
            gsa_cfg.direction_covar = d;
            gsa_cfg.direction_sets = d;
          } else if (mod.rfind("direction-covar=", 0) == 0) {
            gsa_cfg.direction_covar = parse_dir(mod.substr(16));
          } else if (mod.rfind("direction-sets=", 0) == 0) {
            gsa_cfg.direction_sets = parse_dir(mod.substr(15));
          } else if (mod.rfind("condition-residualize=", 0) == 0) {
            gsa_cfg.condition_resid_list = split_comma(mod.substr(22));
            gsa_cfg.residualize_core = true;
          } else if (mod.rfind("condition-hide=", 0) == 0) {
            gsa_cfg.condition_hide_list = split_comma(mod.substr(15));
          } else if (mod.rfind("condition=", 0) == 0) {
            gsa_cfg.condition_list = split_comma(mod.substr(10));
          } else if (mod.rfind("correct=", 0) == 0) {
            auto parts = split_comma(mod.substr(8));
            if (!parts.empty()) {
              gsa_cfg.correct_mode = parts[0];
              for (size_t k = 1; k < parts.size(); ++k) gsa_cfg.correct_list.push_back(parts[k]);
            }
          } else if (mod == "allow-collinear") {
            gsa_cfg.allow_collinear = true;
          }
        }
      } else if (f.name == "settings") {
        for (const auto& mod : f.args) {
          if (mod.rfind("abbreviate=", 0) == 0) {
            gsa_cfg.abbreviate_len = std::atoi(mod.substr(11).c_str());
          }
        }
      }
    }

    annot_cfg.out_prefix = out_prefix;
    cache_cfg.threads = threads;
    gene_cfg.out_prefix = out_prefix;
    gene_cfg.threads = threads;
    gsa_cfg.out_prefix = out_prefix;
    gsa_cfg.threads = threads;

    if (do_annotate) {
      mc::run_annotate(annot_cfg);
    } else if (do_build_cache) {
      mc::build_ld_cache(cache_cfg);
    } else if (!gene_cfg.ld_cache_path.empty() && !gene_cfg.pval_file.empty()) {
      mc::run_gene_analysis_cached(gene_cfg);
    } else if (!gene_cfg.bfile_prefix.empty() && !gene_cfg.pval_file.empty()) {
      // Cold path: build temporary .mldc cache alongside out_prefix and run!
      std::string tmp_cache = out_prefix + ".tmp.mldc";
      cache_cfg.out_cache_path = tmp_cache;
      mc::build_ld_cache(cache_cfg);
      gene_cfg.ld_cache_path = tmp_cache;
      gene_cfg.gene_annot_file.clear();  // already baked into tmp_cache
      mc::run_gene_analysis_cached(gene_cfg);
      std::remove(tmp_cache.c_str());
    } else if (!gsa_cfg.gene_results_file.empty()) {
      mc::run_gsa_batched(gsa_cfg);
    } else {
      print_usage();
      return 1;
    }

    auto t_end = std::chrono::steady_clock::now();
    double elapsed = std::chrono::duration<double>(t_end - t_start).count();
    std::cerr << "[magma-cache] Total wall time: " << elapsed << " s\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "ERROR: " << e.what() << "\n";
    return 1;
  }
}
