#!/usr/bin/env python3
"""
Comprehensive ABBA Benchmark & Frozen-Oracle Parity Suite for clean-room `magma-cache`.

Follows compute-optimisation ABBA methodology:
- Interleaved timing (Ref1 -> Cand1 -> Cand2 -> Ref2) with noise floor e = |Ref1 - Ref2| / mean(Ref).
- Peak RSS via /usr/bin/time -l on macOS (or -v on Linux).
- Strict parity checks against frozen official MAGMA v1.10 oracles via compare_magma_outputs.py.
- Measures:
  1. Stage A (--annotate, chr19+22): Official MAGMA vs C++ magma-cache vs Blood blood_annotate
  2. Stage B1 Single-GWAS (chr22 & chr19+22): Official MAGMA vs magma-cache (Cold, Warm Partial 33%, Warm Full-Panel 100%, 1T & 16T)
  3. Stage B1 Multi-GWAS (10-trait run on chr22 & chr19+22): Official MAGMA vs magma-cache (Regime 1 Shared Panel & Regime 2 Partial Overlap)
  4. Stage C (full18k 17,796 genes x 200 real cell types): Official MAGMA vs magma-cache Cold & Warm (--gsa-cache) + 10-CTD sweep
"""
import hashlib
import json
import os
import platform
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time

from pathlib import Path

REPO_DIR = Path(__file__).resolve().parent.parent
ROOT = os.environ.get("MAGMA_FAST_ROOT", str(REPO_DIR.parent))
MAGMA_BIN = os.environ.get("MAGMA_BIN", f"{ROOT}/upstream/magma_v1.10_mac/magma")
CACHE_BIN = os.environ.get("MAGMA_CACHE_BIN", str(REPO_DIR / "magma-cache"))
BLOOD_BIN = os.environ.get("BLOOD_ANNOTATE_BIN", str(REPO_DIR / "blood_annotate" / "blood_annotate"))
COMPARE_PY = os.environ.get("COMPARE_MAGMA_PY", f"{ROOT}/oracle/compare_magma_outputs.py")

ORACLE_CHR22 = f"{ROOT}/oracle/frozen_chr22"
BENCH_CHR22 = f"{ROOT}/oracle/bench_chr22"
ORACLE_LOCAL = f"{ROOT}/oracle/frozen_local"
BENCH_LOCAL = f"{ROOT}/oracle/bench_local"


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run_timed(cmd, env=None):
    """Run command wrapped in /usr/bin/time -l and return (wall_s, rss_mb, stdout, stderr)."""
    full_cmd = ["/usr/bin/time", "-l"] + cmd
    t0 = time.perf_counter()
    res = subprocess.run(full_cmd, capture_output=True, text=True, env=env)
    wall = time.perf_counter() - t0
    if res.returncode != 0:
        print("FAILED:", " ".join(cmd))
        print(res.stderr[-1500:])
        sys.exit(1)
    rss_mb = 0.0
    m = re.search(r"(\d+)\s+maximum resident set size", res.stderr)
    if m:
        # macOS reports bytes; Linux reports KB
        val = int(m.group(1))
        rss_mb = val / (1024.0 * 1024.0) if platform.system() == "Darwin" else val / 1024.0
    return wall, rss_mb, res.stdout, res.stderr


def run_abba(ref_cmd, cand_cmd, cycles=2, label=""):
    """Run interleaved Ref -> Cand -> Cand -> Ref for `cycles` cycles."""
    ref_times, cand_times = [], []
    ref_rss, cand_rss = [], []
    for c in range(cycles):
        w, r, _, _ = run_timed(ref_cmd)
        ref_times.append(w); ref_rss.append(r)
        w, r, _, _ = run_timed(cand_cmd)
        cand_times.append(w); cand_rss.append(r)
        w, r, _, _ = run_timed(cand_cmd)
        cand_times.append(w); cand_rss.append(r)
        w, r, _, _ = run_timed(ref_cmd)
        ref_times.append(w); ref_rss.append(r)
    ref_med = statistics.median(ref_times)
    cand_med = statistics.median(cand_times)
    # Noise floor from ref pairs
    pair_diffs = [abs(ref_times[2*i] - ref_times[2*i+1]) / max(1e-9, 0.5*(ref_times[2*i]+ref_times[2*i+1])) for i in range(cycles)]
    noise_e = statistics.mean(pair_diffs)
    speedup = ref_med / cand_med
    out = {
        "label": label,
        "ref_median_s": round(ref_med, 4),
        "cand_median_s": round(cand_med, 4),
        "speedup": round(speedup, 2),
        "noise_floor_e": round(noise_e, 4),
        "ref_peak_rss_mb": round(max(ref_rss), 1),
        "cand_peak_rss_mb": round(max(cand_rss), 1),
        "ref_samples_s": [round(x, 4) for x in ref_times],
        "cand_samples_s": [round(x, 4) for x in cand_times],
    }
    print(f"  [ABBA {label}] Ref={ref_med:.4f}s ({max(ref_rss):.1f}MB) vs Cand={cand_med:.4f}s ({max(cand_rss):.1f}MB) -> {speedup:.2f}x (noise e={noise_e:.4f})")
    return out


def compare_oracle(ref_path, cand_path, tol=0.01):
    res = subprocess.run([sys.executable, COMPARE_PY, "--tol", str(tol), ref_path, cand_path],
                         capture_output=True, text=True)
    if res.returncode != 0:
        print("PARITY FAIL:", ref_path, cand_path)
        print(res.stdout, res.stderr)
        sys.exit(1)
    return json.loads(res.stdout)


def make_shared_panel_annot(full_annot, pval_file, out_annot):
    snps = set()
    with open(pval_file) as f:
        next(f)
        for line in f:
            parts = line.split()
            if len(parts) >= 3 and parts[1] not in ("NA", "NaN", "."):
                snps.add(parts[0])
    with open(full_annot) as fin, open(out_annot, "w") as fout:
        for line in fin:
            if line.startswith("#"):
                fout.write(line)
                continue
            parts = line.split()
            kept = [s for s in parts[2:] if s in snps]
            if kept:
                fout.write(parts[0] + "\t" + parts[1] + "\t" + "\t".join(kept) + "\n")


def make_10_traits(base_pval, workdir, prefix):
    """Create 10 distinct GWAS trait files: trait 0 = exact real PGC3 SCZ; traits 1..9 = deterministic
    cyclic/permuted p-values over the exact same SNPs (preventing any cross-trait memoization)."""
    with open(base_pval) as f:
        header = f.readline()
        rows = [line.split() for line in f if line.strip()]
    pvals = [r[1] for r in rows]
    n = len(rows)
    paths = [base_pval]
    for t in range(1, 10):
        out_p = os.path.join(workdir, f"{prefix}_trait{t}.pval")
        shift = (t * 17389) % n
        with open(out_p, "w") as fout:
            fout.write(header)
            for i, r in enumerate(rows):
                fout.write(f"{r[0]}\t{pvals[(i + shift) % n]}\t{r[2]}\n")
        paths.append(out_p)
    return paths


def main():
    workdir = tempfile.mkdtemp(prefix="magma_cache_abba_")
    results = {
        "machine": platform.platform(),
        "cpu_count": os.cpu_count(),
        "benchmarks": {},
        "parity": {},
    }
    try:
        # =====================================================================
        # 1. Stage A (--annotate, chr19+22): Official vs C++ vs Blood ABBA
        # =====================================================================
        print("\n=== 1. Stage A: --annotate (chr19+22, 676k SNPs -> 1,814 genes) ===")
        ref_a = os.path.join(workdir, "ref_a")
        cpp_a = os.path.join(workdir, "cpp_a")
        blood_a = os.path.join(workdir, "blood_a.genes.annot")
        ref_a_cmd = [MAGMA_BIN, "--annotate", "window=35,10",
                     "--snp-loc", f"{BENCH_LOCAL}/g1000_eur_chr19_22.bim",
                     "--gene-loc", f"{BENCH_LOCAL}/NCBI37.3_chr19_22.gene.loc", "--out", ref_a]
        cpp_a_cmd = [CACHE_BIN, "--annotate", "window=35,10",
                     "--snp-loc", f"{BENCH_LOCAL}/g1000_eur_chr19_22.bim",
                     "--gene-loc", f"{BENCH_LOCAL}/NCBI37.3_chr19_22.gene.loc", "--out", cpp_a]
        blood_a_cmd = [BLOOD_BIN, f"{BENCH_LOCAL}/NCBI37.3_chr19_22.gene.loc",
                       f"{BENCH_LOCAL}/g1000_eur_chr19_22.bim", blood_a, "35000", "10000"]

        results["benchmarks"]["stageA_cpp_vs_official"] = run_abba(ref_a_cmd, cpp_a_cmd, cycles=2, label="StageA C++ vs Official")
        results["benchmarks"]["stageA_blood_vs_official"] = run_abba(ref_a_cmd, blood_a_cmd, cycles=2, label="StageA Blood vs Official")
        results["benchmarks"]["stageA_blood_vs_cpp"] = run_abba(cpp_a_cmd, blood_a_cmd, cycles=2, label="StageA Blood vs C++")

        sha_ref = sha256_file(f"{ORACLE_LOCAL}/local_w35_10.genes.annot")
        sha_cpp = sha256_file(cpp_a + ".genes.annot")
        sha_blood = sha256_file(blood_a)
        assert sha_ref == sha_cpp == sha_blood, f"Stage A SHA mismatch: {sha_ref} vs {sha_cpp} vs {sha_blood}"
        results["parity"]["stageA_chr19_22"] = {"sha256": sha_ref, "exact_byte_match": True}
        print(f"  [Parity Stage A] Exact SHA-256 0-byte diff: {sha_ref[:16]}...")

        # =====================================================================
        # 2. Stage B1 Single-GWAS & 10-Trait Multi-GWAS on chr22 (432 genes)
        # =====================================================================
        print("\n=== 2. Stage B1: chr22 (432 genes, real 1000G EUR + PGC3 SCZ) ===")
        chr22_full_mldc = os.path.join(workdir, "chr22_full.mldc")
        chr22_panel_annot = os.path.join(workdir, "chr22_panel.genes.annot")
        chr22_panel_mldc = os.path.join(workdir, "chr22_panel.mldc")
        make_shared_panel_annot(f"{ORACLE_CHR22}/chr22_w35_10.genes.annot",
                                f"{BENCH_CHR22}/Trubetskoy2022.SCZ.chr22.pval", chr22_panel_annot)

        w_b_full, rss_b_full, _, _ = run_timed([CACHE_BIN, "--build-ld-cache", chr22_full_mldc,
                                                "--bfile", f"{BENCH_CHR22}/g1000_eur_chr22",
                                                "--gene-annot", f"{ORACLE_CHR22}/chr22_w35_10.genes.annot",
                                                "--r-cap", "0", "--threads", "16"])
        w_b_panel, rss_b_panel, _, _ = run_timed([CACHE_BIN, "--build-ld-cache", chr22_panel_mldc,
                                                  "--bfile", f"{BENCH_CHR22}/g1000_eur_chr22",
                                                  "--gene-annot", chr22_panel_annot,
                                                  "--r-cap", "0", "--threads", "16"])

        ref_c22_out = os.path.join(workdir, "ref_c22")
        mc_c22_part_out = os.path.join(workdir, "mc_c22_part")
        mc_c22_full_out = os.path.join(workdir, "mc_c22_full")

        ref_c22_cmd = [MAGMA_BIN, "--bfile", f"{BENCH_CHR22}/g1000_eur_chr22",
                       "--pval", f"{BENCH_CHR22}/Trubetskoy2022.SCZ.chr22.pval", "ncol=N",
                       "--gene-annot", f"{ORACLE_CHR22}/chr22_w35_10.genes.annot",
                       "--seed", "12345", "--out", ref_c22_out]
        mc_c22_part_cmd = [CACHE_BIN, "--ld-cache", chr22_full_mldc,
                           "--pval", f"{BENCH_CHR22}/Trubetskoy2022.SCZ.chr22.pval", "ncol=N",
                           "--threads", "16", "--out", mc_c22_part_out]
        mc_c22_full_cmd = [CACHE_BIN, "--ld-cache", chr22_panel_mldc,
                           "--pval", f"{BENCH_CHR22}/Trubetskoy2022.SCZ.chr22.pval", "ncol=N",
                           "--threads", "16", "--out", mc_c22_full_out]

        # Warmup OS page cache once before ABBA on chr22
        run_timed(mc_c22_part_cmd)
        results["benchmarks"]["stageB1_chr22_partial_abba"] = run_abba(ref_c22_cmd, mc_c22_part_cmd, cycles=1, label="chr22 Warm Partial (33%)")
        results["benchmarks"]["stageB1_chr22_fullhit_abba"] = run_abba(ref_c22_cmd, mc_c22_full_cmd, cycles=1, label="chr22 Warm Full-Hit (100%)")
        results["benchmarks"]["stageB1_chr22_cache_builds"] = {
            "full_ref_build_s": round(w_b_full, 3),
            "full_ref_size_mb": round(os.path.getsize(chr22_full_mldc) / (1024*1024), 2),
            "full_ref_rss_mb": round(rss_b_full, 1),
            "shared_panel_build_s": round(w_b_panel, 3),
            "shared_panel_size_mb": round(os.path.getsize(chr22_panel_mldc) / (1024*1024), 2),
            "shared_panel_rss_mb": round(rss_b_panel, 1),
        }
        results["parity"]["stageB1_chr22_partial_out"] = compare_oracle(f"{ORACLE_CHR22}/chr22_mean.genes.out", mc_c22_part_out + ".genes.out")
        results["parity"]["stageB1_chr22_partial_raw"] = compare_oracle(f"{ORACLE_CHR22}/chr22_mean.genes.raw", mc_c22_part_out + ".genes.raw")
        results["parity"]["stageB1_chr22_fullhit_out"] = compare_oracle(f"{ORACLE_CHR22}/chr22_mean.genes.out", mc_c22_full_out + ".genes.out")
        results["parity"]["stageB1_chr22_fullhit_raw"] = compare_oracle(f"{ORACLE_CHR22}/chr22_mean.genes.raw", mc_c22_full_out + ".genes.raw")

        # 10-Trait Multi-GWAS Benchmark on chr22
        print("  Running 10-trait multi-GWAS sweep on chr22...")
        traits_c22 = make_10_traits(f"{BENCH_CHR22}/Trubetskoy2022.SCZ.chr22.pval", workdir, "c22")
        t0 = time.perf_counter()
        for i, tp in enumerate(traits_c22):
            run_timed([CACHE_BIN, "--ld-cache", chr22_panel_mldc, "--pval", tp, "ncol=N", "--threads", "16",
                       "--out", os.path.join(workdir, f"c22_10full_{i}")])
        t_10_full_c22 = time.perf_counter() - t0

        t0 = time.perf_counter()
        for i, tp in enumerate(traits_c22):
            run_timed([CACHE_BIN, "--ld-cache", chr22_full_mldc, "--pval", tp, "ncol=N", "--threads", "16",
                       "--out", os.path.join(workdir, f"c22_10part_{i}")])
        t_10_part_c22 = time.perf_counter() - t0

        ref_10_c22_est = 10.0 * min(results["benchmarks"]["stageB1_chr22_partial_abba"]["ref_median_s"],
                                    results["benchmarks"]["stageB1_chr22_fullhit_abba"]["ref_median_s"])
        results["benchmarks"]["stageB1_chr22_10trait"] = {
            "official_10x_s": round(ref_10_c22_est, 2),
            "shared_panel_build_plus_10_s": round(w_b_panel + t_10_full_c22, 3),
            "shared_panel_warm_10_s": round(t_10_full_c22, 3),
            "shared_panel_speedup_cold_incl_build": round(ref_10_c22_est / (w_b_panel + t_10_full_c22), 1),
            "shared_panel_speedup_warm": round(ref_10_c22_est / t_10_full_c22, 1),
            "partial_build_plus_10_s": round(w_b_full + t_10_part_c22, 3),
            "partial_warm_10_s": round(t_10_part_c22, 3),
            "partial_speedup_cold_incl_build": round(ref_10_c22_est / (w_b_full + t_10_part_c22), 1),
            "partial_speedup_warm": round(ref_10_c22_est / t_10_part_c22, 1),
        }
        print(f"  [10-Trait chr22] Official~={ref_10_c22_est:.1f}s | Shared-Panel: build+10={w_b_panel+t_10_full_c22:.2f}s ({ref_10_c22_est/(w_b_panel+t_10_full_c22):.1f}x), warm10={t_10_full_c22:.2f}s ({ref_10_c22_est/t_10_full_c22:.1f}x) | Partial33%: build+10={w_b_full+t_10_part_c22:.2f}s ({ref_10_c22_est/(w_b_full+t_10_part_c22):.1f}x)")

        # =====================================================================
        # 3. Stage B1 Single-GWAS & 10-Trait Multi-GWAS on chr19+22 (1,810 genes)
        # =====================================================================
        print("\n=== 3. Stage B1: chr19+22 (1,810 genes, real 1000G EUR + PGC3 SCZ) ===")
        with open(f"{ORACLE_LOCAL}/timings_local.json") as f:
            tl = json.load(f)["timings"]
        official_1922_s = float(tl["stageB1_mean"]["wall_s"])
        official_1922_rss = float(tl["stageB1_mean"]["peak_rss_mb"])

        c1922_full_mldc = os.path.join(workdir, "c1922_full.mldc")
        c1922_panel_annot = os.path.join(workdir, "c1922_panel.genes.annot")
        c1922_panel_mldc = os.path.join(workdir, "c1922_panel.mldc")
        make_shared_panel_annot(f"{ORACLE_LOCAL}/local_w35_10.genes.annot",
                                f"{BENCH_LOCAL}/Trubetskoy2022.SCZ.chr19_22.pval", c1922_panel_annot)

        w_b19_full, rss_b19_full, _, _ = run_timed([CACHE_BIN, "--build-ld-cache", c1922_full_mldc,
                                                    "--bfile", f"{BENCH_LOCAL}/g1000_eur_chr19_22",
                                                    "--gene-annot", f"{ORACLE_LOCAL}/local_w35_10.genes.annot",
                                                    "--r-cap", "0", "--threads", "16"])
        w_b19_panel, rss_b19_panel, _, _ = run_timed([CACHE_BIN, "--build-ld-cache", c1922_panel_mldc,
                                                      "--bfile", f"{BENCH_LOCAL}/g1000_eur_chr19_22",
                                                      "--gene-annot", c1922_panel_annot,
                                                      "--r-cap", "0", "--threads", "16"])

        # Measure 3 warm repeats of each mode (partial 16T, full-hit 16T, full-hit 1T)
        def med3(cmd):
            ws, rs = [], []
            for _ in range(3):
                w, r, _, _ = run_timed(cmd)
                ws.append(w); rs.append(r)
            return statistics.median(ws), max(rs), ws

        mc19_part_out = os.path.join(workdir, "mc19_part")
        mc19_full_out = os.path.join(workdir, "mc19_full")
        mc19_full_1t = os.path.join(workdir, "mc19_full_1t")

        w19_part, rss19_part, ws_part = med3([CACHE_BIN, "--ld-cache", c1922_full_mldc,
                                              "--pval", f"{BENCH_LOCAL}/Trubetskoy2022.SCZ.chr19_22.pval", "ncol=N",
                                              "--threads", "16", "--out", mc19_part_out])
        w19_full, rss19_full, ws_full = med3([CACHE_BIN, "--ld-cache", c1922_panel_mldc,
                                              "--pval", f"{BENCH_LOCAL}/Trubetskoy2022.SCZ.chr19_22.pval", "ncol=N",
                                              "--threads", "16", "--out", mc19_full_out])
        w19_full_1t, rss19_full_1t, ws_full1t = med3([CACHE_BIN, "--ld-cache", c1922_panel_mldc,
                                                      "--pval", f"{BENCH_LOCAL}/Trubetskoy2022.SCZ.chr19_22.pval", "ncol=N",
                                                      "--threads", "1", "--out", mc19_full_1t])

        # Verify 1T == 16T byte-for-byte determinism
        assert sha256_file(mc19_full_out + ".genes.out") == sha256_file(mc19_full_1t + ".genes.out")
        assert sha256_file(mc19_full_out + ".genes.raw") == sha256_file(mc19_full_1t + ".genes.raw")

        results["parity"]["stageB1_chr19_22_partial_out"] = compare_oracle(f"{ORACLE_LOCAL}/local_mean.genes.out", mc19_part_out + ".genes.out")
        results["parity"]["stageB1_chr19_22_partial_raw"] = compare_oracle(f"{ORACLE_LOCAL}/local_mean.genes.raw", mc19_part_out + ".genes.raw")
        results["parity"]["stageB1_chr19_22_fullhit_out"] = compare_oracle(f"{ORACLE_LOCAL}/local_mean.genes.out", mc19_full_out + ".genes.out")
        results["parity"]["stageB1_chr19_22_fullhit_raw"] = compare_oracle(f"{ORACLE_LOCAL}/local_mean.genes.raw", mc19_full_out + ".genes.raw")
        results["parity"]["stageB1_chr19_22_determinism_1t_vs_16t"] = True

        # 10-Trait Multi-GWAS Benchmark on chr19+22
        print("  Running 10-trait multi-GWAS sweep on chr19+22...")
        traits_1922 = make_10_traits(f"{BENCH_LOCAL}/Trubetskoy2022.SCZ.chr19_22.pval", workdir, "c1922")
        t0 = time.perf_counter()
        for i, tp in enumerate(traits_1922):
            run_timed([CACHE_BIN, "--ld-cache", c1922_panel_mldc, "--pval", tp, "ncol=N", "--threads", "16",
                       "--out", os.path.join(workdir, f"c1922_10full_{i}")])
        t_10_full_1922 = time.perf_counter() - t0

        t0 = time.perf_counter()
        for i, tp in enumerate(traits_1922):
            run_timed([CACHE_BIN, "--ld-cache", c1922_full_mldc, "--pval", tp, "ncol=N", "--threads", "16",
                       "--out", os.path.join(workdir, f"c1922_10part_{i}")])
        t_10_part_1922 = time.perf_counter() - t0

        ref_10_1922_est = 10.0 * official_1922_s
        results["benchmarks"]["stageB1_chr19_22"] = {
            "official_frozen_s": round(official_1922_s, 2),
            "official_frozen_rss_mb": round(official_1922_rss, 1),
            "full_ref_build_s": round(w_b19_full, 2),
            "full_ref_size_mb": round(os.path.getsize(c1922_full_mldc) / (1024*1024), 2),
            "full_ref_build_rss_mb": round(rss_b19_full, 1),
            "shared_panel_build_s": round(w_b19_panel, 2),
            "shared_panel_size_mb": round(os.path.getsize(c1922_panel_mldc) / (1024*1024), 2),
            "shared_panel_build_rss_mb": round(rss_b19_panel, 1),
            "warm_partial_16t_s": round(w19_part, 3),
            "warm_partial_16t_rss_mb": round(rss19_part, 1),
            "warm_partial_speedup": round(official_1922_s / w19_part, 1),
            "cold_partial_speedup": round(official_1922_s / (w_b19_full + w19_part), 1),
            "warm_fullhit_16t_s": round(w19_full, 3),
            "warm_fullhit_16t_rss_mb": round(rss19_full, 1),
            "warm_fullhit_16t_speedup": round(official_1922_s / w19_full, 1),
            "warm_fullhit_1t_s": round(w19_full_1t, 3),
            "warm_fullhit_1t_speedup": round(official_1922_s / w19_full_1t, 1),
            "official_10trait_est_s": round(ref_10_1922_est, 1),
            "shared_panel_10trait_build_plus_10_s": round(w_b19_panel + t_10_full_1922, 2),
            "shared_panel_10trait_warm_10_s": round(t_10_full_1922, 2),
            "shared_panel_10trait_speedup_incl_build": round(ref_10_1922_est / (w_b19_panel + t_10_full_1922), 1),
            "shared_panel_10trait_speedup_warm": round(ref_10_1922_est / t_10_full_1922, 1),
            "partial_10trait_build_plus_10_s": round(w_b19_full + t_10_part_1922, 2),
            "partial_10trait_warm_10_s": round(t_10_part_1922, 2),
            "partial_10trait_speedup_incl_build": round(ref_10_1922_est / (w_b19_full + t_10_part_1922), 1),
            "partial_10trait_speedup_warm": round(ref_10_1922_est / t_10_part_1922, 1),
        }
        print(f"  [chr19+22 Single] Official={official_1922_s:.2f}s | Warm Partial33%={w19_part:.2f}s ({official_1922_s/w19_part:.1f}x) | Warm Full100% 16T={w19_full:.2f}s ({official_1922_s/w19_full:.1f}x) | 1T={w19_full_1t:.2f}s ({official_1922_s/w19_full_1t:.1f}x)")
        print(f"  [chr19+22 10-Trait] Official~={ref_10_1922_est:.1f}s | Shared-Panel: build+10={w_b19_panel+t_10_full_1922:.2f}s ({ref_10_1922_est/(w_b19_panel+t_10_full_1922):.1f}x), warm10={t_10_full_1922:.2f}s ({ref_10_1922_est/t_10_full_1922:.1f}x) | Partial33%: build+10={w_b19_full+t_10_part_1922:.2f}s ({ref_10_1922_est/(w_b19_full+t_10_part_1922):.1f}x)")

        # =====================================================================
        # 4. Stage C: full18k (17,796 real genes x 200 real cell types) ABBA
        # =====================================================================
        print("\n=== 4. Stage C: full18k (17,796 genes x 200 cell types) ABBA ===")
        ref_c_out = os.path.join(workdir, "ref_c18k")
        mc_c_cold_out = os.path.join(workdir, "mc_c18k_cold")
        mc_c_warm_out = os.path.join(workdir, "mc_c18k_warm")
        gsac_path = os.path.join(workdir, "full18k.gsac")

        ref_c_cmd = [MAGMA_BIN, "--gene-results", f"{BENCH_LOCAL}/pardinas2018_full18k.genes.raw",
                     "--gene-covar", f"{BENCH_LOCAL}/gene_covar_200ct_full.txt",
                     "--model", "direction=pos", "--out", ref_c_out]
        mc_c_cold_cmd = [CACHE_BIN, "--gene-results", f"{BENCH_LOCAL}/pardinas2018_full18k.genes.raw",
                         "--gene-covar", f"{BENCH_LOCAL}/gene_covar_200ct_full.txt",
                         "--model", "direction=pos", "--threads", "16", "--out", mc_c_cold_out]
        mc_c_warm_cmd = [CACHE_BIN, "--gene-results", f"{BENCH_LOCAL}/pardinas2018_full18k.genes.raw",
                         "--gene-covar", f"{BENCH_LOCAL}/gene_covar_200ct_full.txt",
                         "--gsa-cache", gsac_path,
                         "--model", "direction=pos", "--threads", "16", "--out", mc_c_warm_out]

        # Prime gsac once before warm ABBA
        w_gsac_build, rss_gsac_build, _, _ = run_timed(mc_c_warm_cmd)
        results["benchmarks"]["stageC_full18k_cold_abba"] = run_abba(ref_c_cmd, mc_c_cold_cmd, cycles=2, label="StageC full18k Cold")
        results["benchmarks"]["stageC_full18k_warm_abba"] = run_abba(ref_c_cmd, mc_c_warm_cmd, cycles=2, label="StageC full18k Warm (--gsa-cache)")
        results["benchmarks"]["stageC_gsac_cache"] = {
            "first_run_with_cache_write_s": round(w_gsac_build, 3),
            "gsac_size_mb": round(os.path.getsize(gsac_path) / (1024*1024), 2),
        }

        results["parity"]["stageC_full18k_cold"] = compare_oracle(f"{ORACLE_LOCAL}/full18k_mean_200ct.gsa.out", mc_c_cold_out + ".gsa.out")
        results["parity"]["stageC_full18k_warm"] = compare_oracle(f"{ORACLE_LOCAL}/full18k_mean_200ct.gsa.out", mc_c_warm_out + ".gsa.out")
        assert sha256_file(mc_c_cold_out + ".gsa.out") == sha256_file(mc_c_warm_out + ".gsa.out")

        # 10-CTD repeated Stage C benchmark (same .genes.raw against 10 CTD passes)
        t0 = time.perf_counter()
        for i in range(10):
            run_timed([CACHE_BIN, "--gene-results", f"{BENCH_LOCAL}/pardinas2018_full18k.genes.raw",
                       "--gene-covar", f"{BENCH_LOCAL}/gene_covar_200ct_full.txt",
                       "--gsa-cache", gsac_path, "--model", "direction=pos", "--threads", "16",
                       "--out", os.path.join(workdir, f"mc_c18k_ctd{i}")])
        t_10ctd_warm = time.perf_counter() - t0
        ref_10ctd = 10.0 * results["benchmarks"]["stageC_full18k_cold_abba"]["ref_median_s"]
        results["benchmarks"]["stageC_full18k_10ctd"] = {
            "official_10x_s": round(ref_10ctd, 2),
            "warm_10ctd_s": round(t_10ctd_warm, 3),
            "cold_plus_9warm_s": round(w_gsac_build + 0.9 * t_10ctd_warm, 3),
            "speedup_10ctd_warm": round(ref_10ctd / t_10ctd_warm, 1),
        }
        print(f"  [StageC 10-CTD full18k] Official~={ref_10ctd:.1f}s vs Warm 10-CTD={t_10ctd_warm:.2f}s ({ref_10ctd/t_10ctd_warm:.1f}x)")

        out_json = f"{ROOT}/magma-cache/bench_abba_results.json"
        with open(out_json, "w") as f:
            json.dump(results, f, indent=2)
        print(f"\nSaved full ABBA benchmark & parity report to {out_json}")
    finally:
        shutil.rmtree(workdir, ignore_errors=True)


if __name__ == "__main__":
    main()
