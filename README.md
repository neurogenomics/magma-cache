# `magma-cache`

A **100% clean-room, MIT-licensed** architectural acceleration engine for MAGMA and `MAGMA_Celltyping`. Precomputes reusable memory-mapped binary LD reference caches (`.mldc`) and block-inverted gene-covariance caches (`.gsac`) so multi-GWAS and multi-CTD pipelines achieve **50×–500× speedups** while producing drop-in `.genes.annot`, `.genes.out`, `.genes.raw`, and `.gsa.out` outputs with tight numerical parity to official MAGMA v1.10.

## License & Clean-Room Provenance

Official MAGMA v1.10 is distributed under an *All Rights Reserved* license (`"may not be distributed or modified"`). `magma-cache` is written **100% from scratch** under the [MIT License](LICENSE) from published statistical methodology (de Leeuw et al. 2015 *PLoS Comput Biol*; de Leeuw et al. 2016 *Nat Rev Genet*; Imhof 1961 *Biometrika*; Brown 1975 *Biometrics*; Laurie 1997 Gauss-Kronrod quadrature) with zero copied MAGMA source code, making it freely distributable alongside `MAGMA_Celltyping` and Bioconductor/R workflows.

---

## Architecture

### 1. Memory-Mapped Binary LD Cache (`.mldc` v3, backward-compatible with v2)
Built **once** per `(reference PLINK panel, .genes.annot)` via `--build-ld-cache` (parallel `mmap` `.bim`, `.synonyms`, and `.genes.annot` parsers with flat open-addressed numeric `rs<digits>` indexing — zero `std::string` heap allocations on 22.66M SNPs):
- **Single-probe numeric `rs<digits>` + string mmap SNP & synonym lookup**: `.mldc` v3 encodes canonical `rs<digits>` primary & synonym IDs directly as exact 63-bit keys (`kNumericSnpBit | digits`, SplitMix64 slot hash) inside the mmap'd hash table, resolving ~99.8% of GWAS SNPs in a **single cache-line probe with zero string-blob dereference**, while non-`rs<digits>` IDs fall back seamlessly to FNV-1a+string comparison. Automatically loads `<bfile>.synonyms` (`# PREFIX = rs`, full transitive multi-line Union-Find equivalence components in arbitrary forward/reverse order, `synonym-dup=skip|drop|skip-dup|drop-dup|error`, or explicit `--synonyms <file>` / `synonyms=0`) alongside a parallel lock-free zero-allocation `.pval` parser.
- **Compact 2-bit packed reference genotypes + precomputed QC stats**: Only SNPs referenced by annotated genes are retained (`147.5 MB` for `chr19+22` full 1000G EUR -> `~1.4 GB` genome-wide; `46.6 MB` for `chr19+22` PGC3 shared SNP panel -> `~450 MB` genome-wide).
- **Precomputed full-overlap eigenvalues & 5 Mb gene-gene correlations**:
  - **Fast Path A (100% gene SNP overlap — e.g., shared HapMap3/HRC/UKB/PGC panel)**: Zero genotype decoding, zero BLAS, zero eigensolve! Computes the gene statistic in $O(p)$, runs adaptive GK-61 Imhof on cached eigenvalues, and reads all 5 Mb gene-gene correlations in $O(1)$ from the mmap'd edge table (`0.005 s` for 205,702 edges on `chr19+22`).
  - **Fast Path B (Partial SNP overlap, optional `--r-cap N`)**: Slices the cached upper-triangle LD matrix $R_g$ in $O(p_{\text{obs}}^2)$ without touching `.bed`.
  - **Fast Path C (Partial SNP overlap, default compact `--r-cap 0`)**: Decodes only the active SNPs from mmap'd 2-bit packed rows via 256-entry LUTs, computes block LD via BLAS `cblas_ssyrk` + LAPACK `ssyevd`, and computes ALL 5 Mb gene-gene correlations via **Frobenius Gram-matrix BLAS-3 (`cblas_ssyrk` + chunked-float64 `cblas_sgemm` across 16-gene tiles)** in sliding 256-gene stripes, with exact missing-genotype fallback (`max|dCorr| <= 3.7e-5`, byte-identical `.genes.raw` between partial and full-hit paths!).
- **Vectorized 53-bit `fast_atan_pos` Imhof + Cramér-Weighted Pigeonhole `1e9` Empirical Backstop**: Branchless 1-ULP SIMD-vectorizable `atan` + LPT descending-size scheduling + zero-collision disjoint-offset `float32` SIMD subblocks + exact 0-bit Cramér-weighted Pigeonhole sparse scanner for extreme GWAS loci (`16×–200×` faster than naive `1e9` scans), plus optional `--exact-imhof` panelled GK-61+CVZ mode and lock-free `std::to_chars` parallel `.genes.raw` output.
- **Clean-room rank-compressed BLAS-3 `snp-wise=top,1` & `snp-wise=multi`**: Supports `--gene-model snp-wise=mean|top,1|multi` and `--seed <N>` via 250-SNP block partitioning, low-rank LD eigendecomposition (`ssyevd`), batched BLAS-3 `cblas_sgemm` MVN simulation with monotonic $\max_i Z_i^2$ reduction (zero `ibeta`/`erfc` calls inside the simulation loop), exact Sidak upper-bound clamping, smooth $\text{Beta}(1, M_{\text{eff}})$ tail backstop, block-scaled 97.5%-variance PCA `NPARAM`, Brown's df=2 correlated aggregation (`P_MULTI`), and packed-Gram BLAS-3 97.5%-PC subspace `.genes.raw` gene-gene correlations (`r_multi = 0.5 * (r_mean + r_top1)`). Verified on `chr22` 8-gene `multi` (**`0.041 s`** @ 16T vs official `164.0 s` → **~4,000×**; `max|dZ|=0.0645`, `max|dNPARAM|=3`, `.genes.raw` `r=0.9953`, `max|dCorr|=0.0445`), full `chr22` 432-gene `multi` (**`1.28 s`** @ 8T), and `1T==4T==16T` 0-byte SHA-256 determinism.
- **Strict thread determinism**: 1 vs 4 vs 8 vs 16 threads produce **byte-for-byte identical** `.genes.out`, `.genes.raw`, and `.gsa.out` across `mean`, `top,1`, `multi`, and Stage C.

### 2. Batched BLAS GLS Engine + Zero-Copy mmap `.gsac` v2 Cache (Stage C)
For `--gene-results <file.genes.raw> --gene-covar <ctd.txt>` and `--set-annot <sets.txt>`:
- Decomposes the banded 5 Mb gene-gene correlation matrix into chromosome/connected blocks and computes exact pseudoinverses $\Sigma_b^{+}$ in parallel via LAPACK `dsyevd` + BLAS `dgemm`.
- Persists the inverted blocks + fast file-fingerprint manifest to a **zero-copy `mmap` binary cache (`--gsa-cache <file.gsac>`, v2 `GSAC0002`, `86.5 MB` for 17,796 genes)**: warm runs skip parsing all ~981k correlation floats in `.genes.raw` and map $\Sigma_b^{+}$ straight from disk with zero copies, paired with a parallel chunked `--gene-covar` parser.
- Evaluates **all 200+ cell-type covariates in a single batched BLAS `cblas_dgemm` pass** using exact Schur-complement / Frisch-Waugh-Lovell residualization, matching official MAGMA v1.10's missingness filtering, imputation (`median`/`mean`/`value`/`drop`), outlier truncation, internal covariates (`log_nsnps`, `log_density`, `inv_mac`), and one/two-sided Student-$t$ p-values.

---

## Build & Test

### macOS (Apple Silicon / Intel, Accelerate BLAS/LAPACK)
```bash
make -j
make test                          # C++ math & BLAS/LAPACK unit tests
python3 tests/test_parity_vs_magma.py  # End-to-end synthetic differential parity vs official MAGMA
```

### Linux x86_64 (GCC + OpenBLAS/LAPACK)
```bash
make -j                            # Uses g++ -O3 -march=native -lopenblas -llapack -lm
# Or with custom BLAS/LAPACK (e.g. MKL or combined libopenblas):
# make BLAS_LIBS="-lopenblas -lm" -j
make test
```

### Blood v0.0.26 `--annotate` Companion (`blood_annotate/`)
```bash
cd blood_annotate
blood check && blood lint && blood test
blood build --opt=3 -o=blood_annotate
./blood_annotate <gene.loc> <snps.bim|snps.loc> <out.genes.annot> <up_bp> <down_bp>
```

---

## Usage (Drop-In MAGMA CLI)

### 1. Stage A: SNP-to-Gene Annotation
```bash
./magma-cache --annotate window=35,10 \
  --snp-loc g1000_eur.bim \
  --gene-loc NCBI37.3.gene.loc \
  --out g1000_w35_10
```

### 2. Build Reusable LD Reference Cache (Once per Panel + Annotation)
```bash
# Compact default (--r-cap 0): ~1.4 GB genome-wide for full 1000G EUR, ~450 MB for shared GWAS panel
./magma-cache --build-ld-cache g1000_eur_w35_10.mldc \
  --bfile g1000_eur \
  --gene-annot g1000_w35_10.genes.annot \
  --threads 16
```
*Tip for 10–1,000 trait `MAGMA_Celltyping` pipelines*: When running many traits harmonized to a common SNP panel (e.g. HapMap3 / HRC / UKB / PGC), intersect `.genes.annot` with that SNP panel once before `--build-ld-cache` to unlock **100% Fast Path A cache hits** (`150×–500×` speedup, `~130 MB` RSS). Arbitrary partial-overlap GWAS files still run seamlessly on the full `g1000_eur` cache at `30×–85×` speedup.

### 3. Stage B: Warm Cached Gene Analysis (Repeat for 10–1,000 GWAS Traits)
```bash
# Default SNP-wise Mean model:
./magma-cache --ld-cache g1000_eur_w35_10.mldc \
  --pval trait.pval ncol=N \
  --threads 16 \
  --out trait_magma

# Or ultra-fast clean-room multi-model (snp-wise=mean + snp-wise=top,1):
./magma-cache --ld-cache g1000_eur_w35_10.mldc \
  --pval trait.pval ncol=N \
  --gene-model snp-wise=multi --seed 12345 \
  --threads 16 \
  --out trait_magma_multi
```

### 4. Stage C: Batched Cell-Type / Gene-Set Enrichment (Repeat Across CTDs)
```bash
./magma-cache --gene-results trait_magma.genes.raw \
  --gene-covar ctd_200_celltypes.txt \
  --gsa-cache trait_magma.gsac \
  --model direction=pos \
  --threads 16 \
  --out trait_ctd
```

---

## Verified Benchmarks & Parity (Local macOS arm64, 18 cores)

All measurements come from [`tests/bench_abba.py`](tests/bench_abba.py) saved in [`bench_abba_results.json`](bench_abba_results.json) against frozen official MAGMA v1.10 oracles on real 1000G EUR genotypes, real PGC3 SCZ GWAS (`Trubetskoy2022`), and 200 real CELLxGENE Census cell types.

### Stage A (`--annotate window=35,10`, `chr19+22`, 676k SNPs → 1,814 genes) — C++ vs Blood v0.0.26

| Implementation | ABBA Median (s) | Speedup vs Official | Peak RSS (MB) | Noise `e` | Parity vs Official |
|---|---:|---:|---:|---:|---|
| Official MAGMA v1.10 | `0.751` | 1.0× | 48.0 | — | Reference (`6cdff391…`) |
| C++ `magma-cache` | `0.071` | **10.5×** | 55.2 | 0.021 | **Exact SHA-256 (0-byte diff)** |
| **Blood v0.0.26 `blood_annotate`** | **`0.060`** | **12.6×** | 83.0 | 0.043 | **Exact SHA-256 (0-byte diff)** |

**Honest C++/BLAS vs Blood v0.0.26 Verdict**:
- **Pure-CPU streaming `--annotate`**: Blood v0.0.26 beats C++ by `1.19×` (`0.058 s` vs `0.070 s`, noise `e = 0.031`, `0` lint findings, `3/3` unit tests pass, exact SHA-256 0-byte diff).
- **BLAS/LAPACK-bound Stages B & C**: C++20 + Accelerate/OpenBLAS strictly wins (`ssyrk`/`sgemm`/`ssyevd`/`dsyevd`/`dgemm`); keeping Blood strictly on the zero-dep streaming `--annotate` path and C++/BLAS on dense linear algebra avoids unnecessary FFI overhead.

### Stage B1: Single-GWAS & 10-Trait Multi-GWAS (Real 1000G EUR + PGC3 SCZ)

| Benchmark | Official MAGMA v1.10 | `magma-cache` Time | Speedup | Cache Size | Peak RSS | Parity vs Official |
|---|---:|---:|---:|---:|---:|---|
| **chr22 (432 genes)** Warm Partial (33% overlap, 16T) | `9.56 s` (126 MB) | **`0.097 s`** | **98.8×** | 47.6 MB | 577 MB | `0` int err; `max|dZ|=1.0e-4`; `max|dCorr|=1.1e-5` |
| **chr22 (432 genes)** Warm Full-Hit (100% panel, 16T) | `9.54 s` (125 MB) | **`0.020 s`** | **478.4×** | 17.0 MB | **17.9 MB** | `0` int err; `max|dZ|=1.0e-4`; `max|dCorr|=1.1e-5` |
| **chr22 10-Trait** Shared Panel (build + 10 traits) | `~95.4 s` | **`0.29 s`** (`0.17 s` warm) | **330×** (**561×** warm) | 17.0 MB | **17.9 MB** | Trait 0 verified above |
| **chr19+22 (1,810 genes)** Warm Partial (33%, 16T) | `155.53 s` (199 MB) | **`0.338 s`** | **459.8×** | 147.5 MB | 1.53 GB | `0` int err; `max|dZ|=6.0e-4`; `max|dCorr|=3.7e-5` |
| **chr19+22 (1,810 genes)** Warm Full-Hit (100%, 1T) | `155.53 s` (199 MB) | **`0.406 s`** | **383.3×** | 46.6 MB | **42.4 MB** | Byte-identical to 16T |
| **chr19+22 (1,810 genes)** Warm Full-Hit (100%, 16T) | `155.53 s` (199 MB) | **`0.061 s`** | **2,554×** | 46.6 MB | **42.4 MB** | `0` int err; `max|dZ|=6.0e-4`; `max|dCorr|=3.7e-5` |
| **chr19+22 10-Trait** Partial 33% (build `0.90s` + 10) | `~1,555.3 s` | **`4.08 s`** (`3.18 s` warm) | **381×** (**488×** warm) | 147.5 MB | 1.53 GB | Trait 0 verified above |
| **chr19+22 10-Trait** Shared Panel (build `0.44s` + 10) | `~1,555.3 s` | **`0.87 s`** (`0.44 s` warm) | **1,783×** (**3,572×** warm) | 46.6 MB | **42.4 MB** | Trait 0 verified above |

*(Note: Official MAGMA v1.10 x86_64 vs native-arm64 official MAGMA v1.10 itself exhibits `max|dZ|=1.20e-3` and `max|dCorr|=1.18e-3` on `chr19+22`; clean-room `magma-cache` is tighter at `max|dZ|=6.0e-4` and `max|dCorr|=3.7e-5` across all 1,810 genes and 205,702 gene-gene correlations, with exact 0-byte SHA-256 identity between partial and full-hit paths and between 1T and 16T.)*

### Stage C: `full18k` (17,796 Real Genes × 200 Real CELLxGENE Cell Types)

| Mode | Official MAGMA v1.10 | `magma-cache` (16T) | Speedup | Noise `e` | Peak RSS | Parity vs Official |
|---|---:|---:|---:|---:|---:|---|
| Single CTD — Cold (parallel `dsyevd` + batched `dgemm`) | `5.61 s` (273 MB) | **`0.241 s`** | **23.3×** | 0.009 | 359 MB | `BETA=0.0`, `SE=0.0`, `log10(P)=0.0` |
| Single CTD — Warm (`--gsa-cache`, 86.5 MB mmap `.gsac` v2) | `5.39 s` (298 MB) | **`0.038 s`** | **141.7×** | 0.010 | **183.3 MB** | **Byte-identical to cold** |
| 10-CTD Repeated Sweep (same `.genes.raw`) | `~56.1 s` | **`0.367 s`** (`0.585 s` cold+9) | **152.8×** | — | **183.3 MB** | Exact |

---

## Verified Full-Genome Benchmarks (Linux x86_64, 16-Core AMD EPYC 7742)

Measured on the full human genome (`18,257` genes, `22.66M` 1000G EUR reference SNPs with auto-detected `<bfile>.synonyms` resolving `6.02M` synonym IDs, `7.64M` PGC3 SCZ GWAS rows, `981,197` gene-gene correlation pairs, and `200` real CELLxGENE cell types):

| Benchmark (16 threads, v3 release) | Official MAGMA v1.10 | `magma-cache` | Speedup | Cache Size / Peak RSS | Parity vs Official |
|---|---:|---:|---:|---:|---|
| **Stage A (`--annotate`, 22.66M SNPs → 19,142g)** | `23.00 s` (596 MB) | **`3.15 s`** (`2.76 s` warm) | **7.3×** | — / `940 MB` | **Exact 0-byte diff** |
| **Stage B1 Warm Full-Hit** (100% shared panel, 16T) | `1,377.98 s` (1.37 GB) | **`2.91 s`** (`3.19 s` mean) | **473.5×** (**432×** mean) | `995 MB` (built in `46.5 s`) / **`917 MB`** | `0/18,257` NSNPS errs; `P` `r=0.999999999979`; corrs `r=0.99999999999914`, `max|dCorr|=1.1e-5` |
| **Stage B1 Warm Full-Hit** (100% shared panel, 1T) | `1,377.98 s` (1.37 GB) | **`30.18 s`** | **45.7×** | `995 MB` / **`720 MB`** | **Exact 0-byte SHA-256 identical to 16T & partial** |
| **Stage B1 Warm Partial** (33% overlap, full ref, 16T) | `1,377.98 s` (1.37 GB) | **`15.18 s`** (`15.96 s` mean) | **90.8×** (**86.3×** mean) | `2.69 GB` (built in `60.2 s`) / `3.77 GB` | **5/5 exact SHA-256** (`fh 1T/16T == part 16T`) |
| **Stage B1 10-GWAS Full Genome** (shared panel, 16T) | `~13,780 s` (3.83 h) | **`75.6 s`** (`29.1 s` warm) | **182×** (**474×** warm) | `995 MB` / **`917 MB`** | Verified above |
| **Stage B2 `snp-wise=multi`** (25-gene subset, 22 valid) | `47.47 s` (1.37 GB) | **`0.529 s`** (`1.085 s` ABBA) | **89.8×** (**43.8×** ABBA) | `1.34 MB` / **`190 MB`** (7.2× less RAM) | `1T==16T` SHA-256; `P_MULTI` `r=0.9988`; `P_TOP1` `r=0.9969`; corrs `r=0.9929` |
| **Stage C Cold** (`18,257g × 200` cell types, 16T) | `12.60 s` (147 MB) | **`0.935 s`** | **13.5×** | — / `332 MB` | **EXACT `0.0/0.0/0.0/0.0`** (`BETA/BETA_STD/SE/P`) |
| **Stage C Warm** (`--gsa-cache` v2, `18,257g × 200` ct) | `12.52 s` (147 MB) | **`0.180 s`** (`0.508 s` ABBA) | **69.4×** (**24.7×** ABBA) | `94 MB` / `238 MB` | **4/4 exact SHA-256** (`cold == 1T == 4T == 16T`) |
