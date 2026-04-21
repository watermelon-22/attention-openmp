---
title: "Performance Analysis of Scaled Single-Head Self-Attention in C with OpenMP"
author: "Tian Guo"
toc: true
toc-depth: 2
toc-title: "Contents"
fontsize: 11pt
geometry: margin=1in
linestretch: 1.4
header-includes:
  - '\usepackage{setspace}'
  - '\usepackage{booktabs}'
  - '\usepackage{caption}'
  - '\usepackage{float}'
  - '\usepackage{tocloft}'
  - '\usepackage{etoolbox}'
  - '\usepackage{titling}'
  - '\usepackage{newtxtext}'
  - '\SetTracking{encoding=*}{20}'
  - '\setlength{\droptitle}{-2.2em}'
  - '\captionsetup[figure]{font=small,justification=centering,singlelinecheck=true}'
  - '\captionsetup[table]{font=small,justification=centering,singlelinecheck=true}'
  - '\setlength{\textfloatsep}{10pt plus 2pt minus 2pt}'
  - '\setlength{\floatsep}{10pt plus 2pt minus 2pt}'
  - '\setlength{\intextsep}{10pt plus 2pt minus 2pt}'
  - '\renewcommand{\arraystretch}{1.10}'
  - '\setlength{\parskip}{0.45em}'
  - '\setlength{\parindent}{0pt}'
  - '\setlength{\cftbeforetoctitleskip}{0pt}'
  - '\setlength{\cftaftertoctitleskip}{0.9em}'
  - '\setlength{\cftbeforesecskip}{1.5pt}'
  - '\renewcommand{\cftsecfont}{\small}'
  - '\renewcommand{\cftsubsecfont}{\small}'
  - '\renewcommand{\cftsecpagefont}{\small}'
  - '\renewcommand{\cftsubsecpagefont}{\small}'
  - '\pretocmd{\tableofcontents}{\begingroup\small\setstretch{1.18}}{}{}'
  - '\apptocmd{\tableofcontents}{\endgroup}{}{}'
---

\clearpage

# Abstract

Scaled self-attention is a core computational pattern in modern machine learning systems, but even a simplified forward pass combines several distinct performance challenges, including dense matrix multiplication, row-wise normalization, and shared-memory parallel overhead. This project studies a scaled single-head self-attention forward pass implemented in C with OpenMP as a multicore shared-memory case study. Starting from a sequential reference implementation, we build a sequence of increasingly optimized handwritten versions: a naive OpenMP baseline, `C1` (tiling only), `C2` (tiling plus fused scale-softmax), and `C3` (tiling plus fused scale-softmax plus SIMD). We also compare against a focused BLAS-backed baseline for the dominant matrix kernels.

The final analysis is centered on one locked main operating point with authoritative raw data: `N=1024`, `D=DK=DV=128`, `threads=4`, `tile_size=32`, `runs=20`, `warmup=2`, with `OMP_PROC_BIND=close` and `OMP_PLACES=cores`. At this operating point, `C2` is marginally better than `omp_naive` by median total time, but the decisive handwritten improvement appears only in `C3`, which is the strongest handwritten end-to-end result in the locked comparison set. A fixed-size thread-scaling sweep at the same operating point shows that `C3` retains meaningful speedup from `1T` to `8T`, while low-thread `omp_naive` runs are much noisier on the shared node. A complementary fixed-thread problem-size sweep from `N=128` to `N=2048` shows that `C3` remains about `3.3x` to `3.7x` faster than `omp_naive` across the studied sizes, even though the full ablation and BLAS comparison remains locked only at `N=1024`. The `C2`-to-`C3` gap is also consistent with the view that explicit `#pragma omp simd` guidance was needed to trigger substantially better vector code under the project's fixed `-O2 -march=native` build policy. The BLAS baseline improves the dominant `score` and `output` matrix stages and outperforms `omp_naive` and `C2`, but it does not beat `C3` end-to-end because it accelerates only those matrix stages rather than the full attention pipeline and therefore leaves the rest of the pipeline exposed. Overall, at this locked operating point, the project shows that the dominant performance story is not simply whether attention can be parallelized, but which stages control runtime, how bottlenecks migrate as optimizations are introduced, and why locality-oriented or probability-stage optimizations alone did not produce the largest end-to-end gain.

# Introduction

Self-attention is a foundational building block in modern machine learning systems, but even a simplified forward pass is not a uniform computation. It combines several dense matrix operations with a scaling step and a row-wise softmax normalization stage. These stages differ substantially in arithmetic structure, memory behavior, and sensitivity to shared-memory parallel overhead. As a result, self-attention is a useful systems case study for multicore performance analysis rather than merely a convenient example of a parallelizable workload.

The goal of this project is to study scaled single-head self-attention as a shared-memory OpenMP workload implemented in C. We begin from a clean sequential reference implementation, then construct a sequence of progressively stronger handwritten OpenMP versions. The emphasis is not only on reducing runtime, but on understanding which stages dominate the pipeline, which optimizations materially change end-to-end performance, and how bottlenecks shift as the implementation evolves.

The forward-pass pipeline studied in this project is:

1. `Q = X * WQ`
2. `K = X * WK`
3. `V = X * WV`
4. `S = Q * K^T`
5. scaling by `1 / sqrt(DK)`
6. row-wise stable softmax
7. `O = P * V`

This structure is attractive for a multicore course project because it combines two distinct kernel families. The projection, score, and output stages are matrix-heavy and naturally motivate row-wise or block-wise parallelization. In contrast, the probability stage is normalization-heavy and has a different balance of arithmetic work, memory traffic, and overhead sensitivity. This contrast makes it possible to ask performance questions that are more informative than a simple “serial versus parallel” comparison.

The project therefore focuses on four related questions. First, how strong is a naive OpenMP baseline that parallelizes the major stages across rows? Second, what does each step in the optimization chain contribute: `C1` (tiling only), `C2` (tiling plus fused scale-softmax), and `C3` (tiling plus fused scale-softmax plus SIMD)? Third, how do bottlenecks migrate as these optimizations are applied? Fourth, how does the strongest handwritten implementation compare with a focused BLAS-backed baseline for the dominant matrix kernels?

The contribution of the project is not a new attention algorithm. Instead, it is a structured performance study of a scaled single-head self-attention forward pass on a shared-memory multicore system. The final report centers on one locked main operating point with authoritative raw data and uses that evidence to explain why some intuitively reasonable optimizations produce only limited end-to-end benefit, why matrix-kernel quality is the strongest explanatory factor at that operating point, and how a BLAS comparison helps expose the remaining gap. A complementary locked fixed-thread problem-size sweep for `serial`, `omp_naive`, and `C3` now provides supporting size-sensitivity evidence, but the full ablation and BLAS comparison remains centered on `N=1024`, where the entire final comparison set was rerun.

The rest of the report is organized as follows. Section 2 reviews related work using a taxonomy tailored to this project. Section 3 describes the implementation design, benchmark policy, and evidence lock. Section 4 presents the main results, including the final ablation comparison, thread- and problem-size scaling, BLAS comparison, tile-size selection, and bottleneck-migration analysis. Section 5 concludes with the main lessons from the study.

# Literature Survey

## 2.1 Overview

The purpose of this literature survey is not to list prior work chronologically, but to organize it according to the main performance issues that arise in this project. Our implementation is a shared-memory OpenMP study of a scaled single-head self-attention forward pass in C, so the most relevant prior work falls into four categories:

1. attention-specific optimization work
2. matrix multiplication, blocking, and locality optimization
3. shared-memory reduction and normalization patterns
4. optimized library baselines

This taxonomy is more useful than a paper-by-paper list because the core challenge in this project is not reproducing one prior system. Instead, the goal is to understand how different optimization ideas apply to different stages of the attention pipeline and what those ideas imply for a multicore shared-memory implementation.

## 2.2 Attention-specific optimization work

The first category includes work that directly targets the efficiency of attention mechanisms. The original Transformer work established scaled dot-product attention as a central primitive in modern sequence models and made clear that the core operation is dominated by matrix-style computation over queries, keys, and values [1]. That literature provides the algorithmic foundation for this project, but it does not itself answer the CPU shared-memory implementation questions studied here.

More recent attention-specific optimization work emphasizes data movement and intermediate-state management rather than only arithmetic count. In particular, FlashAttention and related systems argue that attention performance is often limited by memory traffic and IO behavior, not just by the formal sequence of arithmetic operations [2] [3]. Conceptually, that idea is highly relevant to this project because it motivates asking when reducing passes over the probability stage actually matters and when the matrix-heavy stages still dominate end-to-end runtime.

At the same time, those systems are not direct templates for this work. Their strength is that they make the memory-traffic side of attention impossible to ignore, but their limitation for this project is that they assume a much more aggressive hardware-software stack than a C + OpenMP shared-memory CPU case study. The value of this category for our project is therefore not that we reproduce modern attention-system techniques in full, but that it frames one of our central analytical questions: how much does reducing work in the probability path help once the major matrix stages remain the dominant cost?

That gap between algorithmic attention papers and hardware-conscious implementation work is one reason a CPU/OpenMP case study remains meaningful. Once the attention formulation is fixed, performance depends on runtime scheduling, vectorized inner kernels, and tile-size choices that are studied in the shared-memory optimization literature rather than in attention papers alone [10] [11] [12].

## 2.3 Matrix multiplication, blocking, and locality optimization

The second category covers dense matrix multiplication, blocking, and memory hierarchy optimization. This category is central because the dominant stages in the attention pipeline, especially `score = Q * K^T` and `output = P * V`, are GEMM-like kernels.

A large body of high-performance computing literature shows that high-quality matrix multiplication depends strongly on blocking, loop ordering, data reuse, and effective mapping to the cache hierarchy [4]. Blocking is intended to improve locality by increasing reuse of submatrices within faster memory levels, while loop ordering determines whether accesses are mostly contiguous or repeatedly force cache-unfriendly traversal. This literature directly motivates the `C1` stage in our project, where cache-aware tiling is introduced into the handwritten path.

The same literature also explains why blocking is not automatically sufficient. High-performance GEMM implementations typically rely not only on blocking in the abstract, but also on vectorization, careful kernel structure, and architecture-sensitive implementation quality [5]. The strength of this category is that it gives a concrete explanation for why matrix kernels dominate performance, but its limitation for this project is that production-grade GEMM methods are more elaborate than what is reasonable to reproduce in a course implementation. This perspective is important for interpreting our optimization chain: tiling alone is a reasonable locality-oriented step, but it is not guaranteed to deliver the strongest end-to-end result if the dominant inner loops still lack the quality of a production-grade matrix kernel.

Shared-memory scheduling work adds a complementary point: performance on multicore CPUs depends not only on arithmetic intensity, but also on how work distribution interacts with cache locality and runtime overhead [10]. Likewise, autotuning systems such as ATLAS and explicitly vectorized small-matrix libraries such as LIBXSMM show that the best tile sizes and micro-kernel strategies are architecture-dependent rather than universal, which helps explain why `C1` and `C3` can behave very differently even though both target the same matrix-heavy stages [11] [12].

## 2.4 Shared-memory reduction and normalization patterns

The third category includes reduction-heavy and normalization-heavy kernels in shared-memory settings. Unlike dense matrix multiplication, row-wise softmax requires a sequence of operations such as maximum search, subtraction, exponentiation, summation, and normalization. Although each row is independent, the structure of the work is different from a GEMM-like kernel: it typically offers lower arithmetic intensity and can be more sensitive to overhead relative to useful work [6] [7] [8].

This distinction is central to our project because one of our main goals is to compare matrix-heavy stages against the probability stage instead of treating the entire pipeline as a uniform computation. Prior work on reductions and normalization suggests that these kernels often scale differently from dense compute kernels because they expose a different balance of arithmetic work, memory traffic, and parallel overhead [6] [7] [8]. In particular, online-normalization work on softmax makes explicit the value of reducing passes over normalization data, which is conceptually close to the motivation behind the `C2` fused scale-softmax step even though our implementation is much simpler [6].

That literature helps explain why our fused scale-softmax optimization in `C2` is useful but not decisive. The strength of this category is that it captures the distinct behavior of normalization-heavy kernels, but its limitation for this project is that those kernels still sit beside much larger GEMM-like stages in the full attention pipeline. Reducing extra passes over the probability stage lowers overhead in a mathematically meaningful way, but if that stage is not the dominant end-to-end bottleneck, the total runtime improvement will remain limited. This is one of the project’s key systems lessons: local optimization of a smaller stage does not necessarily dominate whole-pipeline behavior.

## 2.5 Optimized library baselines

The fourth category is optimized dense linear algebra libraries, especially BLAS implementations. These libraries do not implement attention as a whole, but they matter because several dominant stages of the pipeline are directly expressible as GEMM-like kernels. A BLAS-backed comparison therefore provides a practical way to estimate how far a handwritten implementation is from a mature matrix-kernel implementation [4] [5] [7] [9].

In this project, BLAS is used as a focused baseline rather than a full replacement of the entire pipeline. Specifically, the BLAS-backed path accelerates `score` and `output` while leaving `Q/K/V` and the probability stage on the handwritten path. This makes the comparison more informative than a wholesale library substitution because it shows where the remaining handwritten performance gap lies and how bottlenecks migrate once the dominant GEMM-like stages are accelerated by a production-quality library.

This category is also relevant methodologically. A useful baseline is not only about whether a library is faster; it is about whether the comparison isolates a meaningful implementation-quality question. The strength of this category is that mature libraries provide a credible external reference for matrix-kernel quality, while its limitation for this project is that a stage-level BLAS baseline still does not replace the full attention pipeline. In our case, the BLAS comparison helps answer whether the remaining gap after `C1` and `C2` is primarily a softmax problem or a matrix-kernel problem. That logic is also consistent with a Roofline-style view of the workload: matrix-heavy stages and normalization-heavy stages differ in arithmetic intensity and in how strongly they expose the memory hierarchy, so a stage-level BLAS baseline is useful precisely because it changes one side of that balance without rewriting the whole pipeline [7].

## 2.6 Relation of prior work to this project

Taken together, the literature motivates three broad ideas that shape this report. First, attention is best viewed as a mixed-kernel workload rather than a single homogeneous operation. Second, locality-oriented optimization is necessary but not automatically sufficient; implementation quality in the dominant matrix loops still matters. Third, stage-level baselines such as BLAS are analytically useful because they help expose where the remaining end-to-end gap comes from.

This project is therefore positioned between two extremes. On one side are high-level algorithmic descriptions of attention that say little about shared-memory CPU implementation. On the other side are highly engineered attention systems that rely on more aggressive restructuring than is appropriate for a multicore course project. Our contribution is narrower but still meaningful: a controlled OpenMP case study that compares a naive baseline, an optimization chain (`C1`, `C2`, `C3`), and a focused BLAS baseline at one locked main operating point, then uses that evidence to explain bottleneck migration and end-to-end performance behavior.

# Experimental Setup

## Problem Definition

This project measures the forward pass of scaled single-head self-attention:

- `Q = X * WQ`
- `K = X * WK`
- `V = X * WV`
- `S = Q * K^T`
- `P = softmax(S / sqrt(DK))`
- `O = P * V`

## Implementations Under Final Comparison

The final report compares five main paths:

- `omp_naive`
  coarse-grained outer-row OpenMP baseline
- `C1`
  tiling only
- `C2`
  tiling + fused scale-softmax
- `C3`
  tiling + fused scale-softmax + SIMD
- `blas_score_output`
  focused external baseline using BLAS for `score` and `output`

`serial` is retained as a correctness/reference baseline, but is treated as appendix material rather than a headline comparison row because its authoritative rerun is noisier than the main OpenMP comparison set. It is interpreted as a single-thread reference baseline rather than as part of the 4-thread main comparison.

## Build Policy

Official build policy:

- compiler: `gcc`
- flags: `-O2 -fopenmp -march=native -Wall -Wextra -std=c11`
- timing: `omp_get_wtime()`
- BLAS path: `OpenBLAS / CBLAS`

## Correctness Verification

Correctness is established relative to the sequential reference implementation rather than treated as a secondary optimization target.

The repository verification harness checks:

- output-tensor agreement against the reference path via max absolute error
- probability row sums against `1.0`
- non-negativity of probability entries within a small tolerance

The current verification tolerances in the codebase are:

- output max absolute error: `1e-5`
- probability row-sum tolerance: `1e-5`
- probability non-negativity tolerance: `-1e-7`

These checks are exercised by the repository verification path (`./attention_main --verify`) and the smaller correctness tests. In the current repository, that verification coverage is strongest for the serial and handwritten OpenMP implementations; the BLAS baseline is supported separately by dedicated BLAS kernel tests rather than by a full-pipeline `--verify` path. The locked report tables do not include a separate per-variant numerical-error table at the main operating point, so correctness is treated as a verified prerequisite rather than as a performance metric.

## Measurement Policy

The benchmark harness records:

- per-kernel average timings:
  - `q_time`
  - `k_time`
  - `v_time`
  - `score_time`
  - `softmax_time`
  - `output_time`
- total statistics:
  - `total_time`
  - `median_total_time`
  - `min_total_time`
  - `max_total_time`
  - `stddev_total_time`

Benchmark methodology notes:

- warmup runs are excluded from the measured statistics
- main comparisons use `median_total_time`
- official OpenMP runs are pinned with:
  - `OMP_PROC_BIND=close`
  - `OMP_PLACES=cores`

## Environment And Toolchain Notes

The locked evidence layer records the benchmark configuration and timing outputs directly in the raw CSV summaries, while the machine profile below is documented separately from `lscpu`, `free -h`, OS, compiler, and package metadata gathered on the same host. This is sufficient for course-report reproducibility, but it is still weaker than a fully automated rerun harness that captures hardware metadata together with every timing file.

Within the repository, the configuration that is explicitly documented and enforced is:

- compiler family: `gcc`
- compilation flags: `-O2 -fopenmp -march=native -Wall -Wextra -std=c11`
- handwritten paths: thread count controlled by `--threads`
- BLAS path: thread count controlled through `openblas_set_num_threads(threads)` in `attention_main`
- pinned OpenMP policy for official runs: `OMP_PROC_BIND=close`, `OMP_PLACES=cores`

## Machine Specification

The locked reruns were executed on `crunchy3.cims.nyu.edu`. Key hardware parameters are:

- CPU: `AMD Opteron 6272`
- Cores: `64 physical cores / 64 logical threads`
- Sockets / NUMA: `4 sockets`, `8 NUMA nodes`
- L1d / L1i cache: `1 MiB total L1d (64 instances)` / `2 MiB total L1i (32 instances)`
- L2 cache: `64 MiB total (32 instances)`
- L3 cache (shared): `48 MiB total (8 instances)`
- Effective per-core / per-module view for interpretation: about `16 KiB` L1d per core, about `2 MiB` L2 per module, and about `6 MiB` shared L3 per NUMA node from the same `lscpu` totals
- Memory: `251 GiB RAM`
- OS / kernel: `Red Hat Enterprise Linux 9.7`, kernel `5.14.0-611.41.1.el9_7.x86_64`
- Compiler: `gcc (GCC) 11.5.0 20240719`
- OpenBLAS version: `0.3.29-1.el9`

`numactl --hardware` reports eight NUMA nodes, and an `OMP_DISPLAY_AFFINITY` sanity check at the locked main operating point placed the four OpenMP threads on cores `0`, `1`, `2`, and `3`, all within NUMA node `0` (whose CPU set is `0-7`). Under `OMP_PROC_BIND=close`, the main 4-thread study therefore stays within one NUMA-local domain and one per-node `6 MiB` L3 slice, which reduces cross-node traffic and keeps the analysis focused on intra-node scaling. At higher thread counts that span multiple NUMA nodes, cross-socket or remote-node access could become a new bottleneck, but that lies beyond the scope of this 4-thread report.

## Main Working Point

The fixed main operating point for the final report is:

- `N=1024`
- `D=DK=DV=128`
- `threads=4` for OpenMP and BLAS paths
- `tile_size=32` for optimized handwritten stages
- `runs=20`
- `warmup=2`
- `OMP_PROC_BIND=close`
- `OMP_PLACES=cores`

This point is used because it is the clearest shared operating point across the final handwritten comparison, BLAS comparison, and tile-sensitivity rerun. It is also analytically meaningful rather than arbitrary. At `N=1024`, each `N x N` float matrix such as `S` or `P` is about `4 MiB`, while each `N x 128` activation or projection tensor is about `0.5 MiB`, so the workload moves beyond tiny-cache toy behavior and exercises meaningful matrix-kernel and data-movement costs. In addition, `DK=DV=128` corresponds to a realistic transformer head width, and the measured stage times at this size are large enough that coarse OpenMP overhead is less dominant than in the smaller exploratory runs.

## Evidence Lock Status

The local repository now contains the authoritative raw rerun layer under `results/raw-results/`.

Locked raw files used by the final report:

- `results/raw-results/main_working_point_omp_naive.csv`
- `results/raw-results/main_working_point_c1.csv`
- `results/raw-results/main_working_point_c2.csv`
- `results/raw-results/main_working_point_c3.csv`
- `results/raw-results/main_working_point_blas.csv`
- `results/raw-results/main_working_point_serial.csv`
- `results/raw-results/tile_sensitivity_tile16.csv`
- `results/raw-results/tile_sensitivity_tile32.csv`
- `results/raw-results/tile_sensitivity_tile64.csv`
- `results/raw-results/thread_scaling_omp_naive_t1.csv`
- `results/raw-results/thread_scaling_omp_naive_t2.csv`
- `results/raw-results/thread_scaling_omp_naive_t4.csv`
- `results/raw-results/thread_scaling_omp_naive_t8.csv`
- `results/raw-results/thread_scaling_c3_t1.csv`
- `results/raw-results/thread_scaling_c3_t2.csv`
- `results/raw-results/thread_scaling_c3_t4.csv`
- `results/raw-results/thread_scaling_c3_t8.csv`
- `results/raw-results/problem_size_scaling/pss_serial_N{128,256,512,1024,2048}.csv`
- `results/raw-results/problem_size_scaling/pss_omp_naive_N{128,256,512,1024,2048}.csv`
- `results/raw-results/problem_size_scaling/pss_c3_N{128,256,512,1024,2048}.csv`

Derived summaries and figures in `results/` have been checked and corrected against this raw layer.

## Reproducibility Notes

- `blas_score_output` uses BLAS only for `score` and `output`; `Q/K/V` and softmax remain on the existing path
- `--threads` controls OpenMP thread count for handwritten paths and OpenBLAS thread count for the BLAS path
- `tile_size=32` is the fixed optimized-path default for the final report because the locked tile-sensitivity rerun selected it as the fastest median choice

## Threats To Validity

Four limits are important for interpreting the final report.

First, the main ablation and BLAS claims are still tied to one locked operating point rather than to a fully rerun multi-`N` comparison for every variant. The report now includes a locked fixed-thread problem-size sweep for `serial`, `omp_naive`, and `C3`, which improves the evidence for size sensitivity, but the full `C1`/`C2`/BLAS comparison is still locked only at `N=1024`.

Second, the report uses `median_total_time` as the headline statistic while the per-stage columns are measured-run averages. That split is deliberate: the median is more robust for end-to-end comparison on a shared machine, while the stage averages remain descriptive rather than inferential, especially on noisy rows such as `C1`, `C3`, and the BLAS baseline.

Third, the official build policy uses `-O2`, so the measured `C3` result should be interpreted as the gain from explicit SIMD under the repository's fixed build policy, not as a universal statement about all possible compiler optimization levels.

Fourth, the new problem-size sweep is narrower than the main-point comparison set. It usefully shows how `serial`, `omp_naive`, and `C3` change from `N=128` to `N=2048` at fixed thread count, but it does not extend the entire ablation chain or the BLAS baseline across those sizes. Some rows in that sweep, especially `serial` at `N=1024` and `omp_naive` at `N=2048`, also remain visibly noisier than the trusted main-point rows.

# Results and Analysis

## 1. Main Operating Point and Why It Is Trusted

The final analysis is centered on one fixed operating point:

- `N = 1024`
- `D = DK = DV = 128`
- `threads = 4`
- `tile_size = 32`
- `runs = 20`
- `warmup = 2`
- `OMP_PROC_BIND = close`
- `OMP_PLACES = cores`

This operating point is justified in Section 3, including its working-set size, representative head width, and reduced sensitivity to shared-node noise relative to the smaller exploratory cases. It is also the only point for which the repository now contains a locked authoritative raw-data layer covering the full final comparison set, including the handwritten OpenMP variants, the BLAS baseline, and the tile-size rerun. A complementary fixed-thread problem-size sweep now exists for `serial`, `omp_naive`, and `C3`, but only `N=1024` covers the entire final comparison set.

The final headline comparison is therefore restricted to the versions whose main-point reruns are locked and usable:

- `omp_naive`
- `C1` = tiling only
- `C2` = tiling + fused scale-softmax
- `C3` = tiling + fused scale-softmax + SIMD
- `blas_score_output`

The serial baseline is still useful as a correctness and baseline reference, but its authoritative rerun is noisier than the main OpenMP rows, so it is treated as appendix material rather than headline evidence.

## 2. Main Working-Point Comparison

Table 1 summarizes the headline main-point comparison. It intentionally emphasizes only median total time, relative performance against `omp_naive`, and the trust assessment derived from the locked raw variability statistics. Detailed stage-level values are deferred to the surrounding text and Figure 2, where they are treated as descriptive measured-run averages rather than values that should be summed or compared directly to the median total time. The relative-performance column is computed as `median_total_time(omp_naive) / median_total_time(version)`, so values under `1.00x` indicate regressions relative to `omp_naive`.

![Median total time comparison for the handwritten ablation chain (`omp_naive`, `C1`, `C2`, `C3`) at the locked main operating point.](../results/figures/ablation_total.svg)

\begin{table}[H]
\centering
\small
\caption{Headline main-point comparison at the locked main operating point.}
\begin{tabular}{@{}lrrp{4.35cm}@{}}
\toprule
Version & Total median (s) & \shortstack[r]{Relative performance \\ vs.\ \texttt{omp\_naive}} & Trust \\
\midrule
\texttt{omp\_naive} & 0.220 & 1.00x & trusted \\
\texttt{C1} & 0.377 & 0.58x & directional only; noisy \\
\texttt{C2} & 0.209 & 1.05x & trusted \\
\texttt{C3} & 0.063 & 3.50x & trusted by median; tail-noisy \\
BLAS baseline & 0.165 & 1.33x & usable but noisy \\
\bottomrule
\end{tabular}

\vspace{4pt}
\par\small\emph{Table note.} Values below \texttt{1.00x} indicate regressions (slower than \texttt{omp\_naive}).
\end{table}

Three observations matter immediately.

First, `omp_naive` is already a meaningful baseline at this operating point. A simple outer-row OpenMP strategy is sufficient to make the handwritten implementation competitive, which means later optimizations must beat a nontrivial starting point rather than an artificially weak baseline.

Second, the decisive handwritten improvement appears only in `C3`. `C2` has a slightly lower median total time than `omp_naive`, but the improvement is modest and should be interpreted cautiously. By contrast, `C3` reduces median total time to about `0.063 s`, which is about `3.50x` faster than `omp_naive` at median total time even after acknowledging tail noise in that row.

Third, the BLAS baseline is strong but does not beat `C3` end-to-end. At the locked main operating point used here, the median-based comparison is therefore consistent with the view that `C3` is faster end-to-end than a BLAS baseline that accelerates only the dominant matrix stages. This comparison is at `4` threads; at higher thread counts, where OpenBLAS could leverage its internal parallelism more aggressively, the relative ordering could change.

## 2.5 Thread-Scaling Analysis

To assess scalability with fixed problem size, we reran `omp_naive` and `C3` at the locked main operating point (`N=1024`, `D=DK=DV=128`, `tile_size=32`, `runs=20`, `warmup=2`, `OMP_PROC_BIND=close`, `OMP_PLACES=cores`) for `threads = 1, 2, 4, 8`.

| threads | naive med. (s) | naive sd (s) | `C3` med. (s) | `C3` sd (s) |
| --- | ---: | ---: | ---: | ---: |
| `1` | 3.675 | 6.581 | 0.216 | 0.0004 |
| `2` | 0.585 | 4.178 | 0.142 | 0.018 |
| `4` | 0.214 | 0.0007 | 0.062 | 0.003 |
| `8` | 0.119 | 0.002 | 0.034 | 0.0004 |

This table directly addresses the scalability requirement: as the number of threads increases with the problem size fixed, do we see speedup or slowdown, and why?

The cleanest scalability signal comes from `C3`. Its median total time decreases monotonically from about `0.216 s` at `1T` to about `0.034 s` at `8T`, corresponding to speedups of about `1.53x`, `3.50x`, and `6.31x` at `2T`, `4T`, and `8T`. That scaling is not perfectly linear, but it is strong and comparatively stable, which is consistent with the view that once the dominant matrix kernels are both vectorized and parallelized, the fixed-size workload still contains enough work to benefit from additional threads. A simple Amdahl-style estimate using the `8T` result, `S_8 = 6.31`, gives an implied serial fraction of `F ≈ (1/S_8 - 1/8) / (1 - 1/8) ≈ 0.04`, so only about four percent of the runtime appears effectively serial at this operating point. That estimate is coarse and applies to `C3`'s already-optimized single-thread code rather than to the unoptimized serial implementation, but it is consistent with the observed combination of strong yet sublinear scaling.

`omp_naive` also improves monotonically by median total time, but its `1T` and `2T` rows are dominated by extreme shared-node noise: the locked reruns show `stddev_total_time` values of about `6.58 s` and `4.18 s`, with `max_total_time` reaching about `22.96 s` and `12.38 s`. Those low-thread rows therefore should not be read as literal parallel-efficiency measurements even though the medians improve. For that reason, the table reports only the `C3` speedup ratios, while the `omp_naive` row is left as a timing-only comparison. The more stable `4T` and `8T` rows still show that additional threads help, but the thread-scaling evidence is materially more trustworthy for `C3` than for low-thread `omp_naive` on this shared machine. For context, `C3` at `1T` is also about `3.5x` faster than the single-thread serial reference baseline, which indicates that tiling, fusion, and SIMD improve cache behavior and instruction throughput even before thread-level parallelism is added.

## 2.6 Problem-size scaling at fixed threads

To assess how performance changes as the workload grows while thread count stays fixed, we also ran a locked problem-size sweep for `serial`, `omp_naive`, and `C3` using `N = 128, 256, 512, 1024, 2048`, `D=DK=DV=128`, `threads=4` for the OpenMP paths, `threads=1` for the serial reference, `tile_size=32` for `C3`, `runs=20`, `warmup=2`, `OMP_PROC_BIND=close`, and `OMP_PLACES=cores`.

| `N` | serial (s) | `omp_naive` (s) | `C3` (s) |
| ---: | ---: | ---: | ---: |
| `128` | 0.047 | 0.008 | 0.002 |
| `256` | 0.134 | 0.022 | 0.007 |
| `512` | 0.426 | 0.069 | 0.020 |
| `1024` | 1.608 | 0.238 | 0.072 |
| `2048` | 4.802 | 1.052 | 0.285 |

\begin{table}[H]
\centering
\small
\begin{tabular}{@{}rrrr@{}}
\toprule
\texttt{N} & \texttt{omp\_naive / serial} & \texttt{C3 / serial} & \texttt{C3 / omp\_naive} \\
\midrule
128 & 6.04x & 21.48x & 3.56x \\
256 & 6.10x & 20.35x & 3.34x \\
512 & 6.14x & 21.25x & 3.46x \\
1024 & 6.75x & 22.24x & 3.29x \\
2048 & 4.56x & 16.85x & 3.69x \\
\bottomrule
\end{tabular}
\end{table}

All three implementations slow substantially as `N` increases, which is expected because the dominant `score` and `output` stages scale with `N^2 * DK`. The clearest like-for-like signal is the handwritten comparison: `C3` remains about `3.3x` to `3.7x` faster than `omp_naive` across all five sizes, so the benefit of the stronger blocked-and-SIMD kernels is not confined to `N=1024`.

Speedups relative to the serial baseline are larger, but they mix thread-level parallelism with stronger single-thread kernel structure. For that reason, the `serial -> omp_naive` and `serial -> C3` ratios in this table should be read as end-to-end implementation speedups rather than as pure parallel-efficiency numbers. Even so, they show that the optimized OpenMP path remains decisively ahead as the sequence length grows. At `N=2048`, both `serial` and `omp_naive` become visibly noisier, whereas `C3` remains comparatively stable (`stddev_total_time ≈ 0.021 s` on `median_total_time ≈ 0.285 s`), which is consistent with the view that the optimized path scales more gracefully as the working set grows.

## 2.7 Hardware-counter evidence from `perf stat`

To complement the timing-only view, we also collected `perf stat` summaries for `omp_naive` and `C3` at `N=1024` and `N=2048`. These counters are not used as a separate headline benchmark, but they are useful supporting evidence for why `C3` behaves differently from `omp_naive`.

At `N=1024, 1T`, `C3` sustains `IPC ≈ 1.34` versus about `1.03` for `omp_naive`, while reducing\linebreak[4] \texttt{L1-dcache-load-misses} from about `1.127 billion` to about `43.8 million`. At `N=1024, 4T`, the same pattern remains: `C3` reaches `IPC ≈ 1.25` versus about `1.08`, and `L1-dcache-load-misses` drop from about `1.128 billion` to about `42.2 million`. At `N=2048, 4T`, `C3` still shows higher `IPC` (`1.29` versus `1.09`) and far fewer `L1-dcache-load-misses` (`159 million` versus `3.894 billion`).

The raw cache-miss percentage reported by `perf` is low in both paths and can even look superficially better for `omp_naive`, but that percentage is less informative here than the absolute miss volume because `omp_naive` generates far more cache references overall. The counter evidence is therefore consistent with the timing results: `C3` is not merely slightly rearranging the same work, but is executing the dominant matrix kernels with meaningfully better instruction throughput and much lower cache-pressure exposure.

## 2.8 Roofline Analysis

Using the sampled `~2.10 GHz` clock from `/proc/cpuinfo`, a rough 4-thread peak for this Opteron 6272 configuration is about `33.6 GFLOP/s`. The estimate follows the Bulldozer module organization: four software threads at the locked placement occupy about two modules, each module exposes one shared `128-bit` floating-point unit, and the resulting peak is approximately `2 modules x 4 single-precision lanes x 2 flop/lane-cycle x 2.10 GHz`. A 4-thread STREAM Triad run on the same host measured about `5.47 GB/s`, which implies a ridge point near `6.1 flop/byte`.

For the `score` kernel at `N=1024`, the arithmetic work is `2 x 1024 x 1024 x 128 = 268,435,456` FLOPs. A conservative footprint-level traffic estimate that reads `Q` once, reads `K^T` once, and writes `S` once is about `5,242,880` bytes, giving an arithmetic intensity of about `51.2 flop/byte`. This footprint-level estimate represents the minimum possible traffic and therefore the maximum arithmetic intensity; in the untiled path, capacity misses force repeated transfers of the same data, lowering the effective AI, but even the untiled path's actual AI is high enough to place the kernel on the compute side of the roofline. Tiling brings the effective traffic closer to this minimum-traffic bound, ensuring that the compute-side gains from SIMD are not lost to unnecessary memory re-fetches. That places both `omp_naive` (`~3.4 GFLOP/s`) and `C3` (`~6.8 GFLOP/s`) well on the compute side of this rough roofline rather than on the bandwidth side. The implication is that SIMD throughput and inner-kernel quality are the main performance levers at this operating point; blocking matters primarily because it preserves enough reuse in L1/L2 for those compute-side gains to materialize. For context, `C3`'s achieved `~6.8 GFLOP/s` corresponds to about `20%` of the rough 4-thread peak, which is consistent with the fact that the handwritten kernel lacks the register-level blocking and software pipelining found in production-grade micro-kernels; this gap also aligns with the BLAS comparison in Section 4, where a mature library implementation narrows the distance to the compute ceiling.

## 3. Ablation: What Each Optimization Actually Contributed

### 3.1 `omp_naive` as the real handwritten baseline

`omp_naive` is the correct baseline for judging the optimization chain because it already includes the main shared-memory structural decision of the project: coarse row-wise parallelization of the major stages. It is therefore stronger and more relevant than comparing optimized code only against serial.

At the main operating point, `omp_naive` spends most of its time in the matrix-heavy stages, especially `score` and `output`, while `softmax` is much smaller. In the locked rerun, `score + output` is about `0.176 s`, versus about `0.008 s` for `softmax`, so any optimization targeting the probability stage alone is unlikely to dominate end-to-end runtime.

False sharing is also not a plausible explanation for the main-point behavior. The row-wise OpenMP partitioning assigns complete output rows to each thread, and at `N=1024` each row of `S`, `P`, or `O` occupies `1024 x 4 = 4096` bytes, which is far larger than a `64-byte` cache line. Adjacent threads therefore write different rows and, in practice, different groups of cache lines rather than repeatedly bouncing ownership of the same line. The row-wise softmax stage has the same property: each thread normalizes one row at a time with thread-private temporary state. At this operating point, the dominant issues are kernel quality, cache reuse, and runtime overhead, not false sharing. All OpenMP parallel regions in this project use the default static schedule, which assigns contiguous row blocks to each thread. This is appropriate for the balanced row-wise workload studied here, where each row involves the same amount of work and dynamic load balancing would add unnecessary overhead.

### 3.2 `C1`: tiling only

`C1` introduces cache-aware blocking into the matrix stages. In principle, this is a reasonable locality-oriented step, but the authoritative rerun does not support using `C1` as a clean headline win: its row is noisier than the trusted main-point rows, and its median total time is worse than `omp_naive`.

At the locked main operating point used here, tiling alone was not sufficient to produce a robust end-to-end improvement. The follow-up evidence suggests that the problem is not simply “tiling failed to improve locality.” A matched `perf stat` run at the main point shows that `C1` actually reduces `L1-dcache-load-misses` sharply relative to `omp_naive` (`205 million` versus `4.135 billion` over the same `runs=20`, `warmup=2` campaign), but it still slows down because its `IPC` falls from about `0.99` to about `0.83` while total `L1-dcache-loads` rise from about `15.3 billion` to about `20.2 billion`. In other words, the blocked version improves locality but pays for it with substantially more load traffic and lower instruction throughput. The `omp_naive` absolute miss count in this perf session (`4.135 billion`) differs from the separately collected session reported in Section 2.7 (`1.128 billion`); on a shared node, absolute hardware-counter values vary across measurement sessions due to background load. The meaningful comparison here is within the same session, where `C1` and `omp_naive` were measured back-to-back under identical conditions.

The assembly supports that interpretation. In the main `omp_naive` binary, the naive OpenMP score-kernel inner loops compile to scalar `vmulss` / `vaddss` operations, while the generated `C1` blocked kernels still execute scalar `vmulss` / `vaddss` updates rather than packed `vmulps` / `vaddps` vector loops. So the main regression is not that `C1` destroyed a strong packed-vector loop that `omp_naive` already had. Instead, `C1` adds blocking, zeroing, and partial-tile accumulation overhead without yet crossing the threshold to a genuinely stronger SIMD micro-kernel. That is why `C1` is directionally useful as a locality step but not a clean end-to-end win in this implementation.

### 3.3 `C2`: tiling + fused scale-softmax

`C2` keeps the tiled matrix path and changes the probability path by fusing scaling and softmax-related work. Conceptually, this targets a different kind of overhead than `C1`: instead of revisiting only matrix access patterns, it aims to reduce extra passes and memory traffic in the probability stage.

At the main operating point, `C2` has a slightly lower median total time than `omp_naive`. However, the gain is modest, and the locked stage timings do not show a clean reduction in the reported `softmax` column; in fact, the visible improvement comes more from a lower `output` average than from a lower `softmax` average. Numerically, the median-total delta is about `10 ms`, while the combined per-variant stddev is about `5 ms`, so the improvement is real but still close to the noise floor of this comparison. The median-based comparison therefore suggests a marginal improvement rather than a strong standalone result from probability-stage fusion.

So the correct interpretation of `C2` is not “softmax optimization solved the problem,” but rather:

- the probability path can be improved
- the gain is real
- but the dominant bottleneck still lies elsewhere

### 3.4 `C3`: tiling + fused scale-softmax + SIMD

`C3` is the first stage that produces a decisive handwritten win. Its median total time falls to about `0.063 s`, far below both `omp_naive` and `C2`.

The SIMD path in `C3` is implemented through explicit `#pragma omp simd` directives on the innermost update and accumulation loops of the blocked matrix kernels rather than through handwritten x86 intrinsic calls. Under the project's fixed `-O2 -march=native` build policy, this makes the SIMD intent explicit in the dominant `score` and `output` kernels while still leaving the exact vector width and instruction selection to the compiler for the locked machine. In the current code, the vectorized loops operate on the innermost `j` or `k` dimensions of the blocked matmul kernels, and tail iterations are handled by the compiler-generated remainder path rather than by separate handwritten cleanup code.

```c
#pragma omp simd reduction(+:sum)
for (k = kk; k < k_end; ++k) {
    sum += a_row[k] * b_row[k];
}
out_row[j] = sum;
```

This detail matters because `-march=native` gives the compiler access to the machine ISA, but the locked results suggest that the compiler did not produce equally effective vector code for the earlier paths under `-O2` without explicit SIMD guidance. On the locked CIMS machine, generated assembly for `attention_omp_opt.c` contains VEX-encoded `vmulps` / `vaddps` instructions operating on `xmm` registers rather than `ymm` registers, so the effective vector width in this build is `128-bit` rather than `256-bit`. That observation is also consistent with the Opteron 6272's Bulldozer/Interlagos floating-point organization, where AVX-capable execution is built around paired `128-bit` lanes rather than a modern full-width `256-bit` AVX2-style datapath. The fact that `C3` improves so sharply after the explicit `#pragma omp simd` hints is therefore consistent with the view that the default `-O2` auto-vectorizer was not finding equally effective vector code for the corresponding inner loops in the earlier paths, even with `-march=native` enabled. The gap between `C2` and `C3` is therefore most plausibly explained by explicit SIMD guidance on the dominant inner loops causing the compiler to emit substantially better vector code under the project's fixed build policy.

The `perf stat` evidence quantifies what the timing data implies. At `N=1024`, `C3` reduces\linebreak[4] \texttt{L1-dcache-load-misses} by about `26x` relative to `omp_naive` (`43.8 million` versus `1.127 billion` at `1T`, and `42.2 million` versus `1.128 billion` at `4T`), which is consistent with tile-size-`32` blocking keeping the dominant inner-loop working set close to the `16 KiB` L1d capacity discussed in Section 3. The simultaneous `IPC` improvement from about `1.03` to about `1.34` at `1T` is also consistent with the view that the explicit SIMD directives are producing denser instruction throughput rather than merely rearranging the same scalar work.

The stage timings explain why. Relative to `C2`, the largest improvements occur in the matrix-heavy handwritten stages, especially `score` and `output`. In the locked rerun, `score + output` falls from about `0.172 s` in `C2` to about `0.066 s` in `C3`, while `softmax` changes much less in absolute terms. This indicates that SIMD is the first optimization in the chain that substantially strengthens the quality of the dominant inner loops themselves, rather than merely adjusting memory traffic around a smaller stage.

This is the strongest evidence in the locked main-point comparison that the dominant cost lies in the matrix kernels. Once those loops become significantly more efficient, total runtime drops sharply. In the locked `C3` rerun, `min_total_time ≈ 0.062 s`, `max_total_time ≈ 0.277 s`, and `stddev_total_time ≈ 0.053 s`, while `median_total_time ≈ 0.063 s`. For context, `omp_naive` and `C2` have much smaller `stddev_total_time` values of about `0.003 s` and `0.004 s`, so `C3` is materially noisier even though its minimum and median remain almost identical. A dedicated follow-up trace of twenty single measured runs on the same host characterizes that tail more directly, but it was collected in a separate session with `--runs 1 --warmup 1` rather than the locked `--runs 20 --warmup 2` campaign. On a shared machine, that setup is expected to produce higher absolute times because each invocation re-pays more cold-start cost and is exposed to a different background-load window; its value is therefore not to re-estimate the locked median exactly, but to test whether the distribution is tightly clustered with only rare tail outliers. Using the Tukey `Q3 + 1.5 x IQR` rule, `Q1 ≈ 0.0848 s`, `median ≈ 0.0864 s`, `Q3 ≈ 0.0971 s`, and exactly one run (`0.1334 s`) is classified as an outlier. Removing that single outlier gives a trimmed mean of about `0.0893 s`, a trimmed coefficient of variation of about `10.3%`, and leaves the non-outlier runs clustered between about `0.0741 s` and `0.1099 s`. So the tail is real, but the follow-up trace still supports the median as a robust headline statistic and does not overturn the conclusion that `C3` is the decisive handwritten improvement.

A simple throughput estimate points in the same direction. The `score` kernel performs about `2 * N * N * DK = 268,435,456` floating-point operations at the main operating point, so the locked `C3` `score` average of about `0.039 s` corresponds to roughly `6.8 GFLOP/s`, compared with about `3.4 GFLOP/s` for `omp_naive` using its `0.079 s` `score` average. This kernel-level estimate is also consistent with the rough roofline placement in Section 2.8: `C3` materially increases achieved throughput while still leaving substantial headroom below the machine's approximate 4-thread compute ceiling.

![Stage breakdown comparison for `score`, `softmax`, and `output`, showing how the dominant cost shifts across the handwritten optimization chain; the unusually large `C1` values should be read directionally because that row is much noisier than the trusted main-point rows.](../results/figures/stage_breakdown.svg)

## 4. BLAS Comparison: What the external baseline tells us

The BLAS baseline is intentionally narrow. It uses `cblas_sgemm` only for:

- `score = Q * K^T`
- `output = P * V`

It leaves the following on the original path:

- `Q/K/V` projections
- probability computation / softmax

This matters for interpretation. `blas_score_output` is not a full BLAS implementation of the whole attention pipeline. Instead, it is a focused stage-level baseline for the two dominant GEMM-like kernels.

Even with that narrower scope, the BLAS baseline has a lower median total time than `omp_naive` and `C2`. At the locked main operating point used here, the median-based comparison is therefore consistent with the interpretation that the main remaining gap in the handwritten non-SIMD and early optimized paths was not in the probability stage, but in matrix-kernel quality. At the same time, the BLAS row is noticeably noisier than `omp_naive` and `C2`, so its stage averages should be interpreted more cautiously than its median total. In particular, the unusually large handwritten `Q/K/V` stage averages in the BLAS row are best understood as tail-outlier inflation rather than as a code-path difference: those stages still share the handwritten implementation, but the BLAS row has `max_total_time ≈ 2.42 s` and `stddev ≈ 0.56 s`, which is enough to drag the averages upward. The elevated BLAS-row `softmax` average should be read similarly: because the BLAS-backed `score` kernel changes the cache state before `softmax` executes, that larger `softmax` average is most plausibly a combination of less favorable cache state and tail-outlier inflation in the stage averages, not evidence of a different `softmax` implementation. The current locked raw layer stores only summary statistics rather than the full per-run trace, so a trimmed-stddev recalculation would require a dedicated rerun or additional trace preservation; the present conclusion therefore relies on the reported median, min, max, and stddev only.

Even so, BLAS still loses to `C3` end-to-end. This does not mean BLAS is weak. Instead, it is consistent with the view that once only `score` and `output` are accelerated, the remaining handwritten `Q/K/V` and softmax work become more exposed. In other words, at this operating point `C3` is faster end-to-end than a BLAS baseline that accelerates only the dominant matrix stages, and the BLAS comparison reinforces the bottleneck-migration story developed for this operating point. This comparison is still a `4`-thread comparison; at higher thread counts, where OpenBLAS can exploit internal parallelism more aggressively, the relative ordering could change.

![BLAS-versus-handwritten comparison at the locked main operating point, emphasizing that BLAS improves the dominant matrix stages without replacing the full attention pipeline.](../results/figures/blas_vs_handwritten.svg)

## 5. Tile-size selection: Why `32` is the final default

The authoritative tile-sensitivity rerun at the main operating point gives the following results for the `C3` configuration:

| tile_size | total median (s) | min (s) | max (s) | stddev (s) |
| --- | ---: | ---: | ---: | ---: |
| `16` | 0.098 | 0.095 | 0.112 | 0.004 |
| `32` | 0.066 | 0.061 | 0.078 | 0.004 |
| `64` | 0.074 | 0.073 | 0.077 | 0.001 |

This result is clean enough to support a simple conclusion: `32` is the best default tile size at the main working point. `64` is stable and fairly close, but still slower. `16` is clearly worse than both.

The machine profile in Section 3 also gives a plausible cache-capacity explanation for this choice. At `tile_size=32` with `DK=128`, one `32 x 128` float tile is about `16 KiB`, which is the same order as the `16 KiB` L1d capacity per Bulldozer core. Increasing to `64` doubles that tile footprint to about `32 KiB`, so the slightly worse `64` result is consistent with greater L1d pressure and earlier spillover into the larger but slower cache levels.

Unlike the earlier exploratory runs, this tile-size selection is backed by the locked authoritative rerun.

## 6. Bottleneck migration

The optimization chain also reveals how bottlenecks shift.

In `omp_naive` and `C2`, the main cost is still concentrated in the matrix-heavy stages, especially `score` and `output`. At the locked main operating point, `score + output` is about `0.176 s` for `omp_naive` and about `0.172 s` for `C2`, whereas `softmax` remains under `0.009 s` in both cases. The `Q/K/V` projections are smaller but not negligible: their combined average is about `0.035 s` in `omp_naive` and about `0.011 s` in `C3`. In `C3`, `score + output` shrinks to about `0.066 s`, which is why total runtime drops so sharply. Once the dominant matrix work becomes faster, the remaining stages become more visible even if their absolute times are not large.

The BLAS comparison shows the same pattern from another angle. BLAS accelerates `score` and `output`, but leaves softmax and `Q/K/V` exposed. In that row, the BLAS-backed `score + output` average is about `0.087 s`, while `softmax` is about `0.043 s` (most plausibly because the BLAS-backed matrix stages leave a less favorable cache state before `softmax` runs, compounded by the same tail-outlier inflation that affects the BLAS row's other stage averages, since the handwritten variants run the same `softmax` code path at under `0.009 s`), so the non-BLAS remainder is much more exposed than in the earlier handwritten rows. This provides additional evidence for bottleneck migration at the locked main operating point, with the same tail-noise caveat noted in the BLAS discussion above.

## 7. What is not used as headline evidence

The following remain useful context, but do not drive the main conclusions:

- the serial baseline, because its authoritative rerun is noisier than the main OpenMP comparison set
- older exploratory campaigns that were not rerun into the locked final raw layer
- any size-scaling claim for `C1`, `C2`, or the BLAS baseline beyond the locked `N=1024` operating point
- any claim that would require broad multi-`N` generalization beyond the locked main operating point

For completeness, the serial reference baseline at the locked main operating point has `median_total_time ≈ 0.756 s`, `stddev_total_time ≈ 0.845 s`, and `max_total_time ≈ 3.182 s` in the authoritative raw layer. Relative to that single-thread reference, `C3` is about `12.0x` faster at median total time; this ratio is useful context for a parallel-computing audience, but it is not treated as the headline comparison because the serial rerun is substantially noisier than the main OpenMP rows.

The final report therefore prioritizes fewer, more trustworthy conclusions over broader but noisier claims.

# Conclusions

- At the locked main operating point, the matrix-heavy stages dominate end-to-end runtime while softmax remains secondary. The transferable lesson is that in any multi-stage pipeline, the bottleneck should be measured rather than assumed: the stage that looks mathematically distinctive is not automatically the one that controls wall-clock performance.

- Cache-aware blocking and probability-stage fusion were useful intermediate steps, but the decisive handwritten improvement came only after explicit `#pragma omp simd` guidance under the fixed `-O2 -march=native` build. More broadly, compiler auto-vectorization at moderate optimization levels cannot be assumed to recover the best inner-kernel code on its own; performance-critical loops may need explicit SIMD guidance before their throughput potential is actually realized.

- The BLAS comparison shows that the remaining gap is fundamentally a matrix-kernel quality gap rather than a softmax gap, and once the dominant matrix stages are accelerated the rest of the pipeline becomes more exposed. More broadly, any multi-stage parallel pipeline should expect bottleneck migration as individual stages are optimized, so stage-level profiling should be repeated after each major optimization pass rather than only at the beginning of the project.

\clearpage

# References

\begingroup
\setstretch{1.26}
\setlength{\parskip}{0.34em}

[1] Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N. Gomez, Lukasz Kaiser, and Illia Polosukhin. “Attention Is All You Need.” In *Advances in Neural Information Processing Systems 30 (NeurIPS 2017)*, 2017.

[2] Tri Dao, Daniel Y. Fu, Stefano Ermon, Atri Rudra, and Christopher Re. “FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness.” In *Advances in Neural Information Processing Systems 35 (NeurIPS 2022)*, 2022.

[3] Tri Dao. “FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning.” *arXiv preprint arXiv:2307.08691*, 2023.

[4] Kazushige Goto and Robert A. van de Geijn. “Anatomy of High-Performance Matrix Multiplication.” *ACM Transactions on Mathematical Software* 34, no. 3 (2008), 12:1-12:25. doi:10.1145/1356052.1356053.

[5] Field G. Van Zee and Robert A. van de Geijn. “BLIS: A Framework for Rapidly Instantiating BLAS Functionality.” *ACM Transactions on Mathematical Software* 41, no. 3 (2015), 14:1-14:33. doi:10.1145/2764454.

[6] Maxim Milakov and Natalia Gimelshein. “Online Normalizer Calculation for Softmax.” *arXiv preprint arXiv:1805.02867*, 2018.

[7] Samuel Williams, Andrew Waterman, and David Patterson. “Roofline: An Insightful Visual Performance Model for Multicore Architectures.” *Communications of the ACM* 52, no. 4 (2009), 65-76. doi:10.1145/1498765.1498785.

[8] Guy E. Blelloch. “Scans as Primitive Parallel Operations.” *IEEE Transactions on Computers* 38, no. 11 (1989), 1526-1538. doi:10.1109/12.42122.

[9] Xianyi Zhang, Qian Wang, and Yunquan Zhang. “Model-driven Level 3 BLAS Performance Optimization on Loongson 3A Processor.” In *Proceedings of the 2012 IEEE 18th International Conference on Parallel and Distributed Systems (ICPADS)*, pages 684-691, 2012. doi:10.1109/ICPADS.2012.97.

[10] Alejandro Duran, Julita Corbalán, and Eduard Ayguadé. “Evaluation of OpenMP Task Scheduling Strategies.” In *OpenMP in a New Era of Parallelism*, Lecture Notes in Computer Science 5004, pages 100-110. Springer, 2008. doi:10.1007/978-3-540-79561-2_9.

[11] R. Clint Whaley, Antoine Petitet, and Jack J. Dongarra. “Automated Empirical Optimization of Software and the ATLAS Project.” *Parallel Computing* 27, no. 1-2 (2001), 3-35. doi:10.1016/S0167-8191(00)00087-9.

[12] Alexander Heinecke, Greg Henry, Maxwell Hutchinson, and Hans Pabst. “LIBXSMM: Accelerating Small Matrix Multiplications by Runtime Code Generation.” In *Proceedings of SC16: The International Conference for High Performance Computing, Networking, Storage and Analysis*, pages 981-991, 2016. doi:10.1109/SC.2016.83.

\endgroup
