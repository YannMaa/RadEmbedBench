# Benchmark Selection Decision Memo (drafted in Phase 1)

This memo will be filled in at the end of Phase 1 and locks the choice of
1-2 benchmarks to reproduce in Phase 2.

## Candidates

1. **Li et al. 2025 — "From Embeddings to Accuracy"** (Phase-2 candidate #1)
2. **Aerts et al. 2025 — FM Embeddings for Tumor Biomarkers**
3. **Dombrowski et al. 2025 — Image Retrieval Score (IRS)** (Phase-2 candidate #3)
4. **Wang et al. 2023 — Real-World FM Adaptation Benchmark**

## Selection criteria

- Code availability (closed-source = strong negative).
- License compatibility with the planned dataset access.
- Coverage of intrinsic (geometry) vs extrinsic (downstream) KPIs.
- Match with thesis RQs (RQ1-RQ5).

## Decision

To be drafted at the end of Phase 1 (Month 2 / M1).

## Reproduction tolerance

- Tier 1 ("re-run their code"): aim for ±2 % absolute error on headline metric.
- Tier 2 ("re-implement from paper"): aim for ±5 % and document deviations.
