# Compute Budget (Memo)

A conservative GPU-h estimate per phase, sized for a single A100 (40 GB) or
equivalent. Refresh monthly; reconcile against actual SLURM usage in
`results/slurm/`.

## Quotas (fill in)

- HPC partition: <PARTITION>
- GPU type: <A100/H100/L40/...>
- Per-job quota: <e.g. 24 h, 1 GPU>
- Monthly quota: <total GPU-h>

## Budget by phase (estimates)

### Phase 0 (Setup, weeks 1-2)
- Smoke runs only. **Negligible** (~1 GPU-h total).

### Phase 2 — Reproduction (months 2-4)
Frozen embedding extraction over 4 core models × 4 datasets × 3 splits.
Per-model rough cost (CXR images, batch=64, A100):
- MedImageInsight: ~1.5 GPU-h per 100k images
- RAD-DINO: ~1 GPU-h per 100k images
- BiomedCLIP: ~0.7 GPU-h per 100k images
- NV-Reason-CXR-3B: **uncertain** — first measure on 1k images, abort if it would exceed monthly quota.

Total estimate, MIMIC-CXR (~377k) + CheXpert (~224k) + NIH (~112k) + PadChest (~160k) ≈ 870k images:
- 4 models × 870k images × ~1 GPU-h/100k ≈ **~35 GPU-h** (excluding NV-Reason-CXR).
- Add 50% buffer for re-runs / pooling-ablation: **~50 GPU-h**.

Probes and shot-curves (linear / kNN are ~free; MLP and LoRA cost):
- Linear / kNN: CPU-only after embeddings exist. **0 GPU-h**.
- MLP probes × 5 seeds × 14 pathologies × 4 models: ~10 GPU-h.
- LoRA adapters × 4 models × 3 datasets: ~30 GPU-h.

Phase 2 subtotal (excluding NV-Reason-CXR): **~90-100 GPU-h**.

### Phase 3 (months 4-6)
- Option A (Bayesian meta-regression): mostly CPU; ~5 GPU-h optional for NUTS warmup on GPU.
- Option B (Retrieval-augmented reporting): 4 models × FAISS index (CPU-only) + LLM refinement (~10 GPU-h if running a local LLM; ~0 if API only — NEVER send PHI).

Phase 3 subtotal: **10-30 GPU-h**.

### Buffer / contingency
+ 20% buffer.

## Summary

| Item | Estimate (GPU-h) |
| --- | --- |
| Phase 0 | 1 |
| Phase 2 (excl. NV-Reason-CXR) | 100 |
| NV-Reason-CXR (decision after pilot) | 0-200 |
| Phase 3 | 30 |
| Buffer (20 %) | 30 |
| **Total** | **~160 GPU-h** (or up to 360 if NV-Reason-CXR proceeds) |

## Decision rules

1. If first 1k-image NV-Reason-CXR pilot exceeds 5 GPU-h, **drop NV-Reason-CXR**
   and document the exclusion in the thesis (the outline explicitly allows this).
2. Track running spend weekly in this file. If >70 % of monthly quota is used by
   week 3 of a month, freeze new sweeps.
3. CO2 logged via codecarbon for every run; aggregate before final submission.
