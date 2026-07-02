# 2026-07-02 — Docs cleanup: new README, docs/README, backlog system, PLAN.md update

**Branch:** `dev_reproduction`  
**Commit(s):** (pending — uncommitted at time of writing)  
**Author:** Yannis Maag

---

## Added

- `docs/README.md` (replaced generic stub) — focused project overview with benchmark metric coverage matrix, 2×2 model taxonomy, full dataset table with FM exposure risk column, preprocessing pipeline table; links to RESEARCH_BRIEF.md
- `docs/backlog/README.md` — format guide for the backlog system; entry format; instructions for the Cursor Automation; index table
- `docs/backlog/2026-07-02_dev_reproduction_669d678.md` — first hand-written backlog entry covering Phase 2 implementation (commit 669d678)
- `docs/Meeting_Notes_ResearchBrief_290626.docx` — moved here from `ideas/` for safe-keeping

---

## Changed

- `README.md` — full rewrite: phase status table (0 ✅, 1 ✅, 2 🔄, 3 planned), HPC quickstart section, updated repo layout tree, removed all Phase-0-only notes and stale checklist references
- `PLAN.md` — Phase 1 marked complete with artifact pointers; Phase 2 split into "Done (commit 669d678)" and "Remaining (HPC required)" sub-sections; mermaid diagram updated with phase state annotations; cross-cutting requirements section added; removed reference to deleted `cursor_master_thesis_checklist_for_mach.md`

---

## Removed / Rejected

- `cursor_master_thesis_checklist_for_mach.md` — exported Cursor chat from 2026-05-08; superseded by PLAN.md + RESEARCH_BRIEF.md
- `ideas/RESEARCH_BRIEF.md` — stale draft with incorrect model specs (ViT-B/14 instead of ViT-L/14 for RAD-DINO); canonical at `docs/RESEARCH_BRIEF.md`
- `docs/benchmark_selection.md` — Phase 1 complete; rationale fully captured in RESEARCH_BRIEF.md; no longer needed as a separate file
- `Literature/reproduction_selection_rubric.md` — M1 complete; rubric no longer needed
- `ideas/` folder — now empty after moving .docx and deleting stale .md

---

## Thesis notes

- **Ch. 2 — Related Work / Benchmark Selection**: `docs/README.md` benchmark coverage matrix directly maps to the "Which benchmarks and why" narrative; the FM exposure risk table is key evidence for the "limitations and threats to validity" section
- **Ch. 3 — Methods / Dataset section**: the full dataset table (access, # images, labels, FM exposure) can be adapted directly into Table X of the Methods chapter
- **Appendix — Reproducibility**: the backlog system itself is a methodological contribution — automated change logging tied to git pushes demonstrates rigorous provenance tracking
