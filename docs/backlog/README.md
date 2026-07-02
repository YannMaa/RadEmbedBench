# docs/backlog/ — Change Log

This folder is a compressed, thesis-oriented change log for the RadEmbedBench
project. It is the primary source you will draw on when writing the Methods,
Implementation, and Discussion chapters of the thesis.

---

## How entries are created

A **Cursor Automation** fires on every git push to this repository. It reads
the commit diff, determines what was added, changed, or removed, and creates
a new entry file here. The file is left as an **uncommitted change** — you
review it, edit if needed, and include it in your next commit.

If a push consists only of modifications inside `docs/backlog/` itself, the
automation skips it to prevent infinite loops.

---

## Entry format

Each entry is a Markdown file named `YYYY-MM-DD_<branch>_<short-sha>.md`:

```markdown
# YYYY-MM-DD — <short description>

**Branch:** `<branch-name>`  
**Commit(s):** `<sha>`  
**Author:** <name>

## Added
- <new module / file / feature>

## Changed
- <updated behaviour, refactor, config change>

## Removed / Rejected
- <deleted file or abandoned approach — keep these entries, never delete them>

## Thesis notes
- Ch. X (<chapter name>): <one-liner on how this maps to a thesis section>
```

**Important:** Entries for rejected or abandoned ideas must be **kept**, not
deleted. They document what was tried and why it was dropped — this is
valuable material for the Discussion / Limitations section.

---

## Index

| Date | Branch | Summary |
|------|--------|---------|
| 2026-07-02 | `dev_reproduction` | Phase 2 full implementation — CBMIR, MedFMC, intrinsic metrics, BiomedCLIP pilot |
| 2026-07-02 | `dev_reproduction` | Docs cleanup — new README, docs/README, backlog system, PLAN.md update |
