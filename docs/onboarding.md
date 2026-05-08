# Phase 0 Onboarding Checklist (Human-Only Steps)

These are the things only you can do. Items 1-3 are critical path and must
start in week 1, because approvals take days to weeks.

Tick the boxes (`[ ]` -> `[x]`) as you complete each step, and update
[data_access.md](data_access.md) with the actual dates.

## 1. PhysioNet credentialing for MIMIC-CXR (week 1, lead time 2-4 weeks)

- [ ] Create PhysioNet account at <https://physionet.org/>.
- [ ] Complete CITI **"Data or Specimens Only Research"** course (~4-6 h, free).
      Upload completion certificate to PhysioNet.
- [ ] Submit credentialing application; await reviewer approval.
- [ ] Once approved, sign the **MIMIC-CXR-JPG** Data Use Agreement.
- [ ] Same credentialing covers **VinDr-CXR** — sign that DUA too.
- [ ] Record dates in [data_access.md](data_access.md).

## 2. HuggingFace gated-model access requests (week 1)

- [ ] Create / verify HuggingFace account; create a fine-grained access token
      with `read` on gated repos. Save it to your local `.env` only.
- [ ] Request access to `microsoft/rad-dino` (gated).
- [ ] Verify license and download path for **MedImageInsight** (HF / Azure ML).
- [ ] Verify HF mirror of **BiomedCLIP** (`microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224`).
- [ ] Create NGC account; accept EULA for **NV-Reason-CXR-3B**.

## 3. Other dataset access forms (week 1, parallel)

- [ ] **CheXpert** — Stanford AIMI form.
- [ ] **NIH ChestX-ray14** — open download (Box / Kaggle).
- [ ] **PadChest** — BIMCV registration.
- [ ] **OpenI / Indiana CXR** — open via NLM.
- [ ] **RSNA Pneumonia** — Kaggle competition rules.
- [ ] **SIIM-ACR Pneumothorax** — Kaggle competition rules.

## 4. Compute access (week 1)

- [ ] Confirm HPC username, SLURM account / partition / GPU type.
- [ ] Note per-job and per-month GPU-h quotas in
      [compute_budget.md](compute_budget.md).
- [ ] Verify Apptainer is available (`apptainer --version`); fall back to
      Singularity if needed.
- [ ] Reserve a scratch path for raw images and a project path for embeddings
      and results. Record both in [paths/default.yaml](../configs/paths/default.yaml)
      via the `RADEMBEDBENCH_ROOT` env var on the cluster.

## 5. Account creation (week 1, fast)

- [ ] **Weights & Biases** (free academic tier) — create project
      `radembedbench`, save API key to local `.env`.
- [ ] **OSF** account for Phase 2/3 pre-registration.

## 6. Supervisor sync (week 1-2)

- [ ] Confirm repo visibility policy (private until submission?).
- [ ] Confirm thesis LaTeX template + citation style early.
- [ ] Agree on Phase 3 decision-gate criteria.
- [ ] Get sign-off on [non_clinical_use.md](non_clinical_use.md).

## 7. License / governance review (week 2)

- [ ] Walk through [licenses.md](licenses.md) and verify every row.
- [ ] Audit data flow: **no patient reports / images / embeddings** are sent
      to any external API. W&B logs metrics + configs + hardware only.
- [ ] Sign off on `non_clinical_use.md` with supervisor.

## 8. Repository hygiene (parallel, in your local clone)

- [ ] `make env` (creates `.venv` via uv).
- [ ] `make precommit-install` (sets up the git pre-commit hooks).
- [ ] `make smoke` (runs the dummy embed pipeline end-to-end).
- [ ] `make test` (runs pytest, all green).
- [ ] Push the initial commit; add the remote (`origin`) once supervisor has
      confirmed visibility policy.

## Phase 0 done definition

- All boxes above ticked or, where blocked, the blocker recorded in
  [data_access.md](data_access.md).
- `make smoke && make test && make lint` are green locally.
- HPC `make slurm-smoke` returns exit 0 with a clean `nvidia-smi` log.
- Every model and dataset row in [licenses.md](licenses.md) is verified or
  marked **TBD with owner + due-date**.
