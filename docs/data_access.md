# Dataset Access Tracker

Update this file every time you submit, get approved, or hit a blocker on a
dataset request. It is your operational dashboard for the next 4 weeks; the
thesis Methods chapter will cite it directly.

Status legend: `not_started` → `applied` → `pending_review` → `approved` →
`downloaded` → `verified`. Use `blocked` if review stalls.

## Datasets

### MIMIC-CXR-JPG (PhysioNet credentialed)
- Required-by: Phase 2 (Month 2-4, M2)
- Action: PhysioNet credentialing + CITI training + DUA signature
- Owner: <YOU>
- Status: `not_started`
- Applied: <YYYY-MM-DD>
- Approved: <YYYY-MM-DD>
- Storage path: `<scratch>/mimic-cxr-jpg/`
- License: PhysioNet Credentialed Health Data License (research-only, no redistribution)
- Notes: 2-4 week lead time. Critical path. Same credentialing also unlocks VinDr-CXR.

### CheXpert (Stanford AIMI)
- Required-by: Phase 2
- Action: Stanford AIMI access form
- Owner: <YOU>
- Status: `not_started`
- Applied: <YYYY-MM-DD>
- Approved: <YYYY-MM-DD>
- Storage path: `<scratch>/chexpert/`
- License: Stanford AIMI license (academic, no redistribution)
- Notes: Days-long approval typically.

### NIH ChestX-ray14 (Wang et al. 2017)
- Required-by: Phase 2 (OOD comparison)
- Action: open download (NIH Box / Kaggle mirror)
- Owner: <YOU>
- Status: `not_started`
- Applied: n/a
- Approved: n/a
- Storage path: `<scratch>/nih-chestxray14/`
- License: open (CC0 derivative)
- Notes: ~45 GB, 14 pathology labels, no patient-level metadata.

### PadChest (BIMCV)
- Required-by: Phase 2 (OOD / distributional diversity)
- Action: BIMCV registration form
- Owner: <YOU>
- Status: `not_started`
- Applied: <YYYY-MM-DD>
- Approved: <YYYY-MM-DD>
- Storage path: `<scratch>/padchest/`
- License: PadChest license (academic, attribution required)
- Notes: 174 findings, Spanish reports (translation may be needed for retrieval).

### VinDr-CXR (PhysioNet credentialed)
- Required-by: Phase 2 (localization probes via bbox)
- Action: covered by MIMIC-CXR credentialing; sign DUA
- Owner: <YOU>
- Status: `not_started`
- Applied: <YYYY-MM-DD>
- Approved: <YYYY-MM-DD>
- Storage path: `<scratch>/vindr-cxr/`
- License: PhysioNet credentialed
- Notes: Only dataset with bounding boxes — required for localization KPIs.

### OpenI / Indiana CXR
- Required-by: Phase 2 (small image-report sanity benchmark)
- Action: open via NLM (<https://openi.nlm.nih.gov/>)
- Owner: <YOU>
- Status: `not_started`
- Storage path: `<scratch>/openi/`
- License: NLM open data
- Notes: ~7k image-report pairs. Useful for fast iteration.

### RSNA Pneumonia (Kaggle)
- Required-by: Phase 2 (frozen-feature detection probe)
- Action: Kaggle competition rules accept
- Owner: <YOU>
- Status: `not_started`
- Storage path: `<scratch>/rsna-pneumonia/`
- License: Kaggle competition rules (academic OK)

### SIIM-ACR Pneumothorax (Kaggle)
- Required-by: Phase 2 (optional segmentation probe)
- Action: Kaggle competition rules accept
- Owner: <YOU>
- Status: `not_started`
- Storage path: `<scratch>/siim-acr-pneumothorax/`
- License: Kaggle competition rules

## Models / Checkpoints

### MedImageInsight (Microsoft)
- Action: verify distribution channel (HF or Azure ML) + license
- Owner: <YOU>
- Status: `not_started`
- License: TBD (verify)
- Notes: confirm before any download.

### RAD-DINO (Microsoft)
- Action: HF gated-access request to `microsoft/rad-dino`
- Owner: <YOU>
- Status: `not_started`
- License: MSR-LA (research only) — verify on HF model card

### NV-Reason-CXR-3B (NVIDIA)
- Action: NGC catalog account + EULA
- Owner: <YOU>
- Status: `not_started`
- License: NVIDIA AI Enterprise EULA (verify)
- Notes: 3B parameters; runtime feasibility uncertain on student GPU quota.

### BiomedCLIP (Microsoft)
- Action: HF download + license check
- Owner: <YOU>
- Status: `not_started`
- License: MIT (verify on model card)

## Open issues / blockers

- [ ] (Add any rejection / additional-info-required emails here.)
