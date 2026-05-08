# Data Card — MIMIC-CXR-JPG

## Identity

- Name: MIMIC-CXR-JPG
- Version: 2.0.0
- Source URL: <https://physionet.org/content/mimic-cxr-jpg/>
- License: PhysioNet Credentialed Health Data License v1.5.0
- Retrieved on: <YYYY-MM-DD>
- Local path: `<scratch>/mimic-cxr-jpg/`

## Composition

- Task: classification (CheXpert 14 labels) + reports
- Modality: CXR (PA / AP / lateral)
- Label space: 14 CheXpert categories (positive / negative / uncertain / blank)
- N images: ~377k; N patients: ~65k; N studies: ~227k.
- Subgroups: view (PA / AP / lateral), age, sex (from MIMIC-IV linkage if available).

## Splits

- Patient-level splits: official splits provided in `mimic-cxr-2.0.0-split.csv`
- Manifest hash: <fill via DVC>

## Privacy / PHI status

- De-identification: yes (PhysioNet de-identification protocol).
- Re-identification risk: low but non-zero — bound by DUA.
- Storage policy: credentialed compute only. No reports or images leave the
  local environment under any circumstances.

## Known biases / caveats

- US single-institution (BIDMC).
- Long-tail label distribution.

## Citations

- Johnson, A. E. W. et al. *MIMIC-CXR-JPG, a large publicly available database of labeled chest radiographs.* (2019).
