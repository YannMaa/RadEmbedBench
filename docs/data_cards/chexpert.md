# Data Card — CheXpert

## Identity

- Name: CheXpert
- Version: 1.0
- Source URL: <https://stanfordaimi.azurewebsites.net/datasets/8cbd9ed4-2eb9-4565-affc-111cf4f7ebe2>
- License: Stanford AIMI license
- Retrieved on: <YYYY-MM-DD>
- Local path: `<scratch>/chexpert/`

## Composition

- Task: 14-label CXR classification with uncertainty markers.
- Modality: CXR (PA / AP / lateral).
- N images: ~224k; N patients: ~65k.
- Subgroups: sex, age, view.

## Splits

- Official train/valid/test splits.
- Manifest hash: <fill via DVC>

## Privacy / PHI status

- De-identified.

## Known biases / caveats

- Stanford-only institution.
- Uncertainty labels need an explicit policy (treat as positive / negative / drop) — record per experiment.

## Citations

- Irvin, J. et al. *CheXpert: A Large Chest Radiograph Dataset with Uncertainty Labels and Expert Comparison.* AAAI 2019.
