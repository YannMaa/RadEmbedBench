# Hydra Configs

Composed via [config.yaml](config.yaml). Groups:

- `data/` — dataset configs. `dummy.yaml` is in-memory; real datasets are
  Phase-2 stubs (`mimic_cxr.yaml`, ...).
- `model/` — foundation-model configs. `dummy.yaml` works today; real models
  are stubs that gain `_target_` once Phase 2 wrappers exist.
- `eval/` — evaluation suites: `intrinsic_smoke`, `extrinsic_smoke`,
  `retrieval_smoke`. Phase 2 expands these into full KPI suites.
- `tracking/` — `wandb` (default) or `disabled` (CI).
- `paths/` — output / data / cache locations. Override on HPC.
- `experiment/` — full experiment overrides for ergonomic CLI use.

Examples:

```
# Smoke: dummy model + dummy data, no W&B
python scripts/embed.py +experiment=smoke

# Default: dummy + dummy + W&B
python scripts/embed.py

# Real run (Phase 2): pick model/data + override seed
python scripts/embed.py model=rad_dino data=mimic_cxr seed=7
```
