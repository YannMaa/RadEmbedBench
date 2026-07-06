# SLURM Job Templates

These are HPC-friendly templates that bind-mount the repo into the Apptainer
image (`radembedbench.sif`) and forward Hydra overrides as positional args.

| Script | Purpose |
| --- | --- |
| [smoke.sbatch](smoke.sbatch) | 5-min sanity run (`nvidia-smi` + dummy embed). Use first on every new cluster. |
| [embed.sbatch](embed.sbatch) | Single embedding-extraction run. Hydra overrides forwarded as args. |
| [sweep.sbatch](sweep.sbatch) | Hydra multirun array (`-m`) for cross-model / cross-seed sweeps. |
| [cbmir_repro.sbatch](cbmir_repro.sbatch) | Full CBMIR reproduction: embeds gallery + query splits, then runs retrieval/probe evaluation. |
| [medfmc_repro.sbatch](medfmc_repro.sbatch) | Full MedFMC reproduction: embeds train (support) + test (query) splits separately, then runs the Meta-Baseline shot curve. |
| [embedding_representation_geometry.sbatch](embedding_representation_geometry.sbatch) | Optional intrinsic-geometry metrics (RankMe, IsoScore, hubness, ...) on a pre-extracted `.npz`. |

Full env var reference and copy-pasteable commands for the three reproduction
scripts above: [`docs/HPC_RUNBOOK.md`](../../docs/HPC_RUNBOOK.md).

Build the image first (on a host with build privileges or via cluster build node):

```
apptainer build radembedbench.sif apptainer.def
```

Then submit:

```
sbatch scripts/slurm/smoke.sbatch
sbatch scripts/slurm/embed.sbatch model=rad_dino data=mimic_cxr seed=0
sbatch --array=0-11 scripts/slurm/sweep.sbatch \
    model=dummy,rad_dino,medimageinsight,biomedclip \
    seed=0,1,2 data=mimic_cxr
```

Adjust `--partition`, `--gres`, `--time`, and `DATA_ROOT` to match your
SLURM cluster's policy.
