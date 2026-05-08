# Secrets Handling

## Rules

1. **Never** commit `.env`, API keys, JWTs, SSH keys, or PhysioNet credentials.
   The pre-commit `detect-private-key` hook will block obvious cases; the
   `.gitignore` covers `.env` and `.env.*`.
2. The repo only ships [.env.example](../.env.example). Copy it to `.env`
   and populate locally.
3. On HPC, set secrets via your shell rc (e.g. `~/.bashrc.local`) or a
   per-job module. **Never** echo secrets into SLURM `--output` files
   (the templates use `${WANDB_API_KEY:-}` so a missing key is silent).
4. PHI is **never** sent to W&B, codecarbon, or any external service. Only
   metrics, configs, and hardware fingerprints leave the host. This is a
   structural property of [`radembedbench/utils/tracking.py`](../radembedbench/utils/tracking.py)
   — the `RunContext` API exposes only `log_metrics` and `log_summary`.

## Required tokens by phase

| Token | Phase needed | Where to get it |
| --- | --- | --- |
| `WANDB_API_KEY` | 0 (optional in CI) | <https://wandb.ai/authorize> |
| `HF_TOKEN` | 2 (gated models) | HF settings, fine-grained read-only |
| `NGC_API_KEY` | 2 (NV-Reason-CXR) | NGC catalog |
| PhysioNet credentials | 2 (MIMIC-CXR / VinDr) | per-user |

## What to do if a token leaks

1. Revoke the token at the issuer immediately.
2. `git log -p -S "<leaked-string>"` to identify the commit.
3. Use `git filter-repo` to rewrite history; force-push only after supervisor sign-off.
4. Open an incident note in `docs/incidents/<date>.md`.
