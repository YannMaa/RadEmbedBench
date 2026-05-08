# Non-Clinical-Use Statement (Draft for Thesis Section 4.3)

> This work is a representation-centric **research benchmark**. The framework,
> reproduced metrics, and any model rankings reported herein are intended solely
> for academic comparison of foundation-model embeddings. They are **not**
> validated for clinical decision-making, diagnostic use, triage, or any
> patient-facing deployment, and **do not constitute medical advice**.
>
> Specifically:
>
> 1. **Out of scope.** No clinical deployment, regulatory submission (CE / FDA),
>    or external reader study is conducted. Any retrieval-augmented "pseudo
>    reports" produced are evaluated only against ground-truth reports using
>    automated metrics; they are never released for clinical interpretation.
> 2. **No patient data leaves the trusted environment.** All MIMIC-CXR-derived
>    artifacts (images, reports, embeddings, attention maps) are processed and
>    stored exclusively on credentialed compute. Only aggregate metrics,
>    resolved configs, and hardware fingerprints are logged to external
>    experiment-tracking services (e.g., Weights & Biases). No image, no
>    report, and no per-patient embedding is ever transmitted.
> 3. **No protected-health-information (PHI) is sent to third-party APIs.**
>    Where large language models are used for retrieval-augmented reporting
>    refinement, only locally hosted weights are used — never an external
>    inference API.
> 4. **Reproducibility scope.** Model and dataset licenses (see
>    [licenses.md](licenses.md)) restrict redistribution; reproduction of
>    these results requires obtaining the same access credentials.
> 5. **Limitations openly stated.** This thesis explicitly does not perform
>    a fairness audit at deployment scale, a calibration study under domain
>    shift in production, or any human-in-the-loop reader evaluation. These
>    are outside the scope of a 6-month Master's thesis and are flagged as
>    future work.
>
> Any subsequent clinical translation of the methods discussed here would
> require an independent prospective study, supervised by qualified clinical
> investigators, with regulatory and ethics board approval.

---

**Reviewers:**

- Author: <YOU>
- Supervisor sign-off: <NAME>, <DATE>
- Second reviewer (optional): <NAME>, <DATE>

**Cross-references:**

- Thesis outline §4.3 (Explicitly out of scope).
- [docs/licenses.md](licenses.md) — license and redistribution terms.
- [docs/data_access.md](data_access.md) — credentialing and DUA status.
