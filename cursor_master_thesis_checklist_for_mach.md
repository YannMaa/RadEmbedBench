# Master thesis checklist for machine learning
_Exported on 5/8/2026 at 11:07:30 GMT+2 from Cursor (3.1.17)_

---

**User**

Du bist  Machine Learning Research Engineer in einer top Uni der Welt und sollst die Aufgaben und Ziele in @Master_Thesis_Outline_260312.pdf erfüllen. erstelle  bitte eine Checkliste was ich alles machen sollte für die Arbeit was sowas beinhaltet wie ich testen sollte, welche Metriken, Methodiken, Analysen usw. um es auch richtig zu vergleichen bzw wie ich die Modelle durch die Embeddings richtig berwerten kann usw. um das Ziel für meine Arbeit zu erfüllen. Ich habe dir schonmal relevante Literatur angehängt in @Literatur/ . Die core Ziele usw. steht alles in @Master_Thesis_Outline_260312.pdf . Erstelle mir wie gesat eine ausgefeilte top Checkliste mit der ich eine 1.0 Masterarbeit abschließen kann. Das soll mir später auch als Leitdfaden dienen. 

---

**Cursor**

Ich habe das Thesis-Outline und die Literatur durchgesehen. Hier ist eine umfassende, auf 1.0-Niveau ausgelegte Master-Thesis-Checkliste, die als Leitfaden für deine gesamte Arbeit dient. Sie ist phasenweise organisiert (analog zu deinem Outline) und integriert konkrete Metriken, Datensätze, Methoden und Validierungsstrategien.

---

# Master-Thesis Leitfaden-Checkliste

**Titel:** Comparing Vision-Language Foundation Models for Radiology – A Representation-Centric Evaluation of Embeddings for Reporting and Detection Tasks

---

## Phase 0 – Setup & Infrastruktur (Woche 1–2)

### 0.1 Projekt- & Code-Hygiene
- [ ] Mono-Repo Struktur anlegen: `data/`, `models/`, `embeddings/`, `evals/` (intrinsic/extrinsic/retrieval), `notebooks/`, `configs/`, `results/`, `thesis/`
- [ ] Reproduzierbarkeit: `pyproject.toml` (oder `uv`), `requirements-lock.txt`, `Dockerfile`, `Makefile` mit Targets `make embed | probe | retrieve | report`
- [ ] Experiment-Tracking: **Weights & Biases** oder **MLflow** + **Hydra** für Konfigurationen
- [ ] Daten- & Modell-Versionierung: **DVC** oder **HuggingFace Datasets-Hash**, fixe `model_revision`/`commit_sha`
- [ ] Globale Seeds (Numpy, Torch, CUDA-deterministic), Logging des HW/SW-Stack pro Run
- [ ] Compute-Plan: GPU-Stunden-Budget pro Modell/Phase abschätzen (FM-Inferenz vs. Adapter-Training)

### 0.2 Ethik, Lizenz, Daten-Governance
- [ ] Datennutzungsverträge (DUA) für **MIMIC-CXR** (PhysioNet Credentialing + CITI-Training) frühzeitig stellen
- [ ] Lizenz-Tabelle für jedes Modell (MedImageInsight, RAD-DINO, NV-Reason-CXR, BiomedCLIP) und Datensatz dokumentieren
- [ ] PHI-De-Identification-Status pro Datensatz prüfen, kein Upload von Reports zu externen APIs
- [ ] Statement zu „nicht-klinischem Einsatz" für die Thesis vorbereiten (bereits in Section 4.3)

---

## Phase 1 – Literatur-Survey & Benchmark-Auswahl (Monat 1–2, M1)

### 1.1 Strukturierter Literatur-Review
- [ ] **PRISMA-leichte** Vorgehensweise: Suchstrings, Inklusion/Exklusion, Zotero-Export, Konzept-Matrix (Modell × Metrik × Modalität × Aufgabe)
- [ ] Pflichtlektüre vollständig durchgearbeitet & exzerpiert:
  - Li et al. 2025 – *From Embeddings to Accuracy* (Reproduktionskandidat #1)
  - Codella et al. 2024 – *MedImageInsight*
  - Pérez-García et al. 2025 – *RAD-DINO*
  - Zhang et al. 2025 – *BiomedCLIP*
  - Aerts et al. 2025 – *FM Embeddings for Tumor Biomarkers* (Reproduktionskandidat #2)
  - Dombrowski et al. 2025 – *IRS* (Reproduktionskandidat #3)
  - Paschali et al. 2025 – *FM in Radiology Survey*
  - Muennighoff et al. 2023 + MMTEB 2025 – *MTEB-Blueprint*
  - Tian et al. 2020 – *Good Embedding is All You Need*
  - Wang et al. 2023 – *Real-World FM Adaptation Benchmark*
- [ ] Ergänzende, nicht im Outline aber kritisch wichtige Referenzen:
  - Wang & Isola 2020 – *Alignment & Uniformity*
  - Ethayarajh 2019 – *Anisotropy/Isotropy*
  - Garrido et al. 2023 – *RankMe* (Effective Rank ohne Labels)
  - Roy & Vetterli 2007 – *Effective Rank*
  - Radovanović et al. 2010 – *Hubness*
  - Tipping & Bishop / **Facco TwoNN** – Intrinsic Dimension
  - Kornblith et al. 2019 – *Better ImageNet Models Transfer Better?*
  - Smith et al. 2023 – **CheXbert / RadGraph / RadCliQ / GREEN-Score** für Reporting-Metriken
  - Boecking et al. 2022 – *MGCA*; Huang et al. 2021 – *GLoRIA*; Zhang et al. 2022 – *ConVIRT* (CXR-VLM Baselines)

### 1.2 Konzeptmatrix erstellen (Pflicht-Artefakt für Thesis Kapitel 2)
- [ ] Tabelle: *Embedding-KPI × theoretische Motivation × Implementation × bekannte Schwächen × verfügbare Code-Refs*
- [ ] Tabelle: *Benchmark-Framework × Domäne × Tasks × abgedeckte KPIs × Limitationen für Medizin*
- [ ] **Gap-Analyse**: Welche Achsen (anatomical consistency, pathology-aware retrieval, distributional diversity) sind in MTEB-Stil-Frameworks unterrepräsentiert? → Begründung deiner Beiträge

### 1.3 Benchmark- & Reproduktionsauswahl
- [ ] 1–2 Reproduktionskandidaten finalisieren (Empfehlung: **Li et al. 2025** + **Dombrowski IRS**), schriftliche Begründung
- [ ] Decision-Memo im Repo (`docs/benchmark_selection.md`) mit Auswahlkriterien

**Deliverable M1:** Literatur-Review-Kapitel-Draft (15–25 S.), Konzeptmatrix, Benchmark-Auswahl-Memo, lauffähige Umgebung.

---

## Phase 2 – Reproduktion & Validierung (Monat 2–4, M2)

### 2.1 Datensätze (CXR Core Scope)

**Pflicht:**
- [ ] **MIMIC-CXR-JPG** + Reports + CheXpert-Labels (Trainings-/Eval-Pool, ~377k Bilder)
- [ ] **CheXpert** (14 Pathologien, offizielle Splits)
- [ ] **NIH ChestX-ray14** (Wang et al. 2017, OOD-Vergleich)

**Stark empfohlen für Generalisierung & Diversität:**
- [ ] **PadChest** (multi-Label, spanisch annotiert, 174 Findings) – OOD/Distributionsdiversität
- [ ] **VinDr-CXR** (mit Bounding Boxes – ermöglicht Lokalisierungs-Probes)
- [ ] **OpenI / Indiana CXR** (kleinerer image-report-Benchmark – Reporting-Sanity)
- [ ] **RSNA Pneumonia** (Detektion, frozen-feature-Probe)
- [ ] **SIIM-ACR Pneumothorax** (Segmentierung – optional, Linear-Probe-Baseline)

**Dataset-Hygiene:**
- [ ] Patient-level Splits (nie Patient-Leakage), feste Seeds, Hash der Splits committen
- [ ] Subgruppen-Manifest: Sex, Alter, View (PA/AP/Lateral), Geräte/Scanner – für Fairness-/Subgruppenanalyse
- [ ] Duplikat-/Near-Duplicate-Detection (perceptual hash) gegen Train-Test-Leak FM ↔ Eval

### 2.2 Kandidatenmodelle & Baselines
**Core (laut Outline):**
- [ ] Microsoft **MedImageInsight**
- [ ] Microsoft **RAD-DINO**
- [ ] NVIDIA **NV-Reason-CXR-3B** (sofern Inferenz-feasible – sonst dokumentieren)
- [ ] **BiomedCLIP** (Zhang et al. 2025) als image-text-Embedding-Vergleich

**Wichtige Baselines (nicht-medizinisch, für RQ3 unverzichtbar!):**
- [ ] **DINOv2** (ViT-L/14) – allgemeines self-supervised Baseline
- [ ] **OpenAI CLIP ViT-L/14** & **OpenCLIP** – allgemein-domain VLM
- [ ] **ImageNet-supervised ViT/ResNet** – klassische Baseline
- [ ] *Optional:* SigLIP, EVA-02 für stärkere allgemeine VLM-Vergleiche

### 2.3 Embedding-Extraktion-Protokoll (kritisch für Vergleichbarkeit!)
- [ ] **Eingabe-Pipeline pro Modell dokumentieren**: Resize, Crop, Normalisierungs-Statistiken (NIE Modell-Norm verwechseln)
- [ ] **Pooling-Strategie**: CLS-Token vs. Mean-Pool vs. Attention-Pool – pro Modell konsistent, dokumentiert, **Ablation** durchführen
- [ ] **L2-Normalisierung**: Embeddings vor allen geometrischen Metriken normalisieren – aber auch raw-Versionen speichern (z.B. für Effective Rank)
- [ ] **Frozen Features only** in Phase 2; alle Modelle in `eval()`, `torch.no_grad()`, mixed-precision konsistent
- [ ] Embeddings als `float32` plus `float16`-Variante speichern (Speicher-Test der Metriken)
- [ ] Sanity-Check: Identitätsbild → Identitäts-Embedding; einfache Augmentation → cos-sim > 0.9

### 2.4 Intrinsische Embedding-KPIs (RQ1)

**Klassen-Separabilität (gelabelt):**
- [ ] **Linear-Probe Accuracy** (logistic regression, `liblinear`/`saga`, mit & ohne L2-Norm) – Goldstandard
- [ ] **kNN-Classifier Accuracy** (k ∈ {1,5,10,20}, cosine + L2)
- [ ] **Silhouette Coefficient**, **Davies-Bouldin**, **Calinski-Harabasz**
- [ ] **Fisher-Diskriminanz-Ratio** (Within-/Between-Klassen-Streuung)
- [ ] **CKA / Linear-CKA** zwischen Modellpaaren (Repräsentations-Ähnlichkeit, Kornblith et al.)

**Geometrie / globale Struktur (label-frei):**
- [ ] **Isotropy / IsoScore** (Rudman et al. 2022) und Cosine-Mean-Score (Ethayarajh)
- [ ] **Effective Rank** (Roy & Vetterli) und **RankMe** (Garrido et al. 2023, label-free)
- [ ] **Intrinsic Dimension** via **TwoNN** (Facco), MLE (Levina-Bickel), PCA-95%
- [ ] **Alignment & Uniformity** (Wang & Isola) – nur für image-text-Modelle
- [ ] **Hubness**: Skewness der k-Occurrence-Verteilung, Robin-Hood-Index
- [ ] **Anisotropie** (Cosine-Distance der Embedding-Mittelwerte)

**Distributionsabdeckung / Diversität:**
- [ ] **Image Retrieval Score (IRS)** nach Dombrowski et al. – sowohl auf Trainings- als auch Eval-Distribution
- [ ] **Vendi Score** (Friedman & Dieng 2023) als zweite Diversitätsperspektive
- [ ] **Coverage / Density** Metriken (Naeem et al. 2020) als Brücke zu Generative-Eval

**Cluster-/Topologie-Visualisierung (qualitativ aber zwingend):**
- [ ] UMAP + t-SNE pro Modell, eingefärbt nach Pathologie/Sex/Scanner/Dataset (Domain-Shift sichtbar?)
- [ ] PCA-Scree-Plots für Effective-Dim-Intuition

### 2.5 Extrinsische Downstream-KPIs (RQ2)

**Adaptions-Protokolle (alle mit fixiertem FM-Backbone!):**
- [ ] **Linear Probe** (logistische Regression, kein FT)
- [ ] **MLP-Probe** (1 Hidden-Layer, ablation depth)
- [ ] **kNN-Probe** (parameterfrei, k-Sensitivität)
- [ ] **Adapter / LoRA** auf finalen Blocks (Houlsby/Hu) – „lightweight adapter" lt. Outline
- [ ] **Linear Probe + Class-Balanced Loss** für Long-Tail-Pathologien (CheXpert)

**Sample-Effizienz / Few-Shot-Skalierung (Kern für RQ2):**
- [ ] Shot-Curves: n ∈ {1, 4, 8, 16, 32, 64, 128, 256, 1k, full} pro Klasse, **5–10 Seeds**
- [ ] **Area Under Sample-Efficiency-Curve (AUSE)** als kompaktes KPI
- [ ] **Slope** der Log-Daten-Performance-Kurve (Daten-Effizienz-Exponent)

**Klassifikationsmetriken (multi-label, CXR):**
- [ ] **Macro/Micro AUROC**, **AUPRC** (wichtiger als AUROC bei seltenen Pathologien!), **F1**, **MCC**
- [ ] **Per-Class Performance-Tabelle** (vermeidet Macro-Verzerrung)
- [ ] **Top-k Accuracy** für Reporting-Triage-Szenarien
- [ ] **Calibration**: ECE, MCE, **Brier-Score**, Reliability-Diagrams; ggf. Temperature-Scaling
- [ ] **Robustness/OOD**: Train MIMIC → Test PadChest/VinDr-CXR, Performance-Drop quantifizieren
- [ ] **Fairness/Subgruppen**: AUC-Gap nach Sex/Alter/Scanner

**Lokalisierungs-Probe (optional aber wertvoll):**
- [ ] Bbox-IoU/Pointing-Game auf VinDr-CXR mit Saliency oder Grad-CAM
- [ ] Patch-Token-kNN für region-level retrieval

### 2.6 Reproduktionsergebnisse vs. publizierte Baselines
- [ ] Numerischer Reproduktions-Vergleich (Tabelle: published vs. ours, Δ%, 95% CI)
- [ ] Diskrepanzen-Memo: Was reproduziert nicht und warum? (Daten-Splits, Augmentation, Pooling, Hardware)
- [ ] **Pre-Registration** der Phase-3-Hypothesen vor dem Decision-Gate (OSF o.ä.) → schützt vor p-Hacking-Vorwürfen

**Deliverable M2:** Lauffähige End-to-End-Pipeline auf ≥ 2 FMs, vollständig reproduzierte Baseline-Tabelle, Decision-Memo Phase 3.

---

## Phase 3 – Eigener Beitrag (Monat 4–6, M3)

### Option A – Theorie / Bayessche Meta-Regression
- [ ] **Datensatz für Meta-Regression**: Long-format Tabelle (model, metric_KPI_value, task, shots, downstream_score) mit ≥ 100 Triples
- [ ] Hierarchisches Modell: random effects für *Modell*, *Task*, *Datensatz*, fixed effects für intrinsische KPIs
- [ ] Implementation in **NumPyro** oder **PyMC**; HMC/NUTS, R̂ < 1.01, ESS > 1000
- [ ] **Variable-Selection-Priors**: Spike-and-Slab, **Horseshoe**, **Regularized Horseshoe** – Vergleich
- [ ] **Posterior Inclusion Probabilities (PIPs)** pro KPI berichten → Antwort auf RQ1
- [ ] **Posterior Predictive Distributions** für unbekannte Modelle, Calibration-Plot der Vorhersage
- [ ] **Uncertainty-aware Modell-Ranking**: P(Model A > Model B | data), Plackett-Luce-Posteriors
- [ ] **PAC-Bayes-Bounds**: McAllester / Catoni-Bound auf Linear-Probe-Generalisierung; Korrelation Bound vs. tatsächlicher Gap
- [ ] **Sensitivitätsanalyse** der Priors (Half-Cauchy vs. Half-Normal etc.)
- [ ] **Composite-KPI** aus PIPs ableiten und ex-post auf Hold-out validieren

### Option B – Framework-Erweiterung für Medical Imaging & Auto-Reporting
- [ ] **Anatomical-Consistency-Metric**: bei Augmentationen (Rotation, Mirror Lateral-Flip-Verbot bei Herzposition!) – cos-sim sollte hoch bleiben, aber Pathologie-Lokalisierung erhalten
- [ ] **Pathology-Aware Retrieval**: Recall@k konditioniert auf gleiche Pathologie + ähnliche Schwere; nDCG mit klinischem Relevanzlabel
- [ ] **IRS-Erweiterung**: Stratifizierter IRS pro Pathologie und pro Subgruppe (Anschluss an Dombrowski)
- [ ] **Retrieval-Augmented Reporting Proxy** (Kernbeitrag B):
  - [ ] Top-k Nachbar-Reports → Template-Aggregation oder LLM-Refine → Pseudo-Bericht
  - [ ] **BLEU-1/2/4, ROUGE-L, METEOR, BERTScore** (lexikalisch, baseline)
  - [ ] **CheXbert-F1** (14-Label-Vektor-Vergleich) – klinisch
  - [ ] **RadGraph-F1** (Entity + Relation Match) – stärkstes klinisches Lexical-frei-Maß
  - [ ] **RadCliQ** und **GREEN-Score** (LLM-basiert) als zusätzliche Achsen
  - [ ] Korrelations-Tabelle Retrieval-Quality (R@k) ↔ Report-Quality (RadGraph-F1) → RQ4
- [ ] **Domain-spezifischer MTEB-Stil Leaderboard-Skeleton** als Open-Source-Beitrag (in Anlehnung an MMTEB)

### Optionaler Modalitäts-Stretch (CT-Retrieval)
- [ ] Kleine CT-Subset-Retrieval-Eval (z.B. CT-RATE / DeepLesion); nur wenn M2 zeitlich grün

---

## Querschnitts-Anforderungen (während aller Phasen)

### Statistische Solidität
- [ ] **Bootstrap 95% CIs** auf jeder Hauptmetrik (B = 1000+, paired wenn möglich)
- [ ] **Paired-Tests** zwischen Modellen: McNemar (Klassifikation), Wilcoxon Signed-Rank (kontinuierlich)
- [ ] **Multiple-Testing-Korrektur**: Holm-Bonferroni oder Benjamini-Hochberg
- [ ] **Effect Sizes** (Cohen's d, Cliff's δ) – nicht nur p-Werte
- [ ] **≥ 3 Seeds** für jeden Probe-Run, Mittelwert ± Std reporten
- [ ] **Spearman-Korrelations-Heatmap** intrinsisch ↔ extrinsisch (Kern-Plot für RQ1/RQ2)

### Reproduzierbarkeit & Transparenz
- [ ] Pre-registriertes Analyse-Plan-Dokument vor Phase 3
- [ ] **Model-Card** & **Data-Card** für jeden FM und jeden Datensatz
- [ ] Vollständige Configs als YAML im Repo, jeder Run ↔ git-SHA
- [ ] Public-Code-Release nach Submission (sofern Lizenz erlaubt)
- [ ] **Compute-Transparenz-Tabelle**: GPU-h pro Modell, CO₂-Schätzung (codecarbon)

### Qualitative Analysen (für 1.0 unverzichtbar)
- [ ] Hard-Case-Galerie: 10 Bilder pro Modell wo Embedding scheitert/glänzt
- [ ] Confusion-Matrix-Vergleich pro Modell, Pathologie-paarweise Verwechslungen
- [ ] **kleine Expert-Sanity-Check** (Outline erlaubt das): 20–30 Beispiele, Radiologe rated Plausibilität der Top-k-Retrievals (Inter-Rater nicht nötig, aber dokumentieren)

### Visualisierungen (Thesis-Highlights)
- [ ] „Big Table" – alle Modelle × alle KPIs (intrinsisch + extrinsisch) auf einer Seite
- [ ] Korrelations-Heatmap RQ1
- [ ] Sample-Efficiency-Curves RQ2 (per-Modell, per-Pathologie)
- [ ] Ranking-Konsistenz-Plot (Kendall-τ zwischen general-CV-Benchmark vs. medical-Benchmark) → RQ5
- [ ] Bayes Posterior-Forest-Plot Option A / Spider-Chart der medical KPIs Option B

---

## Thesis-Schreiben & Struktur

### Empfohlene Kapitelgliederung
1. Introduction & Motivation (mit klaren RQs/Hypothesen aus Outline)
2. Background: FMs, VLMs, Embedding Geometry, Radiology Reporting
3. Related Work & Gap Analysis (aus Phase 1)
4. Method: Benchmark-Framework, KPIs, Datensätze, Modelle
5. Reproduktionsexperimente (Phase 2)
6. Hauptbeitrag (Option A oder B)
7. Discussion: RQ-by-RQ-Antworten, Limitationen, Threats to Validity
8. Conclusion & Future Work

### Schreib-Hygiene
- [ ] Wöchentliches Schreiben ab Monat 3 (nicht erst Monat 5!)
- [ ] LaTeX-Template früh fixieren, BibTeX zentral, einheitliche Notation
- [ ] Jede Behauptung mit Zitat **oder** eigenem Experiment-Verweis
- [ ] **Threats to Validity**-Sektion (internal, external, construct, conclusion)
- [ ] **Limitations** offen ansprechen: nur CXR, frozen-only, kein Reader-Study, Compute-Limit
- [ ] Final Internal Review Loop ≥ 2 Wochen vor Abgabe

---

## „1.0-Differenzierer" – was deine Arbeit aus dem Mittelmaß heraushebt

1. **Pre-Registration** der Phase-3-Hypothesen (in der medizinischen ML-Community noch selten, methodisch sehr stark).
2. **Saubere Trennung label-freier vs. label-basierter intrinsischer KPIs** – RankMe, IRS, IsoScore, TwoNN gemeinsam zeigen Geometrieverständnis.
3. **Bayessche Unsicherheits-Aussagen statt Punkt-Ranglisten** (Option A) – wissenschaftlich neuartig im FM-Eval-Kontext.
4. **Klinisch valide Reporting-Metriken** (RadGraph-F1, GREEN-Score), nicht nur BLEU/ROUGE.
5. **Ranking-Inkonsistenz general-CV ↔ medical** als zentrale Erkenntnis (RQ5, H4) explizit quantifizieren – das ist ein publikationsreifes Resultat.
6. **Kleine, ehrliche Expert-Sanity** + offen dokumentierte **Reproduktionsdiskrepanzen** signalisieren wissenschaftliche Reife.
7. **Open-Source-Release** des Benchmark-Skeletons → Sichtbarkeit weit über die Note hinaus.

---

Wenn du möchtest, kann ich dir als Folgeschritt (im Agent-Modus) eine konkrete Verzeichnisstruktur, einen ersten Hydra-Config-Satz, oder ein Skript-Skeleton für die Embedding-Extraktion und die intrinsischen KPI-Berechnungen erzeugen – sag einfach Bescheid welche Bausteine du als erstes umsetzen willst.

