
![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQE8DGJIyehtS6N6Um4lgyhEWaAmFzOJbl8xzYZ1ZyoS3En43l-J3GXteBuZNT0sW_TKSkKNcqGlJyThwh8CLJK0s-6NfE9GVWKaXCe7YS-rKUKom8bgKXkW69FKv2I3Zy06do5jlw=w134-h134-v0?authuser=0)

royalsocietypublishing.org/journal/rsta
Research
Article submitted to journal
Subject Areas:
Artificial Intelligence, Medical
Imaging, Public Datasets
Keywords:
Chest Radiography, Dataset Quality,
Deep Learning
Author for correspondence:
Amy Rafferty
e-mail: s1817812@ed.ac.uk
### Limitations of Public Chest Radiography Datasets for Artificial Intelligence: Label Quality, Domain Shift, Bias and Evaluation Challenges
A. Rafferty1, R. Ramaesh2 and A. Rajan1
1School of Informatics, University of Edinburgh, UK 2NHS Lothian, UK
Artificial intelligence has shown significant promise in chest radiography, where deep learning models can approach radiologist-level diagnostic performance. Progress has been accelerated by large public datasets such as MIMIC-CXR, ChestX-ray14, PadChest, and CheXpert, which provide hundreds of thousands of labelled images with pathology annotations. However, these datasets also present important limitations. Automated label extraction from radiology reports introduces errors, particularly in handling uncertainty and negation, and radiologist review frequently disagrees with assigned labels. In addition, domain shift and population bias restrict model generalisability, while evaluation practices often overlook clinically meaningful measures. We conduct a systematic analysis of these challenges, focusing on label quality, dataset bias, and domain shift. Our cross-dataset domain shift evaluation across multiple model architectures revealed substantial external performance degradation, with pronounced reductions in AUPRC and F1 scores relative to internal testing. To assess dataset bias, we trained a source-classification model that distinguished datasets with near-perfect accuracy, and performed subgroup analyses showing reduced performance for minority age and sex groups. Finally, expert review by two board-certified radiologists identified significant disagreement with public dataset labels. Our findings highlight important clinical weaknesses of current benchmarks and emphasise the need for clinician-validated datasets and fairer evaluation frameworks.
1. Introduction Artificial intelligence is increasingly being adopted in
© The Authors. Published by the Royal Society under the terms of the
Creative Commons Attribution License http://creativecommons.org/licenses/
by/4.0/, which permits unrestricted use, provided the original author and
source are credited.
![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQFsK8yfdS5b_DN69R6wxISiP-Ve0g8s82WpZ8fh5dRES98cK4pbT4C6m0cliVciUH-Ijlobj5k8KXnLa_j6Ye8PZnaJ1m8jghwEvd8bpzVBv7W-eEJpRMLCEw31umY1s74t1J1fZQ=w181-h35-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQGHnZc9eqdsTzEPiS_IljU1dJPczQl2e_FPpTBTSXX7qoiv04SS_ykrNYZdmimpwKXsyeyD-kgRbcgbWERQmitUa5P0pQALeiCTH4qMXdSyYwe6ibhTXowSt2J5VJ-42gW2GoUJsQ=w52-h65-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQEykOzpTruI4sn8Xv2xaHktxXv0U3uO3wtSiAeIN6gyCGyDJDpSOssWvzDm5GUVVr3PVDvq1hV40iOdrnk6n2jegx6lxd_UNYaH18troKckK9VjPWIFv2f4DTmALDx0rNIMb2ujHw=w317-h532-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQGi8W-dUv3m0jqoURnKsSVBI7eBhj8MrMA4gNTfhyLuYNVbCiL8vPRG0omPDngk8Ynla7Hziwb3hlEYkFYVvF7axvoU0mBPCBEeQIh5LrEiZ1pymmX525gvSHuw9rdeOA0_7HnDLA=w317-h68-v0?authuser=0)

2 royalsocietypublishing.org/journal/rsta P
hil. Trans.
R .S
oc. A
0000000 ..........................................................................
healthcare domains, contributing to key applications like automated image interpretation, disease detection, clinical triage, workflow optimisation, and patient risk stratification [1, 2]. In diagnostic radiology, deep learning models have demonstrated high accuracy in identifying conditions such as pneumonia, pneumothorax, and pulmonary nodules on chest radiographs—approaching or even exceeding the performance of experienced radiologists [3,4]. The integration of AI tools into healthcare holds significant promise for improving diagnostic efficiency, alleviating workforce constraints, and extending access to expert-level interpretation across diverse clinical settings [5]. The research and growth of medical AI has been supported by the availability of large, publicly accessible imaging datasets that enable reproducible algorithm development and rigorous benchmarking. In chest radiography, there is a wide range of datasets available [6], ranging from small collections of under 1,000 images (e.g., Montgomery [7], COVID-CXR [8]) to large collections of over 100,000 images such as MIMIC-CXR [9–11], ChestX-ray14 [12], PadChest [13] and CheXpert [14,15]. These large public datasets remain the basis for much of current chest imaging AI research [6].
While these resources enable large-scale model development and benchmarking, they are also known to exhibit critical challenges that complicate clinical translation. The most notable problems are imperfect labels derived from automated text mining approaches [16,17], demographic and institutional biases that induce domain shift [18–20], and evaluation protocols that do not reliably reflect clinical operating points [21,22]. Collectively, these factors can produce deceptively high internal performance that does not persist under external validation [23]. Automated report mining has enabled dataset curation at scale for datasets such as CheXpert, MIMIC-CXR, ChestX-ray14, and PadChest, but remains vulnerable to negation, uncertainty, and study-level misalignment, leading to false positives/negatives and label drift across conditions and sites [24]. Such noise is sufficient for training, yet it constrains model reliability when radiologist consensus is the standard. An example case of automated labelling leading to a false positive for Pneumonia is shown in Figure 1. Most large public datasets originate from single centres or health systems and differ in populations, acquisition hardware, protocols, and preprocessing. Models can therefore exploit site-specific artefacts (e.g., devices, overlays, or processing fingerprints) rather than pathologies, yielding performance that collapses when scanners or workflows change [25,26]. While AUROC and related metrics are useful and widely adopted for ranking classifiers, they obscure clinically meaningful operating points and the asymmetric costs of false positives versus false negatives [21,22]. Under class imbalance, AUPRC and threshold-dependent metrics (Sensitivity, Specificity, F1) are more informative [27], but only when decision thresholds are specified and validated appropriately. In this study, we make the following contributions:
![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQGI7AfLUQBXfPTq4n7SsHsteJtiPm3b7A54VcipxoGxfzerXeXHaOPwZRh-Z0JMSYqe58LZ4yhWv70V_NYsl5EzUhheJMYSvUPK709utemX92BAxvv9bVCVRkDyAEvDpmc5rXXzQQ=w887-h457-v0?authuser=0)

3 royalsocietypublishing.org/journal/rsta P
hil. Trans.
R .S
oc. A
0000000 ..........................................................................
Figure 1: Example radiography report from the MIMIC-CXR dataset. The associated chest radiograph is labelled as Lung Cancer and Pneumonia by the automated CheXpert labeller. Pneumonia indicators (red) are negative mentions, leading to a false diagnosis.
2. Challenges in Public Chest Radiography Datasets Public chest radiography datasets have become essential resources for developing and benchmarking AI models, but they suffer from important limitations. In this section, we outline four major dataset challenges: label quality and semantic noise introduced by automated annotations, demographic and institutional biases that limit representativeness and create domain shift, technical artefacts and medical devices that promote shortcut learning, and the limitations of evaluation practices. Together, these issues explain why models trained on widely used datasets may achieve high reported accuracy yet fail to generalise reliably in clinical settings.
(a) Label Quality and Semantic Noise One of the most significant challenges across publicly available chest radiography datasets is the quality of diagnostic labels. Large-scale resources such as CheXpert [14] and MIMIC-CXR [9] derive their annotations from accompanying radiology reports using rule-based natural language processing (NLP) pipelines. The CheXpert labeller [14], for example, produces labels for 14 common thoracic findings by parsing free-text radiology reports. Similarly, the NIH ChestX-ray14 dataset [12] used the NegBio system [28] to extract labels from unstructured text, while the PadChest [13] dataset employed recurrent neural networks to process Spanish-language reports. These automated systems enabled dataset construction at scale, but remain unreliable when confronted with negations (e.g., “no evidence of pneumonia”) and expressions of diagnostic uncertainty (e.g., “cannot exclude effusion”). Also, most labelling pipelines assign labels at the study or report level rather than the image level, creating systematic mismatches between pixel-level evidence and the assigned diagnosis [24,29]. Recent re-labelling efforts highlight the scope of this problem. Contributions such as CheXpert++ [17] and CheXbert [23] have demonstrated frequent divergence between automated labels and those assigned by board-certified radiologists, revealing substantial false-positive and false-negative rates across key conditions such as atelectasis and consolidation. High-prevalence pathologies like cardiomegaly and pleural effusion are inconsistently annotated [16,24]. In contrast, some smaller datasets such as JSRT [30] contain exclusively expert-curated annotations, and therefore achieve higher label fidelity but lack the scale needed for training deep learning models, often including fewer than 1,000 images and covering only specific pathologies [6,7].
Impact. Models trained on incorrect labels can appear to achieve high performance when benchmarked against flawed ground truth, but fail in real-world deployment where radiologist consensus is the standard. Deep learning models are especially prone to overfitting annotation errors, effectively learning to replicate dataset-specific mistakes rather than true pathology recognition [31]. Such findings highlight how label quality directly constrains model reliability, generalisability, and clinical trustworthiness.
4 royalsocietypublishing.org/journal/rsta P
hil. Trans.
R .S
oc. A
0000000 ..........................................................................
Potential Solutions. Several strategies may mitigate these issues. Systematic expert validation of representative subsets provides an estimate of mislabelling rates and a gold-standard reference for benchmarking, as shown in CheXpert++ [17]. While large-scale manual relabelling remains impractical, integrating domain expertise during both NLP pipeline development and dataset evaluation can improve label fidelity. Uncertain findings should also be explicitly retained rather than collapsed into binary classes, preserving the spectrum of diagnostic ambiguity common in clinical radiology. There are currently conflicting methods on how to deal with uncertainties. In CheXpert, uncertain findings are explicitly retained, whereas in ChestX-ray14 they are often collapsed into binary outcomes. Some studies have proposed treating uncertainty as a separate predictive category [32], while others advocate probabilistic labelling to reflect clinical ambiguity [33]. There is no consensus, but retaining uncertainty rather than discarding it appears more faithful to clinical practice. Another important factor is transparency - dataset releases should document the specific NLP tool, version, rules, and uncertainty-handling strategies used in annotation. This practice not only facilitates reproducibility but also enables fair comparison across datasets and supports iterative refinement of labelling pipelines over time.
(b) Dataset Bias, Domain Shift, and Shortcut Learning Another major challenge regarding public chest radiography datasets is the presence of demographic, institutional, and acquisition biases that limit generalisability across populations. Most widely used datasets originate from a single institution or health system, leading to sampling that is not representative of broader clinical settings. For example, MIMIC-CXR was collected exclusively at Beth Israel Deaconess Medical Center in Boston, USA [9], while CheXpert was derived entirely from Stanford Hospital, USA [14]. Similarly, ChestX-ray14 was built from a single NIH Clinical Center repository [12], and PadChest, though larger and more geographically distinct, remains confined to a Spanish cohort [13]. This lack of geographic and institutional diversity limits external validity, particularly given known global heterogeneity in disease prevalence, imaging protocols, and patient populations [6]. Multiple studies have shown that public chest radiography datasets underrepresent paediatric, elderly, and minority populations [18,34]. MIMIC-CXR, for example, overrepresents critically ill ICU patients, producing label distributions that diverge substantially from general hospital populations [9]. In ChestX-ray14, only adult patients are included, omitting paediatric findings entirely [12]. Smaller datasets such as Montgomery [7] and Shenzhen Hospital TB Set [7] were specifically curated for tuberculosis screening, providing narrow diagnostic coverage that does not reflect broader clinical practice. These sampling constraints bias models towards particular pathologies and patient groups, increasing the risk of unfair or inaccurate predictions when deployed in diverse populations.
Domain shift further arises from differences in acquisition hardware, image preprocessing, and institutional protocols. Variability in detectors, exposure settings, positioning, and preprocessing pipelines introduces systematic shifts that deep learning models can exploit as spurious cues [19,20]. Models trained on public datasets sometimes achieve high performance by learning dataset-specific artefacts, such as embedded text markers or laterality labels in CheXpert and MIMIC-CXR [9,14], rather than physiological features [31,35]. Medical devices represent another problem. In ICU-focused datasets such as MIMIC-CXR, endotracheal tubes, chest drains, and ventilator equipment are frequently visible, providing indirect signals of disease severity. Models may therefore learn to associate these devices with particular diagnoses, rather than identifying visual features of lung pathologies [25,35]. Similar issues have been noted in CheXpert, where pacemakers and defibrillators inadvertently serve as proxies for chronic cardiac disease [31].
Pre-processing pipelines contribute further to domain shift. Public datasets undergo largely different downsampling and contrast normalisation processes prior to release, creating characteristic intensity patterns [25,26]. Most datasets also contain images of greatly reduced resolutions compared to clinical DICOM standards [6]. While this downsampling facilitates practical storage and distribution, it reduces image quality and can obscure small pathological indicators, such as pulmonary nodules and fine interstitial markings. Higher-resolution inputs
5 royalsocietypublishing.org/journal/rsta P
hil. Trans.
R .S
oc. A
0000000 ..........................................................................
have been shown to improve classification performance and enable more reliable detection of subtle pathologies using chest radiography datasets [36]. The fact that most public datasets do not document acquisition parameters, exposure settings, or pre-processing decisions further compounds these issues, making it difficult to identify or mitigate technical biases.
Impact. These factors mean that models may achieve deceptively high internal accuracy by exploiting dataset-specific artefacts or preprocessing fingerprints, resulting in inflated performance estimates that collapse under external validation [25,26,37]. Subtle dependencies on non-generalising cues can destabilise models, as performance deteriorates when scanners, protocols, or patient distributions differ. This lack of robustness undermines clinical translation, as deployment environments rarely match the narrow sampling distributions of these datasets.
Potential Solutions. Addressing these challenges requires coordinated methodological and infrastructural solutions. Cross-institutional benchmarking should be standard practice, ensuring that models are validated across datasets with different demographic and technical characteristics. Dataset curators should provide detailed metadata on scanner types, acquisition protocols, known artefacts and pre-processing decisions, enabling researchers to stratify analyses and identify hidden biases. Rigorous artefact auditing should be standard practice, with systematic screening for non-anatomical content and spurious features. Frameworks that evaluate subgroup performance (e.g., sex, age) are essential for exposing disparities prior to deployment. The creation of multi-centre, internationally representative datasets represents the most powerful strategy for mitigating bias and improving generalisability, though this remains infeasible.
(c) Evaluation Practices and Metrics Even when trained on large public chest radiography datasets, the evaluation of deep learning models often relies on metrics and validation strategies that do not align with clinical practice. The vast majority of published studies report model performance in terms of classification precision, recall, and the area under the receiver operating characteristic curve (AUROC). While these metrics are informative for comparing classifiers, they fail to capture clinically relevant outcomes, such as decision thresholds, and the cost of false positives and false negatives [21,22]. In a medical context, the consequences of an error are highly asymmetric: a false negative in pneumonia detection may delay life-saving treatment, whereas a false positive may lead to unnecessary antibiotics and increased healthcare costs [21]. Another problem is that the classification performance of deep learning models is often exclusively evaluated against the automated labels associated with the public datasets they are trained on. As discussed earlier, these labels, gathered through automated NLP techniques such as the CheXpert labeller [14] or NegBio [28], suffer from substantial error rates.
Impact. When models are evaluated against flawed labels, they risk learning and reproducing annotation errors rather than detecting true radiological findings. Small-scale label evaluations conducted by medical experts, such as those performed in CheXpert++ [17], have demonstrated frequent divergence between automated and radiologist labels, raising concerns about the reliability of published benchmarking results. Notably, there is minimal integration of human expertise in evaluation pipelines. Most model assessments are conducted purely against computational metrics, with little to no involvement of radiologists in verifying clinical plausibility. Without expert evaluation, it is impossible to determine whether model predictions are aligned with real-world diagnostic reasoning.
Potential Solutions. Several strategies could strengthen evaluation practices. Metrics should extend beyond standard computational metrics to include clinically grounded measures of diagnostic utility. Expert radiologist involvement is essential not only for label refinement but also for assessing model predictions in clinically relevant contexts. A more rigorous, clinician-centred evaluation framework will better capture the reliability and utility of chest radiography AI systems.
6 royalsocietypublishing.org/journal/rsta P
hil. Trans.
R .S
oc. A
0000000 ..........................................................................
Table 1: Summary of dataset sizes and class distributions after pre-processing. Label MIMIC-CXR CheXpert ChestX-ray14 PadChest No Finding 16203 3195 21758 15643 Pneumonia 3228 1198 594 547 Pneumothorax 1867 1462 1556 48 Cardiomegaly 5737 2909 710 2745 Lung Cancer 1429 2122 3507 1229 Pleural Effusion 7428 3294 3211 605 Total 35892 14180 31419 20817
3. Empirical Analysis: Domain Shift To assess domain shift, we adopt a cross-dataset evaluation framework spanning four large-scale public chest radiography datasets: MIMIC-CXR, CheXpert, PadChest, and ChestX-ray14. Each dataset is treated in turn as the source: models are trained using its training split, operating thresholds are calibrated on the corresponding validation split, and performance is assessed both on the source test split (in-distribution) and on the test splits of the remaining datasets (external). By comparing internal and external performance, we aim to quantify the extent to which models trained on widely used public datasets degrade when applied to novel data distributions.
(a) Datasets We use four large-scale, publicly available chest radiography datasets. MIMIC-CXR contains 377,110 chest radiographs from 227,835 studies at the Beth Israel Deaconess Medical Center (Boston, USA), specifically ICU data, collected between 2011 and 2016. Each image is paired with an anonymised free-text radiology report, and labelled automatically through natural language processing using the CheXpert labeller. CheXpert contains 224,316 chest radiographs from Stanford Hospital (USA), collected between October 2002 and July 2017, including both inpatient and outpatient exams. Each image is again paired with an anonymised free-text radiology report, and labelled automatically through natural language processing using the CheXpert labeller. NIH ChestX-ray14 contains 112,120 frontal chest radiographs from the NIH Clinical Center (Maryland, USA), annotated with 14 binary disease labels via natural language processing. Reports and NLP algorithms are not publicly available. PadChest contains 160,868 chest radiographs from multiple viewpoints, collected from Hospital San Juan (Spain) between 2009 and 2017. Images are paired with multi-label pathology annotations based on translated Spanish radiological reports, 27% of which were manually reviewed.
These datasets form the backbone of most recent studies analysing deep learning models for chest radiography, and are frequently used for both model training and benchmarking. Within these datasets we concentrate on six clinically significant findings: No Finding, Cardiomegaly, Lung Cancer, Pneumonia, Pneumothorax and Pleural Effusion. To control for confounding technical variables, only posterior–anterior (PA) view chest radiographs were included, as view position is a well-documented source of domain shift [38,39]. To address class imbalance, we applied one-sided selection undersampling [40]. Data is then split into 80/10/10 train/validation/test partitions on a patient basis to ensure no subject appeared in more than one split. Table 1 summarises the resulting dataset sizes and class distributions.
(b) Model Architectures We select backbone model architectures used by the best-performing submissions in the recent MICCAI CXR-LT challenge [11,41], which emphasised imbalanced classification on MIMIC-CXR. The chosen models are ResNet50 [42], ResNet101 [42], ResNeXt101 [43], DenseNet161 [44], ConvNeXt-S [45], ConvNeXt-B [45], and EfficientNetV2-S [46]. This selection represents a diverse set of convolutional networks that have achieved state-of-the-art results in chest radiography tasks, and evaluating them directly allows us to test whether architecture choice impacts domain
7 royalsocietypublishing.org/journal/rsta P
hil. Trans.
R .S
oc. A
0000000 ..........................................................................
generalisability. All models were implemented in PyTorch and trained with cross-entropy loss using stochastic gradient descent optimisation (learning rate 0.001, momentum 0.9) for up to 50 epochs with early stopping enabled.
(c) Label Harmonisation For cross-dataset analysis, we focus on six clinically significant and commonly reported chest radiography findings: No Finding, Pneumonia, Pneumothorax, Cardiomegaly, Lung Cancer, and Pleural Effusion. These were selected based on their frequent presence in imaging interpretation and their critical impact on patient care. For example, pneumonia and lung cancer, specifically lung nodules, are among the most common sources of missed diagnoses on chest radiographs [47] and contribute to nearly 43% of radiography malpractice claims. These findings are also among the most prevalent labels in large-scale public chest radiography datasets [9,12,14].
For CheXpert and MIMIC-CXR, direct label mappings were possible since both datasets use the same label ontology defined by the CheXpert labeller [14]. We note that we take the Lung Lesion label from these datasets to indicate Lung Cancer, under guidance of a consultant radiologist. For ChestX-ray14, to achieve label harmonisation we mapped Mass and Nodule into a combined Lung Cancer category, and Effusion to Pleural Effusion, again under guidance. For PadChest, which is a Spanish dataset, we leveraged its built-in concept normalisation framework to map Spanish-language report terms to standardised clinical concepts. This allowed us to identify direct and unambiguous equivalents for the target labels (e.g., Neumonía→Pneumonia, Neumotórax→Pneumothorax, Cardiomegalia→Cardiomegaly), while excluding ambiguous terms lacking consistent mappings. For this dataset, we map Normal to No Finding, and labels containing Mass or Nodule to Lung Cancer, again under radiologist guidance. Ambiguous or overly broad labels such as Infiltration (ChestX-ray14) or Opacidad (PadChest) were excluded to maintain semantic clarity. In cases where both No Finding and a pathology label co-occurred, the pathology label was prioritised. For studies with multiple co-occurring pathologies, all were retained as positive labels to reflect the multi-label nature of radiographic interpretation.
(d) Evaluation Metrics Model performance is assessed using both threshold-independent and threshold-dependent metrics to capture complementary aspects of diagnostic performance. For threshold-independent evaluation, we compute the area under the receiver operating characteristic curve (AUROC) and the area under the precision–recall curve (AUPRC) of each model architecture. AUROC reflects a model’s ability to distinguish between positive and negative cases across the full range of thresholds, providing an overall measure of classification performance. However, it can be misleading in medical imaging tasks with highly imbalanced labels [27]. In contrast, AUPRC is more informative under class imbalance, as it emphasises performance on the positive class and better reflects model behaviour on rarer conditions such as pneumothorax. We show macro-averaged AUROC and AUPRC scores for each model architecture, for each training-testing dataset pair, in Table 2. AUPRC degradation between internal and external datasets is summarised in Figure 2.
For threshold-dependent evaluation, we report Sensitivity (true positive rate), Specificity (true negative rate), and F1 score. For each model, class-specific decision thresholds are tuned on the training dataset’s validation split to maximise per-class F1, then fixed and applied unchanged to all external test datasets. An example threshold selection process is shown in Figure 3 for the EfficientNetV2-S model, trained on MIMIC-CXR. We summarise model performance as macro-averaged F1, Sensitivity, and Specificity computed with these fixed thresholds, with results shown in Table 3. By selecting thresholds on the internal (in-distribution) data and evaluating them without recalibration externally, we specifically quantify performance degradation caused by domain shift—the generalisation gap between internal and external datasets. We summarise the F1 score degradation of models between internal and external datasets in Figure 4. This evaluation reflects realistic deployment scenarios, where recalibration of decision thresholds
8 royalsocietypublishing.org/journal/rsta P
hil. Trans.
R .S
oc. A
0000000 ..........................................................................
Table 2: Macro-averaged AUROC and AUPRC scores for all Train→Test settings. Datasets: MIMIC-CXR (MIM), CheXpert (CheX), PadChest (Pad), ChestX-ray14 (CXR). Models: ResNet50 (Res50), ResNet101 (Res101), ResNeXt101 (RX101), DenseNet161 (Dense), ConvNeXt-S (ConvS), ConvNeXt-B (ConvB), EfficientNetV2-S (Effic).
Train→Test Res50 Res101 RX101 Dense ConvS ConvB Effic
CheX→CheX AUROC AUPRC
0.828 0.524
0.816 0.508
0.831 0.541
0.848 0.585
0.742 0.321
0.751 0.346
0.824 0.544
CheX→MIM AUROC AUPRC
0.563 0.174
0.631 0.214
0.620 0.199
0.561 0.174
0.696 0.358
0.683 0.303
0.633 0.207
CheX→CXR AUROC AUPRC
0.523 0.175
0.613 0.202
0.475 0.162
0.550 0.185
0.588 0.182
0.591 0.191
0.491 0.155
CheX→Pad AUROC AUPRC
0.590 0.191
0.880 0.711
0.543 0.173
0.766 0.405
0.612 0.187
0.611 0.203
0.869 0.679
MIM→MIM AUROC AUPRC
0.873 0.667
0.872 0.663
0.875 0.669
0.879 0.670
0.853 0.629
0.760 0.362
0.893 0.699
MIM→CheX AUROC AUPRC
0.516 0.167
0.498 0.169
0.508 0.164
0.501 0.163
0.551 0.191
0.582 0.266
0.510 0.162
MIM→CXR AUROC AUPRC
0.505 0.155
0.499 0.158
0.487 0.154
0.478 0.157
0.708 0.269
0.741 0.301
0.475 0.151
MIM→Pad AUROC AUPRC
0.841 0.600
0.860 0.655
0.485 0.170
0.490 0.172
0.556 0.165
0.700 0.316
0.725 0.252
CXR→CXR AUROC AUPRC
0.914 0.754
0.913 0.755
0.913 0.748
0.921 0.770
0.881 0.645
0.869 0.582
0.920 0.765
CXR→CheX AUROC AUPRC
0.538 0.184
0.510 0.163
0.501 0.173
0.516 0.182
0.484 0.166
0.517 0.180
0.519 0.186
CXR→MIM AUROC AUPRC
0.664 0.223
0.506 0.167
0.534 0.176
0.652 0.218
0.637 0.210
0.636 0.230
0.685 0.238
CXR→Pad AUROC AUPRC
0.882 0.725
0.895 0.738
0.745 0.267
0.723 0.247
0.747 0.363
0.873 0.693
0.884 0.701
Pad→Pad AUROC AUPRC
0.941 0.811
0.943 0.817
0.943 0.817
0.944 0.822
0.923 0.716
0.924 0.727
0.941 0.815
Pad→CheX AUROC AUPRC
0.642 0.214
0.601 0.192
0.593 0.195
0.646 0.206
0.533 0.182
0.533 0.180
0.566 0.183
Pad→MIM AUROC AUPRC
0.681 0.249
0.562 0.189
0.538 0.184
0.578 0.188
0.514 0.163
0.493 0.164
0.480 0.163
Pad→CXR AUROC AUPRC
0.830 0.561
0.817 0.558
0.806 0.508
0.814 0.559
0.808 0.566
0.808 0.570
0.807 0.529
is rarely possible when applying models across institutions. Reporting both general (AUROC, AUPRC) and threshold-dependent metrics (Sensitivity, Specificity, F1 score) provides a thorough and clinically meaningful assessment of external model generalisability and domain shift.
(e) Results Across all architectures and datasets, internal (in-distribution) performance is consistently strong, while external (out-of-distribution) performance drops significantly. The reduction is larger and more frequent for AUPRC and F1 than for AUROC, indicating that domain shift impacts calibration and positive-class retrieval more than rank ordering.
(i) Threshold-independent performance (AUROC / AUPRC)
Within-dataset (internal) performance is uniformly high across all model architectures. DenseNet161 is the highest performing model in the CheXpert, ChestX-ray14 and PadChest internal cases, with AUROC/AUPRC scores of 0.848/0.585, 0.921/0.770 and 0.944/0.822 respectively. EfficientNetV2-S is the highest performing model in the MIMIC-CXR internal case, with an AUROC/AUPRC score of 0.893/0.699. Cross-dataset (external) evaluations show
![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQGu3vcsEOpSJ6HtjXkGN4o2rYJ67yYFHScD_oNBP9uMrB7VPfdjNB8t6335TLjFZPladINSxGBLL9F6CyDr2J6fsyoYM7G0D0tNNuJYroDFjEZRAwHvMit0CFXAMfLJNdxIUxj2Uw=w1280-h1024-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQFAQ3c4p_SO5pQz8jUUBAa5UwgDdP-GIo_OE9kY2qcT7tYiypxjIRN2FbZCdnnknJlhX4HmGzitsifoxMgRPJY_NeVVW8FVdmcAKZ6m0EoKPgZZHQ1ImXqvfZhGGopHRq0AIG8XUw=w1280-h1024-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQF5ZYbrU2MVUznmY-4Vi7AwDaBUrwJ6g7fAjgsaqhXdQxFI2lXyujGPzZoOo7DP5PdS9f6p4u7bEsxlnp0g6OSMEhqX7ek7T6pOuK0ktUzu9XtMM5jpcPMrNYQNILrN9R9mLawBAQ=w1280-h1024-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQFb67hu3lrdC6xjEEP2VHfbsDk0P_m2SPvAiEpSuEt_Lq-zwgD9t6cCUw1aWSn81Dty_IJ_7pSOlg2-XYSnauuz0CTyGMGGeGe_F7m3A1QCOSDEwYZwCGssdhBj34cQJ9ScQg-Xwg=w1280-h1024-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQGOG7QLpKkQVvB3vpYDxHk6PvhLDqbhEjYELP3SwpfYra_YcKyFi8mzy4qQbyyf9sLt096WDZnimF6rtfzX53nqQ2ow_lCvmCWIbURCNO_8k1a-IGSoGL9wgQZEGmPX0jOebtQVtQ=w1280-h1024-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQG5t1ztrMuGcE9hargA5fWi_NsxGZCw8oMKenxT7jEwrKKrYOz-iqPh48tt0TeWUJt4VYtmm5yCPlt6Z7ySQGjGB6-yY9gPwydIX-HjVi3dmTfBZ-JtZY2uy8NCHpBdukFmfPHw=w1280-h1024-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQFuaYGfpF1GMzH_cA2WpW4lzJASO4jAZgH-agK6DNqTZM-2O3oEgoRrFEFiLHhFtH6GpDsX8kUUUD_E5XQuJuh6uoWFjVBknRbqLlY5QuiENuuDRYJc3mvJS5wf24LkZMaT_2Tz=w1280-h1024-v0?authuser=0)

9 royalsocietypublishing.org/journal/rsta P
hil. Trans.
R .S
oc. A
0000000 ..........................................................................
ResNet50 ResNet101 ResNeXt101
DenseNet161 ConvNeXt-S ConvNeXt-B
EfficientNetV2-S
Figure 2: Macro-averaged AUPRC degradation heatmaps for each model architecture (internal − external). Rows = training dataset; columns = test dataset. Shared color scale across panels.
systematic degradation, most notably in AUPRC scores. For example, models trained on the CheXpert dataset see AUPRC degradations of up to 0.411 when evaluated on external datasets. The most notable degradations occur on models trained on PadChest, which are then applied to CheXpert or MIMIC-CXR – AUPRC scores decrease by more than 0.5 for all model architectures. AUROC degradation in these cases is also significant, in the order of 0.2 – 0.3. While no model architecture dominates in all cases, we can extract some trends from Table 2 and Figure 2. DenseNet161 and EfficientNetV2-S tend to be strongest internally. In external cases, ConvNeXt-B and ConvNeXt-S perform notably well when trained on MIMIC-CXR, while ResNet50 and ResNet101 perform well when trained on CheXpert, ChestX-ray14 or PadChest. We also note that models trained on ChestX-ray14 or CheXpert transfer best to PadChest, while external models evaluated on CheXpert often exhibit the most significant drops in AUPRC scores.
(ii) Threshold-dependent performance (Sensitivity / Specificity / F1)
With thresholds fixed per class on the internal validation split and applied unchanged externally, most external settings display very high Sensitivity but very low Specificity, indicating miscalibration under domain shift. This pattern yields substantially lower external F1 despite large true positive rates. Internal performance is again relatively high across all model
![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQHkUk0lOxwSSFaVkBhlNbh9znm6b-W0eP783hd6rdvcA2iM43xwSsoJM7DUFGZia3g_j2wpKgL0jx2M3mitv_vSIDbZJSij2y0qRNpztWOq8XvpI_0fz3vwjftBKNaFd_2ntV-rdg=w800-h500-v0?authuser=0)

10
royalsocietypublishing.org/journal/rsta P
hil. Trans.
R .S
oc. A
0000000 ..........................................................................
Figure 3: Example by-class F1 threshold selection, for the EfficientNetV2-S model trained on the MIMIC-CXR dataset. This is repeated for all architectures, on each training dataset. These internal thresholds are used to assess model performance on external test sets.
architectures. ResNet50 yields the highest F1 scores across internal MIMIC-CXR, CheXpert and PadChest cases (0.867, 0.846, 0.881 respectively), while EfficientNetV2-S has the highest performance for ChestX-ray14 (0.763). In external cases, multiple models exhibit extremely high Sensitivity scores (>0.9) with Specificity close to 0, leading to low F1 scores in the range of 0.2-0.3. For example, ResNet50, which is the highest performing internal model for the ChestX-ray14 dataset, drops performance dramatically, with an F1 score of 0.286 (Sensitivity 0.001, Specificity 0.999) when evaluated on MIMIC-CXR. This trend is shown across multiple external cases across each dataset, and is especially common for the ConvNeXt-S and ConvNeXt-B models.
(f) Summary of Findings Our cross-dataset evaluation highlights the significant impact of domain shift on chest radiography models. While all architectures achieved strong internal performance, external generalisation was consistently poor, with much sharper declines in AUPRC and F1 than in AUROC. Threshold-dependent analysis revealed that models typically retained high sensitivity but lost specificity under domain shift, indicating systematic miscalibration across institutions. Importantly, no single architecture proved consistently robust: performance degradation depended more strongly on the source–target dataset pair than on model choice. These results emphasise that dataset-specific characteristics, rather than network design, are the primary drivers of cross-institutional generalisation failure in chest radiography.
4. Empirical Analysis: Dataset Bias In addition to domain shift, deep learning models are also vulnerable to dataset bias, where differences in patient populations or acquisition metadata may reduce generalisability. We analyse the impact of these demographic characteristics across our public chest radiography datasets, specifically whether dataset-specific signatures are learnable directly from images, and whether there are significant subgroup disparities in model performance.
We first examine the available demographic information for each dataset. Age and sex are reported in CheXpert, PadChest, and ChestX-ray14, but are not available in MIMIC-CXR. For consistency, we restrict analysis to the same subsets used in the earlier domain shift experiments (posterior–anterior view only, with the same six harmonised labels). Label prevalences for these six findings across all four datasets are summarised in Table 1. Demographic distributions (age and sex) for the three datasets with available information are presented in Table 4. PadChest and ChestX-ray14 exhibit an almost even gender distribution, while CheXpert shows a notable male
11
royalsocietypublishing.org/journal/rsta P
hil. Trans.
R .S
oc. A
0000000 ..........................................................................
Table 3: Sensitivity (Sens), Specificity (Spec), and F1 for all Train→Test settings. Thresholds chosen on training dataset’s validation split and applied unchanged to test dataset. Datasets: MIMIC-CXR (MIM), CheXpert (CheX), PadChest (Pad), ChestX-ray14 (CXR). Models: ResNet50 (Res50), ResNet101 (Res101), ResNeXt101 (RX101), DenseNet161 (Dense), ConvNeXt-S (ConvS), ConvNeXt-B (ConvB), EfficientNetV2-S (Effic).
Train→Test Res50 Res101 RX101 Dense ConvS ConvB Effic
CheX→CheX Sens Spec
F1
0.838 0.786 0.846
0.753 0.564 0.683
0.841 0.651 0.725
0.708 0.717 0.754
0.894 0.629 0.704
0.862 0.645 0.689
0.827 0.676 0.735
CheX→MIM Sens Spec
F1
0.899 0.323 0.341
0.896 0.259 0.320
0.922 0.246 0.324
0.931 0.242 0.326
0.904 0.214 0.267
0.922 0.208 0.237
0.894 0.293 0.329
CheX→CXR Sens Spec
F1
0.854 0.426 0.362
0.968 0.312 0.358
0.900 0.323 0.341
0.907 0.440 0.385
0.877 0.102 0.267
0.891 0.173 0.268
0.992 0.044 0.293
CheX→Pad Sens Spec
F1
0.980 0.097 0.302
0.989 0.100 0.305
0.978 0.376 0.384
0.982 0.091 0.254
0.992 0.003 0.287
0.936 0.009 0.262
0.983 0.156 0.317
MIM→MIM Sens Spec
F1
0.886 0.883 0.867
0.739 0.745 0.790
0.757 0.769 0.720
0.744 0.784 0.727
0.795 0.549 0.693
0.712 0.593 0.645
0.742 0.864 0.712
MIM→CheX Sens Spec
F1
0.914 0.335 0.349
0.915 0.351 0.355
0.929 0.316 0.347
0.936 0.250 0.329
0.879 0.386 0.355
0.894 0.313 0.301
0.909 0.393 0.367
MIM→CXR Sens Spec
F1
0.979 0.263 0.346
0.970 0.319 0.361
0.975 0.241 0.338
0.950 0.327 0.358
0.946 0.414 0.388
0.965 0.312 0.357
0.947 0.350 0.364
MIM→Pad Sens Spec
F1
0.899 0.247 0.348
0.931 0.277 0.314
0.999 0.008 0.267
0.960 0.221 0.328
0.985 0.095 0.302
1.000 0.003 0.264
0.995 0.088 0.297
CXR→CXR Sens Spec
F1
0.808 0.755 0.758
0.787 0.842 0.711
0.803 0.659 0.658
0.787 0.878 0.756
0.846 0.556 0.634
0.892 0.641 0.698
0.870 0.769 0.763
CXR→CheX Sens Spec
F1
0.921 0.275 0.332
0.922 0.319 0.346
0.958 0.142 0.307
0.862 0.335 0.333
0.896 0.091 0.240
1.000 0.003 0.258
0.934 0.260 0.332
CXR→MIM Sens Spec
F1
0.999 0.001 0.286
0.960 0.069 0.290
0.999 0.002 0.286
0.957 0.178 0.316
0.997 0.006 0.230
0.998 0.003 0.269
0.973 0.145 0.312
CXR→Pad Sens Spec
F1
0.982 0.175 0.321
0.991 0.089 0.268
0.940 0.078 0.283
0.999 0.005 0.287
0.989 0.061 0.296
1.000 0.001 0.246
0.961 0.004 0.290
Pad→Pad Sens Spec
F1
0.923 0.716 0.881
0.920 0.703 0.818
0.930 0.794 0.817
0.915 0.715 0.822
0.993 0.612 0.612
0.971 0.587 0.604
0.907 0.714 0.875
Pad→CheX Sens Spec
F1
0.997 0.005 0.286
0.991 0.032 0.290
0.999 0.002 0.286
0.994 0.045 0.274
1.000 0.003 0.246
1.000 0.004 0.246
0.992 0.007 0.285
Pad→MIM Sens Spec
F1
0.994 0.008 0.286
0.998 0.003 0.586
0.991 0.009 0.293
0.993 0.052 0.268
0.990 0.082 0.289
1.000 0.001 0.245
0.982 0.094 0.301
Pad→CXR Sens Spec
F1
0.964 0.358 0.373
0.977 0.222 0.334
0.967 0.345 0.369
0.990 0.118 0.309
0.982 0.102 0.286
0.993 0.003 0.283
0.914 0.371 0.398
![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQHK4JGvnmRoD6AKdRkN5njPOF_NCFCkqDjRND4s9RtGTaKw0Z7K6v39wYTICVWaBYhRWo6eV53TuAdHMw_V3lPH8bsI9BC787YtaUmEydMTgATdi7rMIv7TGIYcwCwc3V3rBydyIw=w1280-h1024-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQE3IP9F_R7FrcFm22qFGTe0dtKY5CrfYYGNtm-3zKItfD7W_DJ-MSqPAVLjencxg7taljBvL-kXRTloYPREkMuFlJbmkYAP0mZKJLMwd137Lur3DvP4UBUhKTMlKVoEgxrUQggG=w1280-h1024-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQGDFBvoQYI3jzXrbv5Iuf_LY_vnYNZtkmTXII6IiGKB4Gwv1PfcitGzfUTulcUPxe-xnqQI7MVCjxVsC4E7cKmZNIeHgvw7JiFWk5a9_41suaB-UA86SZMFxkZJI3k-i6ViwzhasA=w1280-h1024-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQGpjgEJKFDlbm0n-hhYchgL_dwfQ-BNTHijfShy4OueF3fi4bzUj6ks3PtrbvlYruoEPJob0SgAay1wuPo5G3ImA2uIb3gSwR9lfKPsP9aoMDz9fE2EI-UQmCGvp8aw5PDLWs0JGw=w1280-h1024-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQEnJIIdzP6I3-zX0DJpcsWIPyyCdeN5aA1v83F7oBDcqkIEJC__6TM81BMbS3P8A7D1Oy2IFR5Ins_JdaG3BEzy_Hj4ydmVd8zFTq7EZinkYgEZOaRohwUYnC2qu6m0Ql-DLUmseQ=w1280-h1024-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQH127XsAwZHA_B4i6So6M5wtHMlG_zEys5gDnYntpnYhZkK8elfnNfy5U5tVaWN4BJ2QXnVZXUrJx5yqsDaVlXYLrlPc7ZTvEu0H9rrER3Db13u93O2ou_BpbHYZ5DCw1WaE6zVww=w1280-h1024-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQEA9XSoqcVTJLTan8oxhHTZ9E_QUWuLc2f6EfWpTHQcOrSqWhKaS0EkkWFs8btn7Lmm021qSCVs31LT7OhnQA4NC6g4dK2Yp4Mb3kL9j_C4hSbWrcfn0SfMschVj5QK57eyVXXBrg=w1280-h1024-v0?authuser=0)

12
royalsocietypublishing.org/journal/rsta P
hil. Trans.
R .S
oc. A
0000000 ..........................................................................
ResNet50 ResNet101 ResNeXt101
DenseNet161 ConvNeXt-S ConvNeXt-B
EfficientNetV2-S
Figure 4: Macro-averaged F1 score degradation heatmaps (internal − external) for all model architectures. Rows = training dataset; columns = test dataset. Shared color scale across panels.
majority. Both CheXpert and ChestX-ray14 are dominated by patients between 40 and 65 years, while PadChest is skewed towards older patients, with the majority over 65 years. Patients under 40 represent a minority in both CheXpert and PadChest, and are particularly rare in PadChest, where they make up only 6.3% of cases.
Table 4: Demographic statistics by dataset (subsets from Section 3(a)). No data for MIMIC-CXR.
CheXpert ChestX-ray14 PadChest
Age (%) < 40 19.1 31.8 6.3 40 - 65 48.6 56.3 31.1 > 65 32.3 11.9 62.6
Sex (%) Female 34.4 45.4 52.9 Male 65.6 54.6 47.1
![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQFRg8tapY_xYUZIT7wSgOQDvMFTLVjhRtqAWcu5rjCyhL2-PbQDTe9y_Cour0CHFBD-lAq3LNg3RfPud6MMIRgYCyFNIZWppRPoxN9gQUKVKcIzkGoc6Nu2p7_E5T3a8PuxX9LQ=w512-h512-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQGZ7l45xkN_jcuGGs7apo5YgoFe5Yx0JCfEmIHa_0W-TzUZDyJw_F0uioJPtj12hEziDPq8Cb65DpDccdrEsWs5-2hep4iilR7Plyv3ZypwQhDx1BwB2K6HaNkRvOaleIJYacg3=w512-h512-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQHRf37PgWLr-0jpIIBMVej-Czjn-bGyEVRBuCaV2UYziMDXBhNxauSLHolKlVWXNSGfRKzEDnnMlHB8ROR_EVz96aTh_8en1R11GHlFKYHJuJMNHHwsFpxrRF0CcpK7CMU33IfB=w224-h224-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQFFPJW20EFhmz76Taw9CAIzhrYsjF8bLrKQUkbhNK51Z8RtMa7Wd5uqcsYuChuxkCZYh99dt0lGeUyJ4p3kTGO6IOr0Zpi42WlhPcx547jy5uGzyXdRKmSeFYhrp3BOIVXBZCSc9Q=w224-h224-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQFYetw05ppuwvPzjXcclIQgsMynj6Q8-wJIkJbwzbNvDGaTDOk5VUW7DJEJgO0lfiYotJmSwnrUopYKHrdF2FBnHxFfd9RwXE1Im-11LLx1bxek4Bu-SPGmKrIqAXBnf21o0WNkeQ=w512-h512-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQF3TejbaSvyDPxLZRypZ5HJyYr05H6oSJ2JSaQvR-mPuecCjLcdoM5OFmHTLDMhLwu6AOINzAwHxMNjPGdPD6ywZtFHAAG0P03QhDlNdbGQ_GKCefnBxUTZ87iGO85rBspfrIjU3Q=w512-h512-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQHb6CTDtmWtO05jcbC9SK1_VOzi-gW5H4EfdYQgsWkQ6famYqKVN6GUVpiz-DeA2Pb1s7QgGoS27FNy4qY2OGg6SokJyK4d6GiHVUIEIx_cA-2_6pH_DCxPmOHT1YWEu7MzLGNNjQ=w224-h224-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQEetmX9q6qm7mfalHfT9STv_2HbsQb1BV7gHwiX5lr6BFeTxFISdI3kAYLDQ4RaREVaS5x-eyiZFlDwt-Z9cFl_iLHzvhSX9NtG_86lSN4mEZbNFkCbRVkqTChnmrkQwbMO-c3KVg=w224-h224-v0?authuser=0)

13
royalsocietypublishing.org/journal/rsta P
hil. Trans.
R .S
oc. A
0000000 ..........................................................................
(a) Dataset Source Classification To assess whether dataset-specific signals are present in images independent of pathology, we train a 4-way classifier to predict dataset source (MIMIC-CXR, CheXpert, ChestX-ray14, PadChest). We use DenseNet-161, which achieved the highest internal AUROC and AUPRC in three of the four datasets in our domain shift analysis. Using the strongest-performing architecture ensures that any ability to distinguish dataset sources reflects genuine learnable signatures rather than limitations of model capacity. This DenseNet-161 backbone is trained from scratch on our four training datasets, using only pixel data. Performance is evaluated using Sensitivity, Specificity and F1-Score for each of the four classes (source datasets). As chance-level accuracy is 25%, substantially higher performance would indicate that non-pathological features (e.g., text markers, intensity scaling, acquisition artefacts) allow models to distinguish datasets. Results are shown in Table 5. Example images from each source dataset are shown in Figure 5.
The DenseNet-161 dataset-source classifier achieved near-perfect performance across all four classes (source datasets), far exceeding the 25% chance level. This indicates that public chest radiography datasets contain strong, easily learnable site-specific signatures. which are deeply embedded in the data. These signals are unrelated to pathology and instead likely reflect differences in acquisition protocols, scanner hardware, image post-processing pipelines, or embedded text markers. This finding highlights a critical shortcoming of current public benchmarks - models may exploit non-clinical cues that distinguish datasets rather than learning generalisable representations of disease.
(a) CheXpert (b) MIMIC-CXR (c) ChestX-ray14 (d) PadChest
(e) CheXpert (f) MIMIC-CXR (g) ChestX-ray14 (h) PadChest
Figure 5: Example chest radiographs from MIMIC-CXR, CheXpert, ChestX-ray14 and PadChest. Each image contains text artefacts.
(b) Subgroup Performance Disparities We also examine whether model performance differs across demographic subgroups. We focus on the best-performing internal model from the earlier domain shift experiment, DenseNet-161. Subgroups are defined by age (<40, 40–64,≥65)and sex (female, male). Using the three datasets with age and sex metadata (CheXpert, ChestX-ray14, PadChest), we compute AUROC, AUPRC, F1, Sensitivity, and Specificity per subgroup, using the same fixed thresholds as in
14
royalsocietypublishing.org/journal/rsta P
hil. Trans.
R .S
oc. A
0000000 ..........................................................................
Table 5: Performance of the DenseNet-161 dataset-source classifier trained to distinguish the four datasets from images alone. Performance reported as Sensitivity, Specificity and F1-score for each individual source, as well as on the entire dataset.
MIMIC-CXR CheXpert ChestX-ray14 PadChest Total Sensitivity 1.000 0.897 1.000 0.999 0.985 Specificity 1.000 0.973 0.970 1.000 0.996 F1 Score 1.000 0.921 0.982 1.000 0.993
the domain shift analysis. Significant differences in performance between subgroups would indicate that models inherit demographic biases from their training data. Table 6 summarises subgroup-specific results.
When stratified by sex, the model consistently achieved higher performance on chest radiographs belonging to male patients than on those belonging to female patients across all datasets. In CheXpert, this corresponds with the male predominance in the dataset (65.6%), where the model achieves AUROC 0.853 and F1 0.791 on male scans compared to 0.798 and 0.635 on female scans. A similar but less pronounced pattern is observed in ChestX-ray14 and PadChest, both of which have more balanced sex distributions. When stratified by age, the 40–64 cohort consistently achieved the strongest performance, with AUROCs of 0.883, 0.938, and 0.966 in CheXpert, ChestX-ray14, and PadChest, respectively. Patients aged under 40 performed worst across all datasets (F1 0.436, 0.622, and 0.339), reflecting their minority representation (19.1%, 31.8%, and 6.3%). The over 65s cohort showed variable outcomes: in CheXpert and PadChest, where older patients were well represented (32.3% and 62.6%), performance was moderate (F1 0.557 and 0.702), whereas in ChestX-ray14, where they made up only 11.9% of the cohort, specificity collapsed (0.103), reducing F1 to 0.470. Model performance aligns closely with the demographic distributions of the training datasets, suggesting that underrepresented groups—particularly younger and older patients —are more vulnerable to degraded performance, with potential implications for unequal diagnostic reliability across subpopulations.
Table 6: Subgroup-specific performance (AUROC, AUPRC, F1, Sensitivity, Specificity for the DenseNet-161 model architecture. Metrics macro averaged over six pathology labels. Results shown for age and sex subgroups, for each dataset containing relevant patient metadata.
Dataset Subgroup AUROC AUPRC F1 Sensitivity Specificity
CheXpert
Female 0.798 0.476 0.635 0.783 0.570 Male 0.853 0.620 0.791 0.750 0.800 Age < 40 0.597 0.330 0.436 0.784 0.270 Age 40 - 64 0.883 0.645 0.772 0.912 0.733 Age > 65 0.746 0.461 0.557 0.792 0.488
CXR14
Female 0.901 0.707 0.702 0.812 0.680 Male 0.933 0.790 0.788 0.894 0.776 Age < 40 0.851 0.622 0.622 0.805 0.209 Age 40 - 64 0.938 0.785 0.839 0.895 0.724 Age > 65 0.612 0.503 0.470 0.921 0.103
PadChest
Female 0.913 0.832 0.751 0.792 0.680 Male 0.958 0.887 0.784 0.746 0.794 Age < 40 0.682 0.377 0.339 0.772 0.289 Age 40 - 64 0.966 0.860 0.720 0.812 0.700 Age > 65 0.824 0.718 0.702 0.781 0.683
15
royalsocietypublishing.org/journal/rsta P
hil. Trans.
R .S
oc. A
0000000 ..........................................................................
(c) Summary of Findings Our analysis of dataset bias highlights two key vulnerabilities. First, chest radiography datasets contain strong and easily learnable site-specific signatures, enabling standard architectures such as DenseNet-161 to predict dataset source with near-perfect accuracy. These signatures likely arise from differences in acquisition protocols, scanner hardware, or embedded artefacts, and illustrate the risk that models may exploit dataset-specific cues rather than learning generalisable disease features. Second, subgroup analyses demonstrate systematic disparities in model performance across demographic cohorts. Performance is consistently higher on scans from the most represented age and sex subgroups, while minority groups—notably patients under 40 and over 65 years—exhibit substantially poorer results. This indicates that underrepresented cohorts are more vulnerable to degraded model performance. Taken together, these findings show that dataset bias arises both from technical acquisition signatures and from imbalanced demographic representation. When considered alongside the domain shift results, they demonstrate that limitations in generalisability stem not only from inter-institutional variation, but also from inherent biases within individual datasets, with important implications for fairness and reliability in clinical deployment.
5. Expert Evaluation: Label Quality To assess label quality, we compared the public ground-truth labels of MIMIC-CXR and CheXpert against the independent judgments of two board-certified radiologists. These two datasets were chosen due to their inclusion of free-text radiology reports, and their use of the same automated labeller. Each expert reviewed a stratified subset of 120 images per dataset (20 per class across six classes: No Finding, Lung Cancer, Cardiomegaly, Pleural Effusion, Pneumonia, and Pneumothorax). For every image, experts recorded a binary Agree/Disagree with the dataset label and, when disagreeing, proposed a corrected pathology. We use these datasets because both provide paired radiology reports, enabling a secondary analysis of agreement between expert judgments and original report text in addition to automatically generated labels. The sample size reflects practical time constraints and availability of radiologists.
(a) Agreement with Dataset Labels Per-expert agreement with dataset labels (by class and overall) is summarised in Table 7. Across both datasets, overall expert–label agreement is below 60% for each expert, which is concerningly low. On MIMIC-CXR, No Finding and Cardiomegaly achieve the highest agreement for both experts, whereas Lung Cancer, Pneumothorax, and Pneumonia fall below 50%. On CheXpert, No Finding and Pleural Effusion show relatively higher agreement, while Lung Cancer, Pneumothorax, and Pneumonia are below 40% for both experts.
These class-specific patterns are clinically plausible. The weak performance of Pneumonia and Pneumothorax is consistent with the difficulty of detecting subtle opacities and the limited visibility of pneumothorax on frontal chest radiographs. The poor Lung Cancer performance likely reflects limitations of automatic text mining pipelines (e.g., confusion of primary vs metastatic disease, treated lesions, or non-neoplastic masses). In our subset, many Lung Cancer disagreements were re-labelled as No Finding (n=18) or Infection / Effusion (n=13), suggesting over-inclusive use of the “cancer” label. When experts disagreed with the assigned ground-truth label, they most commonly reassigned No Finding to Cardiomegaly or Pleural Effusion; Lung Cancer to No Finding, Effusion, Infection, or Atelectasis; Cardiomegaly to No Finding or Effusion; Pleural Effusion to No Finding, Infection, Consolidation, or Lung Cancer; Pneumonia to No Finding, Effusion, Cardiomegaly, or Lung Cancer; and Pneumothorax to No Finding, Effusion, or Atelectasis.
There were also cases in which the two experts disagreed with each other (one agreed with the dataset label while the other disagreed): 24/120 (20.0%) in MIMIC-CXR and 23/120 (19.2%) in CheXpert. Of these, 19/24 MIMIC-CXR and 21/23 CheXpert expert-disagreement cases were instances where one expert agreed with the assigned pathology label, and the other instead
16
royalsocietypublishing.org/journal/rsta P
hil. Trans.
R .S
oc. A
0000000 ..........................................................................
labelled it as No Finding, or said they could not make out the pathology. This implies that these disagreements stem from dataset image quality. Disagreements were most common for visually subtle pathologies Pneumonia, Pneumothorax, and Pleural Effusion—the same classes with the lowest expert–label agreement (Table 7)—indicating that a substantial component of the apparent label noise reflects genuine reader variability on frontal CXR, not solely dataset mislabelling.
Table 7: Agreement of two board-certified radiologists with public dataset ground truth labels, for a subset of 120 images from MIMIC-CXR and CheXpert. Experts gave binary Agree/Disagree responses.
MIMIC-CXR CheXpert Expert 1 Expert 2 Expert 1 Expert 2
No Finding 0.85 0.80 0.85 0.75 Lung Cancer 0.15 0.30 0.30 0.40 Cardiomegaly 0.80 0.95 0.50 0.65 Pleural Effusion 0.55 0.70 0.70 0.65 Pneumonia 0.45 0.40 0.35 0.15 Pneumothorax 0.30 0.40 0.20 0.40 Total 0.517 0.591 0.493 0.500
(b) Agreement with Original Radiology Reports Because MIMIC-CXR and CheXpert release anonymised reports alongside images—and their public labels are derived from those reports—we also assessed whether expert judgments align with the original report text. For each image where at least one expert disagreed with the assigned label, we retrieved the corresponding report and reviewed the Findings and Impression sections. Each case was categorised as Expert-Supporting (report supports expert’s alternate label), Dataset-Supporting (report supports original dataset label), or Neither (report disagrees with both). In MIMIC-CXR, expert–label disagreements occurred in 58/120 cases for Expert 1 and 49/120 for Expert 2. Considering all images with disagreement from at least one expert gives 71 cases. Of these, 61 were deemed Expert-Supporting, 8 Dataset-Supporting, and 5 Neither. Expert-Supporting cases were especially frequent where experts re-labelled cases to No Finding, underscoring known challenges for text mining with negation handling. Dataset-Supporting cases were mainly where Pneumothorax or Pneumonia had been replaced with Pleural Effusion. In CheXpert, expert–label disagreements occurred in 61/120 (Expert 1) and 60/120 (Expert 2) cases, corresponding to 70 unique images with disagreement from at least one expert. Of these, 64 were Expert-Supporting, 5 Dataset-Supporting, and 1 Neither. Per-class patterns mirrored those of MIMIC-CXR.
Taken together, these findings indicate low expert–label agreement, with a substantial number of discrepancies attributable to report-to-label extraction errors (e.g., misinterpretation of context and negation). This evaluation is limited by a small, stratified sample, two radiologists, and a binary Agree/Disagree protocol that does not capture uncertainty. Future studies should incorporate confidence scales and larger, multi-reader panels to better characterise label quality.
6. Conclusion Public chest radiography datasets have enabled rapid progress in medical deep learning, but they also harbour limitations that affect clinical validity—notably institutional bias and imperfect label quality. Our empirical analyses show that models with strong internal performance exhibit substantial degradation on external datasets, particularly in F1 and AUPRC, consistent with calibration drift and shortcut learning under domain shift. These effects were reproducible across diverse architectures, indicating that performance decrease is driven more by the source–target
17
royalsocietypublishing.org/journal/rsta P
hil. Trans.
R .S
oc. A
0000000 ..........................................................................
dataset pairing than by model choice. Dataset design, rather than model architecture, is therefore the dominant constraint.
Our dataset bias analysis demonstrates that chest radiography datasets contain strong site-specific acquisition signatures, which models can exploit to distinguish datasets with near-perfect accuracy. Subgroup analyses further reveal systematic disparities in model performance across age and sex cohorts, with consistently higher performance on majority groups and degraded results for underrepresented populations such as younger and older patients. These findings highlight that bias arises not only from inter-institutional differences but also from intrinsic demographic and technical imbalances within individual datasets, raising concerns about fairness and equity in clinical deployment.
Our expert audit further highlights deficiencies in automatically generated pathology labels. Overall expert–label agreement was <60% for two independent radiologists, with the weakest agreement for Pneumonia, Pneumothorax, and Lung Cancer. In contrast, expert assessments aligned far more closely with the original radiology reports, implicating report-to-label extraction errors—especially misinterpretation of context and negation—as a major source of noise. Therefore, current automated labels are adequate for scale but inadequate as a clinical reference standard, helping explain why models that excel internally often fail to generalise.
Improving the clinical reliability of models trained and evaluated on these datasets requires (i) larger clinician-validated subsets and report-aware relabelling of the underlying corpora; (ii) transparent documentation of labelling pipelines and explicit handling of uncertainty; and (iii) multi-centre, demographically diverse datasets with systematic artefact auditing to mitigate shortcut learning and subgroup disparities. Together, these measures shift the field from benchmark optimisation toward trustworthy deployment, in which performance reflects real-world diagnostic reasoning across diverse patient populations and clinical settings.
Acknowledgements. We thank Dr Rishi Ramaesh and Dr Allan Green for providing their clinical expertise in both experiment design and assessing dataset label agreement.
References 1. Shin HC, Roth HR, Gao M, Lu L, Xu Z, Nogues I, et al.
Deep convolutional neural networks for computer-aided detection: CNN architectures, dataset characteristics and transfer learning. IEEE transactions on medical imaging. 2016;35(5):1285-98.
2. Zhou SK, Greenspan H, Davatzikos C, Duncan JS, Van Ginneken B, Madabhushi A, et al. A review of deep learning in medical imaging: Imaging traits, technology trends, case studies with progress highlights, and future promises. Proceedings of the IEEE. 2021;109(5):820-38.
3. Esteva A, Kuprel B, Novoa RA, Ko J, Swetter SM, Blau HM, et al. Dermatologist-level classification of skin cancer with deep neural networks. nature. 2017;542(7639):115-8.
4. Hosny A, Parmar C, Quackenbush J, Schwartz LH, Aerts HJ. Artificial intelligence in radiology. Nature Reviews Cancer. 2018;18(8):500-10.
5. Alowais S, Alghamdi S, Alsuhebany N, Alqahtani T, Alshaya A, Almohareb S, et al. Revolutionizing healthcare: the role of artificial intelligence in clinical practice. BMC Medical Education. 2023 09;23.
6. Çallı E, Sogancioglu E, van Ginneken B, van Leeuwen KG, Murphy K. Deep learning for chest X-ray analysis: A survey. Medical Image Analysis. 2021;72:102125. Available from: https://www.sciencedirect.com/science/article/pii/ S1361841521001717.
7. Jaeger S, Candemir S, Antani SK, Lu PX, Thoma GR. Two public chest X-ray datasets for computer-aided screening of pulmonary diseases. In: Quantitative imaging in medicine and surgery. vol. 4 6; 2014. p. 475-7. Available from: https://api.semanticscholar.org/CorpusID:24215976.
18
royalsocietypublishing.org/journal/rsta P
hil. Trans.
R .S
oc. A
0000000 ..........................................................................
8. Cohen JP, Morrison P, Dao L, Roth K, Duong TQ, Ghassemi M. Covid-19 image data collection: Prospective predictions are the future. arXiv preprint arXiv:200611988. 2020.
9. Johnson AE, Pollard TJ, Berkowitz SJ, Greenbaum NR, Lungren MP, Deng Cy, et al. MIMIC-CXR, a de-identified publicly available database of chest radiographs with free-text reports. Scientific data. 2019;6(1).
10. Johnson AE, Pollard TJ, Greenbaum NR, Lungren MP, Deng Cy, Peng Y, et al. MIMIC-CXR-JPG, a large publicly available database of labeled chest radiographs. arXiv:190107042. 2019.
11. Goldberger AL, Amaral LA, Glass L, Hausdorff JM, Ivanov PC, Mark RG, et al. PhysioBank, PhysioToolkit, and PhysioNet: components of a new research resource for complex physiologic signals. circulation. 2000;101(23):e215-20.
12. Wang X, Peng Y, Lu L, Lu Z, Bagheri M, Summers RM. Chestx-ray8: Hospital-scale chest x-ray database and benchmarks on weakly-supervised classification and localization of common thorax diseases. In: Proceedings of the IEEE conference on computer vision and pattern recognition; 2017. p. 2097-106.
13. Bustos A, Pertusa A, Salinas JM, De La Iglesia-Vaya M. Padchest: A large chest x-ray image dataset with multi-label annotated reports. Medical image analysis. 2020;66:101797.
14. Irvin J, Rajpurkar P, Ko M, Yu Y, Ciurea-Ilcus S, Chute C, et al. Chexpert: A large chest radiograph dataset with uncertainty labels and expert comparison. In: Proceedings of the AAAI conference on artificial intelligence. vol. 33; 2019. p. 590-7.
15. Chambon P, Delbrouck JB, Sounack T, Huang SC, Chen Z, Varma M, et al. CheXpert Plus: Augmenting a Large Chest X-ray Dataset with Text Radiology Reports, Patient Demographics and Additional Image Formats. arXiv:240519538. 2024.
16. Oakden-Rayner L. Exploring large scale public medical image datasets. Academic radiology. 2019. Available from: https://api.semanticscholar.org/CorpusID:198986107.
17. McDermott MB, Hsu TMH, Weng WH, Ghassemi M, Szolovits P. Chexpert++: Approximating the chexpert labeler for speed, differentiability, and probabilistic output. In: ML for Healthcare Conference. PMLR; 2020. p. 913-27.
18. Larrazabal AJ, Nieto N, Peterson V, Milone DH, Ferrante E. Gender imbalance in medical imaging datasets produces biased classifiers for computer-aided diagnosis. Proceedings of the National Academy of Sciences - PNAS. 2020;117(23):12592-4.
19. Seyyed-Kalantari L, Zhang H, McDermott M, Chen I, Ghassemi M. Underdiagnosis bias of artificial intelligence algorithms applied to chest radiographs in under-served patient populations. Nature Medicine. 2021 12;27.
20. Badgeley M, Zech J, Oakden-Rayner L, Glicksberg B, Liu M, Gale W, et al. Deep learning predicts hip fracture using confounding patient and healthcare variables. npj Digital Medicine. 2019 04;2:31.
21. Choudhury A, Asan O. Role of Artificial Intelligence in Patient Safety Outcomes: Systematic Literature Review. JMIR Medical Informatics. 2020 07;8:e18599.
22. Jain DK, Singh T, Saurabh P, Bisen D, Sahu N, Mishra J, et al. Deep Learning-Aided Automated Pneumonia Detection and Classification Using CXR Scans. Computational Intelligence and Neuroscience. 2022;2022(1):7474304. Available from: https://onlinelibrary.wiley.com/doi/abs/10.1155/2022/ 7474304.
23. Smit A, Jain S, Rajpurkar P, Pareek A, Ng AY, Lungren MP. CheXbert: Combining Automatic Labelers and Expert Annotations for Accurate Radiology Report Labeling Using BERT; 2020.
19
royalsocietypublishing.org/journal/rsta P
hil. Trans.
R .S
oc. A
0000000 ..........................................................................
Available from: https://arxiv.org/abs/2004.09167. 24. Oakden-Rayner L.
Exploring the ChestXray14 dataset: problems. Wordpress: Luke Oakden Rayner. 2017;1(6):9.
25. Banerjee I, Bhattacharjee K, Burns JL, Trivedi H, Purkayastha S, Seyyed-Kalantari L, et al. “Shortcuts” Causing Bias in Radiology Artificial Intelligence: Causes, Evaluation, and Mitigation. Journal of the American College of Radiology. 2023;20(9):842-51. Available from: https://www.sciencedirect.com/science/article/pii/ S1546144023005264.
26. Hill B, Koback F, Schilling P. The risk of shortcutting in deep learning algorithms for medical imaging research. Scientific Reports. 2024 11;14.
27. McDermott MBA, Zhang H, Hansen LH, Angelotti G, Gallifant J. A Closer Look at AUROC and AUPRC under Class Imbalance; 2025. Available from: https://arxiv.org/abs/2401.06091.
28. Peng Y, Wang X, Lu L, Bagheri M, Summers R, Lu Z. NegBio: a high-performance tool for negation and uncertainty detection in radiology reports; 2017. Available from: https://arxiv.org/abs/1712.05898.
29. Jain S, Smit A, Truong SQ, Nguyen CD, Huynh MT, Jain M, et al. VisualCheXbert: addressing the discrepancy between radiology report labels and image labels. In: Proceedings of the Conference on Health, Inference, and Learning. ACM CHIL ’21. ACM; 2021. p. 105–115. Available from: http://dx.doi.org/10.1145/3450439.3451862.
30. Shiraishi J, Katsuragawa S, Ikezoe J, Matsumoto T, Kobayashi T, Komatsu K, et al. Development of a digital image database for chest radiographs with and without a lung nodule: receiver operating characteristic analysis of radiologists’ detection of pulmonary nodules. AJR American journal of roentgenology. 2000;174 1:71-4. Available from: https://api.semanticscholar.org/CorpusID:37940993.
31. Roberts M, Driggs D, Thorpe M, Gilbey J, Yeung M, Ursprung S, et al. Common pitfalls and recommendations for using machine learning to detect and prognosticate for COVID-19 using chest radiographs and CT scans. Nature Machine Intelligence. 2021 Mar;3(3):199–217. Available from: http://dx.doi.org/10.1038/s42256-021-00307-0.
32. Ghesu FC, Georgescu B, Gibson E, Guendel S, Kalra MK, Singh R, et al. Quantifying and Leveraging Classification Uncertainty for Chest Radiograph Assessment. In: Shen D, Liu T, Peters TM, Staib LH, Essert C, Zhou S, et al., editors. Medical Image Computing and Computer Assisted Intervention – MICCAI 2019. Cham: Springer International Publishing; 2019. p. 676-84.
33. Ghoshal B, Tucker A. Estimating Uncertainty and Interpretability in Deep Learning for Coronavirus (COVID-19) Detection; 2020. Available from: https://arxiv.org/abs/2003.10769.
34. Seyyed-Kalantari L, Liu G, McDermott M, Chen IY, Ghassemi M. CheXclusion: Fairness gaps in deep chest X-ray classifiers; 2020. Available from: https://arxiv.org/abs/2003.00827.
35. DeGrave A, Janizek J, Lee SI. AI for radiographic COVID-19 detection selects shortcuts over signal; 2020.
36. Wollek A, Hyska S, Sabel B, Ingrisch M, Lasser T. Higher Chest X-ray Resolution Improves Classification Performance; 2023. Available from: https://arxiv.org/abs/2306.06051.
37. Zech J, Badgeley M, Liu M, Costa A, Titano J, Oermann E. Variable generalization performance of a deep learning model to detect pneumonia in chest radiographs: A cross-sectional study. PLOS Medicine. 2018 11;15:e1002683.
38. Lee MS, Kim YS, Kim M, et al. Evaluation of the feasibility of explainable computer-aided detection of cardiomegaly on chest radiographs using deep learning.; 2021.
20
royalsocietypublishing.org/journal/rsta P
hil. Trans.
R .S
oc. A
0000000 ..........................................................................
39. Kim D, Chung J, Choi J, et al. Accurate auto-labeling of chest X-ray images based on quantitative similarity to an explainable AI model.; 2022.
40. Kubat M, Matwin S, et al. Addressing the curse of imbalanced training sets: one-sided selection. In: Icml. vol. 97. Citeseer; 1997. p. 179.
41. Holste G, Wang S, Jaiswal A, Yang Y, Lin M, Peng Y, et al. Cxr-lt: Multi-label long-tailed classification on chest x-rays. PhysioNet. 2023;5(19):1.
42. He K, Zhang X, Ren S, Sun J. Deep residual learning for image recognition. In: Proceedings of the IEEE conference on computer vision and pattern recognition; 2016. p. 770-8.
43. Xie S, Girshick R, Dollár P, Tu Z, He K. Aggregated residual transformations for deep neural networks. In: Proceedings of the IEEE conference on computer vision and pattern recognition; 2017. p. 1492-500.
44. Huang G, Liu Z, Van Der Maaten L, Weinberger KQ. Densely connected convolutional networks. In: Proceedings of the IEEE conference on computer vision and pattern recognition; 2017. p. 4700-8.
45. Liu Z, Mao H, Wu CY, Feichtenhofer C, Darrell T, Xie S. A convnet for the 2020s. In: Proceedings of the IEEE/CVF conference on computer vision and pattern recognition; 2022. p. 11976-86.
46. Tan M, Le Q. Efficientnetv2: Smaller models and faster training. In: International conference on machine learning. PMLR; 2021. p. 10096-106.
47. Gefter WB, Post BA, Hatabu H. Commonly missed findings on chest radiographs: causes and consequences. Chest. 2023;163(3):650-61.