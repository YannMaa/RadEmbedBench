
OVERVIEW OF THE CXR-LT 2026 CHALLENGE: MULTI-CENTER LONG-TAILED AND ZERO SHOT CHEST X-RAY CLASSIFICATION
Hexin Dong1∗, YiLin1⋆,Pengyu Zhou2, Xuan Zhong Feng1, Alan Clint Legasto1
Mingquan Lin3, Hao Chen4, Yuzhe Yang5, George Shih1, Yifan Peng1†
1Weill Cornell Medicine; 2Peking Union Medical College; 3University of Minnesota; 4Hong Kong University of Science and Technology;
5University of California, Los Angeles
ABSTRACT
Chest X-ray (CXR) interpretation is hindered by the long-tailed dis-tribution of pathologies and the open-world nature of clinical envi-ronments. Existing benchmarks often rely on closed-set classes from single institutions, failing to capture the prevalence of rare diseases or the appearance of novel findings. To address this, we present the CXR-LT 2026 challenge. This third iteration of the benchmark introduces a multi-center dataset comprising over 145,000 images from PadChest and NIH Chest X-ray datasets. The challenge de-fines two core tasks: (1) Robust Multi-Label Classification on 30 known classes and (2) Open-World Generalization to 6 unseen (out-of-distribution) rare disease classes. We report the results of the top-performing teams, evaluating them via mean Average Precision (mAP), AUROC, and F1-score. The winning solutions achieved an mAP of 0.5854 on Task 1 and 0.4315 on Task 2, demonstrating that large-scale vision-language pre-training significantly mitigates the performance drop typically associated with zero-shot diagnosis.
Index Terms— Chest X-ray, Long-tailed Learning, Zero-shot Generalization, Multi-center Benchmark
1. INTRODUCTION
Chest X-rays (CXRs), like many other diagnostic medical exams, produce a long-tailed distribution of clinical findings, where a small subset of diseases occur frequently. Still, the vast majority are rel-atively rare [1]. Such an imbalance poses a challenge for standard deep learning methods, which exhibit bias toward the most common classes at the expense of the important but rare “tail” classes [2]. Al-though many existing methods [3] have been proposed to tackle this specific type of imbalance, only recently has attention been given to long-tailed medical image recognition problems [4, 5, 6].
To advance research on long-tailed learning in CXR analysis, we established the CXR-LT challenge series. The first event, CXR-LT 2023 [7] provided high-quality benchmark data for model develop-ment and conducting comprehensive evaluations to identify ongoing issues impacting lung disease classification performance. Building on its success, CXR-LT 2024 [8] significantly expanded the dataset to 377,110 CXRs annotated with 45 diseases, including 19 newly introduced rare disease findings. It also introduces a new zero-shot learning track to address key limitations identified in the previous edition.
∗These authors contributed equally to this work. †Corresponding author. Email: yip4002@med.cornell.edu
In CXR-LT 2026, we continue and extend the benchmark by introducing three key changes. First, we leverage a new data source, PadChest [9], which has not previously been used in the CXR-LT benchmark and is publicly available, addressing recent access restrictions on MIMIC-CXR [10]. Second, we introduce newly curated test sets annotated by three radiologists to provide higher-quality and more reliable evaluation. Third, unlike CXR-LT 2024, where all labels were extracted from free-text radiology reports, the development and test sets in CXR-LT 2026 use image-level an-notations from radiologists, while the larger training set still relies on report-derived labels. This paper summarizes an overview of the challenge design, dataset characteristics, and the results of the top-performing teams.
2. MATERIALS AND METHODS
2.1. Dataset Collection
The CXR-LT 2026 dataset consists of over 145,000 chest X-rays collected from two sources (Table 1): (1) PadChest [9], which serves as the primary source of common chest diseases and es-tablishes the base distribution of seen classes; and (2) NIH Chest X-ray [11], which is incorporated to introduce domain shift and ad-ditional rare findings not present in PadChest. By combining these two datasets, CXR-LT 2026 captures both long-tailed class imbal-ance and cross-domain variability, better reflecting the complexity of real-world clinical deployment scenarios.
2.2. Label Collection and Task Definition
2.2.1. Task 1: Robust Multi-Label Classification
This task assesses the model’s ability to classify 30 “Seen” classes. Following the setting in CXR-LT 2024 challenge [8], we first selected 20 categories that overlapped with the previous edition. We then added 10 additional high-prevalence categories from PadChest-GR [12] to better cover common clinical findings in CXR. The final label set includes: (1) Alveolar Pattern, (2) Aortic Atheromatosis, (3) Aortic Elongation, (4) Atelectasis, (5) Azygos Lobe, (6) Bronchiectasis, (7) Cardiomegaly, (8) Calcified Densi-ties, (9) Central Venous Catheter, (10) Emphysema, (11) Fracture, (12) Hemidiaphragm Elevation, (13) Hernia, (14) Hydropneumoth-orax, (15) Hyperinflated Lung, (16) Hypoexpansion, (17) Intersti-tial Pattern, (18) Kyphosis, (19) Mass, (20) Nodule, (21) Normal, (22) Pleural Effusion, (23) Pleural Thickening, (24) Pneumothorax, (25) Pneumoperitoneo, (26) Sternotomy, (27) Subcutaneous Em-physema, (28) Support Devices, (29) Vascular Hilar Enlargement,
N or
m al
S co
lio si
s
A or
tic  E
lo ng
at io
n
C ar
di om
eg al
y
P le
ur al
E ffu
si on
N od
ul e
Va sc
ul ar
H ila
r E nl
ar ge
m en
t
Ve rte
br al
D eg
en er
at iv
e C
ha ng
es
A te
le ct
as is
H yp
er in
fla te
d Lu
ng
P le
ur al
T hi
ck en
in g
In te
rs tit
ia l P
at te
rn
S up
po rt
D ev
ic es
A or
tic  A
th er
om at
os is
A lv
eo la
r P at
te rn
H em
id ia
ph ra
gm  E
le va
tio n
Fr ac
tu re
H yp
oe xp
an si
on
C en
tra l V
en ou
s C
at he
te r
H er
ni a
K yp
ho si
s
S te
rn ot
om y
G oi
te r
B ul
la
B ro
nc hi
ec ta
si s
M as
s
C al
ci fie
d D
en si
tie s
A de
no pa
th y
O st
eo pe
ni a
A zy
go s
Lo be
P ne
um ot
ho ra
x
P ne
um op
er ito
ne o
E m
ph ys
em a
In fa
rc tio
n
S ub
cu ta
ne ou
s E
m ph
ys em
a
H yd
ro pn
eu m
ot ho
ra x
10 1
10 2
10 3
N um
be r o
f i m
ag es
Task 1 classes Task 2 classes
Fig. 1. Per-class label distribution in the CXR-LT 2026 evaluation sets (development + test).
Table 1. Overview of the CXR-LT 2026 dataset. Tasks Dataset Source # CXRs Curation
1 Training PadChest 142,928 From reports Development PadChest-GR 1,620 By radiologists Test PadChest-GR 1,400 By radiologists
2 Training PadChest 142,928 From reports Development PadChest-GR 200 By radiologists Internal Test PadChest-GR 305 By radiologists External Test NIH Chest X-ray 79 By radiologists
(30) Vertebral Degenerative Changes. Figure 1 shows the label distribution in the evaluation set.
Specifically, the labels for both the development and test sets were derived from the PadChest-GR dataset [12], which is a radiologist-annotated subset of PadChest. In PadChest-GR, several radiologists provided image-level annotations for each chest X-ray. From this dataset, we selected 3,020 frontal chest X-rays (exclud-ing lateral projections) that contained at least one of the 30 “seen” classes. These cases were then split into development and test sets at approximately a 1:1 ratio. Stratified sampling was applied to main-tain the class distribution as evenly as possible across two splits, thereby ensuring a balanced and reliable evaluation setting.
The training set for Task 1 was constructed from the 142,928 images from the PadChest that were not included in the PadChest-GR subset. These images are accompanied by Spanish radiology reports, from which labels were automatically extracted. We used these report-derived labels as supervision for model training. In con-trast, the radiologist-annotated PadChest-GR subset was reserved exclusively for development and final evaluation.
This design allows models to learn from large-scale but poten-tially noisy labels, while being evaluated on higher-quality expert annotations. Such a separation better reflects realistic clinical AI de-velopment, where large quantities of weakly labeled data are avail-able for training, but rigorous evaluation relies on carefully curated expert labels.
2.2.2. Task 2: Open-World Generalization
This task assesses the model’s ability to recognize 6 “Unseen” classes that were strictly excluded from training. Labels for Task 2 were also derived from PadChest-GR. Building on the out-of-distribution (OOD) taxonomy defined in Task 3 of the CXR-LT 2024 challenge [8], we retained the same five OOD categories from the previous edition to ensure continuity and comparability across challenges. In addition, we introduced one additional rare condi-tion, Goiter, resulting in a six-class OOD label set for open-world evaluation: (1) Adenopathy, (2) Bulla, (3) Goiter, (4) Infarction, (5) Osteopenia, (6) Scoliosis. Figure 1 shows the label distribution in the evaluation set.
We used the same training set as Task 1 for in-distribution train-ing , without providing any labels for the six unseen classes. To build an internal test set, we collected 505 chest X-ray images from PadChest-GR, which contained at least one of the 6 ‘unseen’ classes. These images were split into development and test sets using an ap-proximate 2:3 ratio, following the same protocol as Task 1.
In addition to the internal test set, we constructed an external test dataset using the NIH ChestX-ray dataset to further assess gen-eralization. We selected 159 candidate chest X-rays with potential presence of at least one of the six “unseen” classes. All candidate im-ages were then independently reviewed by three radiologists. Only those images for which at least two radiologists confirmed the corre-sponding finding were included in the final external test set, resulting in 79 externally validated OOD cases.
2.3. Evaluation Metrics
Since this is a multi-label classification problem with severe class imbalance, we used mean Average Precision (mAP) as the primary evaluation metric [13], computed as the macro-averaged AP across the 30 classes in Task 1 or the 6 classes in Task 2.
For completeness, we also reported mean AUC (mAUC) and mean F1 score (mF1), using a fixed decision threshold of 0.5 for each class. These metrics were displayed on the leaderboard to provide additional insights, but did not contribute to team rankings.
Table 2. Task 1 leaderboard (in-distribution multi-label classifica-tion).
Rank Team Name mAP AUROC F1
1 CVMAIL × MIHL 0.5854 0.9259 0.3518 2 Cool Peace 0.4827 0.9186 0.3162 3 VIU 0.4599 0.8827 0.4504 4 Bibimbap-Bueno 0.4297 0.8753 0.2482 5 Nikhil Rao Sulake 0.3950 0.8591 0.0945 6 UGVIA team 0.2362 0.7756 0.2353 7 2025110451 0.0614 0.4925 0.0000 8 mshamani 0.0580 0.5020 0.0264 9 laghaei 0.0580 0.5012 0.0302
10 uccaeid 0.0576 0.5001 0.0337
2.4. Challenge procedure
The challenge was conducted in a staged timeline to ensure fair eval-uation and encourage iterative model development. The training set was released on November 24, 2025, allowing teams to explore the data, design models, and develop baseline approaches. After an initial period, the development set was released from December 1, 2025, to January 19, 2026. Participants could submit predictions on this set and access immediate feedback via the online CondaBench platform [14], enabling them to analyze performance, identify weak-nesses, and refine their models.
Once the development phase concluded, the final test set was released from January 20, 2026, to February 4, 2026, for evalua-tion. The evaluation period was based on ’blind test’ rules. Specifi-cally, teams were asked to submit no more than five valid predictions without any access to ground-truth labels and could not see any re-sults for the submission. The submitted results were evaluated cen-trally, and the final leaderboard rankings were computed based on the predefined primary metric (mAP), with secondary metrics such as mAUC and mF1 provided for additional insights and used only to break ties when teams have the same mAP score.
After the final evaluation stage, each participating team was re-quired to submit a technical report summarizing its methodology.
3. RESULTS
3.1. Team participation across stages
A total of 72 teams initially registered and obtained access to the training data. During the development phase, 23 teams actively sub-mitted predictions to the public leaderboard, totaling 2,475 submis-sions, reflecting sustained engagement and iterative model refine-ment. At the final evaluation stage, 21 teams submitted complete test-set predictions for official ranking. Following the announcement of final results, all eligible teams were required to submit a techni-cal report describing their methodology. Only teams that completed this final submission were considered for inclusion in the challenge summary. Overall, participation gradually decreased from registra-tion to final submission, a trend commonly observed in competi-tive machine learning challenges. Nevertheless, strong engagement during the development phase and competitive performance at the fi-nal stage indicate sustained interest and high-quality methodological contributions from the leading teams.
Table 3. Task 2 leaderboard (zero-shot / OOD multi-label classifica-tion).
Rank Team Name mAP AUROC F1
1 CVMAIL × MIHL 0.4315 0.8073 0.1183 2 Cool Peace 0.3106 0.6705 0.2025 3 zuang 0.2235 0.5903 0.1742 4 2025110451 0.1799 0.5275 0.0000 5 laghaei 0.1686 0.5032 0.2303 5 uccaeid 0.1686 0.5032 0.2303 5 mshamani 0.1686 0.5032 0.2303
3.2. Task 1: Robust Prediction Results
Table 2 summarizes the results for the top ten teams in Task 1. Team CVMAIL × MIHL achieved a clear lead with an mAP of 0.5854, outperforming the second-place team Cool Peace (mAP 0.4827), by over 0.10. Its high AUROC of 0.9259 further indicates strong rank-ing capability across the full range of decision thresholds.
Interestingly, the third-place team VIU obtained a lower mAP (0.4599) and AUROC (0.8827) than the top two teams, but achieved the highest F1-score (0.4504). This suggests that their model oper-ates at a more favorable decision threshold for binary predictions, despite weaker overall ranking performance.
Beyond the top three, performance drops sharply: the sixth-ranked team attains an mAP of 0.2362, and teams ranked seventh to tenth remain close to chance level in AUROC. These results high-light both the difficulty of long-tailed multi-label classification un-der distribution shift and the importance of well-calibrated decision thresholds with strong representation learning in this setting.
3.3. Task 2: Open-World / OOD Multi-Label Classification
Table 3 summarizes the top-performing submissions in Task 2. Overall, performance is substantially lower than in Task 1, reflect-ing the difficulty of detecting previously unseen findings under multi-center distribution shift.
Team CVMAIL × MIHL again ranked first, achieving an mAP of 0.4315 and an AUROC of 0.8073. Although these scores are lower than their in-distribution performance, they indicate that the underlying representation is still able to rank OOD cases reason-ably well in a zero-shot setting. The second-place team Cool Peace obtained an mAP of 0.3106 and AUROC of 0.6705, but achieved a higher F1-score (0.2025) than CVMAIL × MIHL. This suggests that their model operates at a more favorable decision threshold for binary OOD detection despite weaker overall ranking ability. The third-place team zuang reached an intermediate regime with mAP of 0.2235 and F1 of 0.1742.
Beyond the top three teams, performance rapidly approaches chance level, with AUROC values close to 0.5 and highly unsta-ble F1-scores. These results highlight that, while strong vision– language or foundation-model-based approaches can provide non-trivial zero-shot capability, robust open-world detection of rare con-ditions remains a challenging and unresolved problem in CXR anal-ysis.
4. DISCUSSION
4.1. The Dominance of Foundation Models
The consistent top performance of CVMAIL × MIHL across both tasks suggests the use of a robust Vision-Language Pre-training (VLP) foundation model. Their ability to maintain high mAP on both seen and unseen classes supports the hypothesis that align-ing visual features with medical text embeddings can substantially enhance generalization. In particular, strong performance in the open-world setting indicates that multimodal alignment enables meaningful semantic transfer, making it a highly effective strategy for developing clinically robust AI systems under distribution shift and limited supervision.
4.2. Calibration vs. Discrimination
A key observation in Task 1 is the mismatch between ranking-based metrics (mAP/AUROC) and threshold-dependent decision metrics (F1-score). The winning team CVMAIL × MIHL achieved the best mAP (0.5854) and AUROC (0.9259), indicating a strong abil-ity to correctly rank positive cases across classes. In contrast, the third-place team VIU obtained lower mAP (0.4599) and AUROC (0.8827), but achieved the highest F1-score (0.4504). This sug-gests that their operating threshold was more favorable for binary decision-making, despite comparatively weaker overall ranking per-formance.
These results highlight that strong discrimination capability does not automatically translate into optimal decision utilityat a fixed threshold. Therefore, both ranking metrics and threshold-dependent metrics, such as F1-score, should be considered when assessing models for potential clinical use.
5. CONCLUSION
CXR-LT 2026 provides a practical benchmark for long-tailed and zero-shot chest X-ray classification. Our results show that current AI models can already recognize a wide range of findings, but they still struggle to make reliable decisions on rare conditions and under limited supervision. We hope that this dataset and the released base-line solutions will support the community in building more robust and trustworthy clinical AI tools for chest X-ray interpretation.
6. ACKNOWLEDGMENTS
This work was supported by the US National Science Foundation Career Grant (2145640). We thank Dr. Fengnian Zhao (West China School of Medicine) for his valuable assistance in supporting the evaluation phase of the challenge.
7. REFERENCES
[1] S Kevin Zhou, Hayit Greenspan, Christos Davatzikos, James S Duncan, Bram Van Ginneken, Anant Madabhushi, Jerry L Prince, Daniel Rueckert, and Ronald M Summers, “A review of deep learning in medical imaging: Imaging traits, technol-ogy trends, case studies with progress highlights, and future promises,” Proceedings of the IEEE, vol. 109, no. 5, pp. 820– 838, 2021.
[2] Gregory Holste, Song Wang, Ziyu Jiang, Thomas C Shen, George Shih, Ronald M Summers, Yifan Peng, and Zhangyang Wang, “Long-tailed classification of thorax diseases on chest
x-ray: A new benchmark study,” in MICCAI Workshop on Data Augmentation, Labelling, and Imperfections. Springer, 2022, pp. 22–32.
[3] Yifan Zhang, Bingyi Kang, Bryan Hooi, Shuicheng Yan, and Jiashi Feng, “Deep long-tailed learning: A survey,” IEEE transactions on pattern analysis and machine intelligence, vol. 45, no. 9, pp. 10795–10816, 2023.
[4] Ruru Zhang, E Haihong, Lifei Yuan, Jiawen He, Hongxing Zhang, Shengjuan Zhang, Yanhui Wang, Meina Song, and Lifei Wang, “Mbnm: multi-branch network based on memory features for long-tailed medical image recognition,” Computer Methods and Programs in Biomedicine, vol. 212, pp. 106448, 2021.
[5] Zhixiong Yang, Junwen Pan, Yanzhan Yang, Xiaozhou Shi, Hong-Yu Zhou, Zhicheng Zhang, and Cheng Bian, “Proco: Prototype-aware contrastive learning for long-tailed medical image classification,” in International conference on med-ical image computing and computer-assisted intervention. Springer, 2022, pp. 173–182.
[6] Lie Ju, Xin Wang, Lin Wang, Tongliang Liu, Xin Zhao, Tom Drummond, Dwarikanath Mahapatra, and Zongyuan Ge, “Re-lational subsets knowledge distillation for long-tailed retinal diseases recognition,” in International Conference on Med-ical Image Computing and Computer-Assisted Intervention. Springer, 2021, pp. 3–12.
[7] Gregory Holste, Song Wang, Ajay Jaiswal, Yuzhe Yang, Mingquan Lin, Yifan Peng, and Atlas Wang, “Cxr-lt: Multi-label long-tailed classification on chest x-rays,” PhysioNet, vol. 5, no. 19, pp. 1, 2023.
[8] Mingquan Lin, Gregory Holste, Song Wang, Yiliang Zhou, Yishu Wei, Imon Banerjee, Pengyi Chen, Tianjie Dai, Yuexi Du, Nicha C Dvornek, et al., “Cxr-lt 2024: A miccai challenge on long-tailed, multi-label, and zero-shot disease classification from chest x-ray,” arXiv preprint arXiv:2506.07984, 2025.
[9] Aurelia Bustos, Antonio Pertusa, Jose-Maria Salinas, and Maria De La Iglesia-Vaya, “Padchest: A large chest x-ray im-age dataset with multi-label annotated reports,” Medical image analysis, vol. 66, pp. 101797, 2020.
[10] Alistair Johnson, Tom Pollard, Roger Mark, Seth Berkowitz, and Steven Horng, “MIMIC-CXR Database,” PhysioNet, Sept. 2019, Version 2.0.0.
[11] R Summers, “Nih chest x-ray dataset of 14 common thorax disease categories,” NIH Clinical Center: Bethesda, MD, USA, 2019.
[12] Daniel Coelho de Castro, Aurelia Bustos, Shruthi Ban-nur, Stephanie L Hyland, Kenza Bouzid, Maria Teodora Wetscherek, Maria Dolores Sánchez-Valverde, Lara Jaques-Pérez, Lourdes Pérez-Rodrı́guez, Kenji Takeda, et al., “Padchest-gr: A bilingual chest x-ray dataset for grounded radiology report generation,” NEJM AI, vol. 2, no. 7, pp. AIdbp2401120, 2025.
[13] Mark Everingham, Luc Van Gool, Christopher KI Williams, John Winn, and Andrew Zisserman, “The pascal visual object classes (voc) challenge,” International journal of computer vision, vol. 88, no. 2, pp. 303–338, 2010.
[14] Zhen Xu, Sergio Escalera, Adrien Pavão, Magali Richard, Wei-Wei Tu, Quanming Yao, Huan Zhao, and Isabelle Guyon, “Codabench: Flexible, easy-to-use, and reproducible meta-benchmark platform,” Patterns, vol. 3, no. 7, pp. 100543, 2022.