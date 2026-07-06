
Chest X-ray Foundation Model with Global and Local Representations Integration
[Back to arXiv](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2F)[](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2Fabs%2F2502.05142v1)[](https://www.google.com/url?sa=E&q=about%3Ainvalid%23zClosurez)
[Back to arXiv](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2F)
This is**experimental HTML**to improve accessibility. We invite you to report rendering errors. Use Alt+Y to toggle on accessible reporting links and Alt+Shift+Y to toggle off. Learn more[about this project](https://www.google.com/url?sa=E&q=https%3A%2F%2Finfo.arxiv.org%2Fabout%2Faccessible_HTML.html)and[help improve conversions](https://www.google.com/url?sa=E&q=https%3A%2F%2Finfo.arxiv.org%2Fhelp%2Fsubmit_latex_best_practices.html).
[Why HTML?](https://www.google.com/url?sa=E&q=https%3A%2F%2Finfo.arxiv.org%2Fabout%2Faccessible_HTML.html)[Report Issue](#myForm)[Back to Abstract](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2Fabs%2F2502.05142v1)[Download PDF](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2Fpdf%2F2502.05142v1)[](https://www.google.com/url?sa=E&q=about%3Ainvalid%23zClosurez)
## Table of Contents
[License: CC BY 4.0](https://www.google.com/url?sa=E&q=https%3A%2F%2Finfo.arxiv.org%2Fhelp%2Flicense%2Findex.html%23licenses-available)
arXiv:2502.05142v1 [eess.IV] 07 Feb 2025Chest X-ray Foundation Model with Global and Local Representations Integration
Report issue for preceding element
Zefan Yang Xuanang Xu Jiajin Zhang Ge Wang \IEEEmembership Fellow, IEEE
Mannudeep K. Kalra and Pingkun Yan \IEEEmembership Senior Member, IEEE Z. Yang, X. Xu, G. Wang, and P. Yan* are with the Department of Biomedical Engineering and Center for Biotechnology and Interdisciplinary Studies, Rensselaer Polytechnic Institute, Troy, NY, USA.J. Zhang was with the Department of Biomedical Engineering and Center for Biotechnology and Interdisciplinary Studies, Rensselaer Polytechic Institute, when he contributed to this work.M. K. Kalra is with the Department of Radiology, Massachusetts General Hospital, Harvard Medical School, Boston, MA, USA.This research was funded in part by the NSF CAREER award 2046708 and the NIA Predoctoral Training Program For Alzheimer's Disease At The Interface Of Data Science, Engineering And Biology Training Program T32AG078123.*Corresponding author: yanp2@rpi.edu
Report issue for preceding elementAbstract
Report issue for preceding element
Chest X-ray (CXR) is the most frequently ordered imaging test, supporting diverse clinical tasks from thoracic disease detection to postoperative monitoring. However, task-specific classification models are limited in scope, require costly labeled data, and lack generalizability to out-of-distribution datasets. To address these challenges, we introduce CheXFound, a self-supervised vision foundation model that learns robust CXR representations and generalizes effectively across a wide range of downstream tasks. We pretrain CheXFound on a curated CXR-1M dataset, comprising over one million unique CXRs from publicly available sources. We propose a Global and Local Representations Integration (GLoRI) module for downstream adaptations, by incorporating disease-specific local features with global image features for enhanced performance in multilabel classification. Our experimental results show that CheXFound outperforms state-of-the-art models in classifying 40 disease findings across different prevalence levels on the CXR-LT 24 dataset and exhibits superior label efficiency on downstream tasks with limited training data. Additionally, CheXFound achieved significant improvements on new tasks with out-of-distribution datasets, including opportunistic cardiovascular disease risk estimation and mortality prediction. These results highlight CheXFound's strong generalization capabilities, enabling diverse adaptations with improved label efficiency. The project source code is publicly available at[https://github.com/RPIDIAL/CheXFound](https://www.google.com/url?sa=E&q=https%3A%2F%2Fgithub.com%2FRPIDIAL%2FCheXFound).
Report issue for preceding element
{IEEEkeywords}
Chest X-ray, Foundation Model, Knowledge Distillation, Self-supervised Learning, Pretraining.
Report issue for preceding element
## 1 Introduction
Report issue for preceding element
\IEEEPARstart
Chest X-ray (CXR) is one of the most commonly-ordered imaging tests worldwide [[1](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2Fhtml%2F2502.05142v1%23bib.bib1)] . Clinical CXR interpretation encompasses a broad spectrum of tasks, including detecting diseases associated with the lungs, heart, blood vessel, and bones, as well as monitoring postoperative recovery and the positioning of support devices. With advancements in computer-aided diagnosis, these tasks now extend even further to include opportunistic disease risk assessment, such as cardiovascular disease [[2](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2Fhtml%2F2502.05142v1%23bib.bib2),[3](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2Fhtml%2F2502.05142v1%23bib.bib3)] , mortality risk [[4](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2Fhtml%2F2502.05142v1%23bib.bib4)] , and diabetes [[5](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2Fhtml%2F2502.05142v1%23bib.bib5)] , among other factors not directly quantifiable by human eyes. Training specialized classification models for each task from scratch poses significant limitations. Such models are typically effective only within a narrow scope of pathologies and struggle to generalize to out-of-distribution datasets. Furthermore, developing these models requires requires extensive labeled datasets, which are both cost-prohibitive and inefficient. These challenges underscore the need for self-supervised models that can learn robust representations and demonstrate superior generalization capabilities across diverse tasks.
Report issue for preceding element
Recent advancements in the field of computer vision [[6](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2Fhtml%2F2502.05142v1%23bib.bib6),[7](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2Fhtml%2F2502.05142v1%23bib.bib7),[8](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2Fhtml%2F2502.05142v1%23bib.bib8),[9](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2Fhtml%2F2502.05142v1%23bib.bib9)] demonstrate that self-supervised vision models can produce task-agnostic and semantic-rich image representations that achieve improved performance on a broad spectrum of downstream tasks. Such models are called foundation models because of their superior capabilities to adapt to diverse downstream tasks when pretrained on large-scale data. Recent works in self-supervised learning for CXR interpretation adopt a series of advanced training strategies to learn high-quality image representations, including contrastive learning [[10](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2Fhtml%2F2502.05142v1%23bib.bib10)] , masked image modeling (MIM) [[11](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2Fhtml%2F2502.05142v1%23bib.bib11)] , and self-distillation [[12](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2Fhtml%2F2502.05142v1%23bib.bib12)] . Research further use CXRs and their clinical reports to perform contrastive language-image pretraining [[13](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2Fhtml%2F2502.05142v1%23bib.bib13)] . However, these studies have two major limitations. First, they only evaluate model performance for classifying a narrow range of disease findings, without considering the long-tail nature of pathologies in CXR and the opportunistic CXR interpretation tasks, such as cardiovascular disease (CVD) risk estimation and mortality prediction. Second, these studies simply rely on the global image features for disease classification, overlooking the use of CXR representations learned by the foundation models to provide disease-specific local features to enhance performance. Addressing these limitations is pivotal to the development of the CXR foundation models towards clinical applications which often involve interpreting a wide range of disease findings. It also has broader implications by enabling CVD risk estimation and mortality prediction with a routine CXR.
Report issue for preceding element
In this work, we introduce CheXFound, a vision foundation model specialized for CXR image analysis that learns high-quality CXR representations and generalizes effectively across a wide range of thoracic disease classification and opportunistic risk estimation tasks. We pretrain CheXFound on a curated CXR-1M dataset, comprising more than one million unique CXRs from 13 publicly available datasets, including MIMIC-CXR [[14](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2Fhtml%2F2502.05142v1%23bib.bib14)] , CheXpert [[15](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2Fhtml%2F2502.05142v1%23bib.bib15)] , PadChest [[16](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2Fhtml%2F2502.05142v1%23bib.bib16)] , CXR14 [[17](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2Fhtml%2F2502.05142v1%23bib.bib17)] , BRAX [[18](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2Fhtml%2F2502.05142v1%23bib.bib18)] , VinDr-CXR [[19](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2Fhtml%2F2502.05142v1%23bib.bib19)] , and CANDID-PTX [[20](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2Fhtml%2F2502.05142v1%23bib.bib20)] , among others. Our CheXFound model is pretrained via DINOv2 [[21](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2Fhtml%2F2502.05142v1%23bib.bib21)] , a state-of-the-art self-supervised learning method with strong off-the-shelf linear probe performance. For downstream adaptation, we propose a Global and Local Representations Integration (GLoRI) module. GLoRI is trained on top of the frozen CheXFound model. It uses the attentional principle to compute disease-specific local features and integrates them with the global image features to improve the multilabel classification performance.
Report issue for preceding element
We assess CheXFound's performance on two tiers of CXR interpretation tasks, including thoracic disease classification and opportunistic risk estimation. CheXFound outperforms previous state-of-the-art models such as RAD-DINO [[12](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2Fhtml%2F2502.05142v1%23bib.bib12)] , EVA-X [[11](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2Fhtml%2F2502.05142v1%23bib.bib11)] , and CheXzero [[13](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2Fhtml%2F2502.05142v1%23bib.bib13)] across 40 disease findings at different prevalence levels on the CXR-LT 24 dataset [[22](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2Fhtml%2F2502.05142v1%23bib.bib22)] . Besides, CheXFound demonstrates superior label efficiency, which achieves best-performing results on the Shenzhen, Montgomery, and JSRT datasets with limited training data. We also find that CheXFound achieves significant performance increases compared with its comparisons for the out-of-distribution tasks, including opportunistic CVD risk estimation and mortality prediction on the PLCO dataset [[23](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2Fhtml%2F2502.05142v1%23bib.bib23)] . Overall, we demonstrate CheXFound's strong generalization capabilities across a wide range of downstream tasks on in-distribution and out-of-distribution datasets. CheXFound's strong representation quality can enable diverse downstream adaptations with improved label efficiency.
Report issue for preceding element
## 2 Related works
Report issue for preceding element
### 2.1 Self-supervised Visual Representation Learning
Report issue for preceding element
Our study is mostly related to self-supervised visual representation learning. After the success of masked language modeling in language domain, masked autoencoder (MAE) [[7](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2Fhtml%2F2502.05142v1%23bib.bib7)] and BEiT [[24](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2Fhtml%2F2502.05142v1%23bib.bib24)] translate the idea into visual representation learning, which assume the pretext task of recovering masked pixels can train networks to learn visual information and context. Another family of self-supervised learning methods (SimCLR [[25](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2Fhtml%2F2502.05142v1%23bib.bib25)] and MoCov3 [[6](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2Fhtml%2F2502.05142v1%23bib.bib6)] ) apply contrastive learning objectives, assuming augmentation invariance of image representations and aiming to learn contrastive class representations. These methods have been reported to achieve inferior linear probe performance and require fine-tuning backbone features [[21](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2Fhtml%2F2502.05142v1%23bib.bib21)] . They also do not translate well into medical applications [[26](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2Fhtml%2F2502.05142v1%23bib.bib26)] . Beyond the above methods, another family of self-supervised learning methods rely on a knowledge distillation framework first introduced by BYOL [[27](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2Fhtml%2F2502.05142v1%23bib.bib27)] , which bootstraps latent features of a teacher network to train a student network. DINO [[8](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2Fhtml%2F2502.05142v1%23bib.bib8)] applies self-distillation with the Transformer architecture and enforce similarity of categorical distributions. iBOT [[9](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2Fhtml%2F2502.05142v1%23bib.bib9)] extends the framework with masked image modeling. DINOv2 [[21](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2Fhtml%2F2502.05142v1%23bib.bib21)] carefully curates pretraining data with deduplication and further makes modifications to improve training. Overall, self-distillation methods excel at linear probe evaluation and have demonstrated generalizability in medical application [[12](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2Fhtml%2F2502.05142v1%23bib.bib12),[26](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2Fhtml%2F2502.05142v1%23bib.bib26)] . Our study follows this methodology to train CheXFound with strong representation quality.
Report issue for preceding element
### 2.2 Foundation Models for Medical Applications
Report issue for preceding element
The surge in available data and computational resources have enabled the large-scale pretraining of foundation models. Studies have demonstrated that scaling foundation models in data and model sizes can achieve performance increases across a wide array of downstream tasks [[7](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2Fhtml%2F2502.05142v1%23bib.bib7),[21](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2Fhtml%2F2502.05142v1%23bib.bib21),[26](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2Fhtml%2F2502.05142v1%23bib.bib26)] . In medical domain, research works have developed multiple categories of foundation models differing in technical approaches and data modalities. Our study is related to vision-centric foundation models. RAD-DINO [[12](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2Fhtml%2F2502.05142v1%23bib.bib12)] and EVA-X [[11](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2Fhtml%2F2502.05142v1%23bib.bib11)] are two foundation models in CXR domain. Compared to CheXFound with ViT-L pretrained on CXR-1M, these models are limited in model and data scales. Another category of foundation models incorporate vision and text data for multimodal pretraining. CheXzero [[13](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2Fhtml%2F2502.05142v1%23bib.bib13)] , BiomedCLIP [[28](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2Fhtml%2F2502.05142v1%23bib.bib28)] , PubMedCLIP [[29](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2Fhtml%2F2502.05142v1%23bib.bib29)] use contrastive vision-language pretraining, which is effective in zero-shot classification. Further development of vision-language models takes advantage of instruction-tuning to improve reasoning and detailed description capabilities [[30](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2Fhtml%2F2502.05142v1%23bib.bib30),[31](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2Fhtml%2F2502.05142v1%23bib.bib31),[32](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2Fhtml%2F2502.05142v1%23bib.bib32)] . Overall, research empirically finds that vision-language models achieve inferior performance than vision-centric foundation models in CXR classification [[12](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2Fhtml%2F2502.05142v1%23bib.bib12)] . In this study, we focus on the vision-centric foundation model and investigate its capability for extensitve CXR classification tasks. To the best of our knowledge, our work employs the largest-scale self-supervised pretraining with over 1 million unique CXRs.
Report issue for preceding element
## 3 Materials and Methods
Report issue for preceding element
Figure 1: Overview of self-supervised pretraining of CheXFound, using publicly available CXRs from multiple institutions with a masked image modeling objective and a [CLS] token alignment objective. Report issue for preceding element Table 1: Curation of CXR-1M with publicly available datasets from diverse institutions for self-supervised pretraining. CXR-1M is subsetted into CXR-207K and CXR-744K to evaluate the data scalability of self-supervised models.
| Datasets | View | Findings | image # |
| --- | --- | --- | --- |
| MIMIC-CXR [[14](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2Fhtml%2F2502.05142v1%23bib.bib14)] | Frontal, Lateral | 14 diseases | 207,096 |

Datasets
View
Findings
image #
MIMIC-CXR [[14](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2Fhtml%2F2502.05142v1%23bib.bib14)]
Frontal, Lateral
14 diseases
207,096
| Total number of images in CXR-207K: 207,096 |  |  |  |
| --- | --- | --- | --- |
| CheXpert [[15](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2Fhtml%2F2502.05142v1%23bib.bib15)] | Frontal, Lateral | 14 diseases | 223,648 |
| PadChest [[16](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2Fhtml%2F2502.05142v1%23bib.bib16)] | Frontal, Lateral | 193 diseases | 160,861 |
| CXR14 [[17](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2Fhtml%2F2502.05142v1%23bib.bib17)] | Frontal | 14 diseases | 112,120 |
| BRAX [[18](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2Fhtml%2F2502.05142v1%23bib.bib18)] | Frontal, Lateal | 14 diseases | 40,967 |

Total number of images in CXR-207K: 207,096
CheXpert [[15](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2Fhtml%2F2502.05142v1%23bib.bib15)]
Frontal, Lateral
14 diseases
223,648
PadChest [[16](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2Fhtml%2F2502.05142v1%23bib.bib16)]
Frontal, Lateral
193 diseases
160,861
CXR14 [[17](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2Fhtml%2F2502.05142v1%23bib.bib17)]
Frontal
14 diseases
112,120
BRAX [[18](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2Fhtml%2F2502.05142v1%23bib.bib18)]
Frontal, Lateal
14 diseases
40,967
| Total number of images in CXR-744K: 744,692 |  |  |  |
| --- | --- | --- | --- |
| VinDr-CXR [[19](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2Fhtml%2F2502.05142v1%23bib.bib19)] | Frontal | 28 diseases | 18,000 |
| CANDID-PTX [[20](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2Fhtml%2F2502.05142v1%23bib.bib20)] | Frontal | Pneumothorax | 19,237 |
| SIIM-ACR [[33](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2Fhtml%2F2502.05142v1%23bib.bib33)] | Frontal | Pneumothorax | 18,499 |
| Object-CXR [[34](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2Fhtml%2F2502.05142v1%23bib.bib34)] | Frontal | Foreign objects | 9,000 |
| COVID-19 [[35](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2Fhtml%2F2502.05142v1%23bib.bib35)] | Frontal | COVID-19 | 7,597 |
| COVIDx CXR-4 [[36](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2Fhtml%2F2502.05142v1%23bib.bib36)] | Frontal | COVID-19 | 84,818 |
| MIDRC COVIDx [[37](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2Fhtml%2F2502.05142v1%23bib.bib37)] | Frontal | COVID-19 | 23,001 |
| BIMCV COVID+ [[38](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2Fhtml%2F2502.05142v1%23bib.bib38)] | Frontal, Lateral | COVID-19 | 80,889 |
| Total number of images in CXR-1M: 1,005,733 |  |  |  |

Total number of images in CXR-744K: 744,692
VinDr-CXR [[19](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2Fhtml%2F2502.05142v1%23bib.bib19)]
Frontal
28 diseases
18,000
CANDID-PTX [[20](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2Fhtml%2F2502.05142v1%23bib.bib20)]
Frontal
Pneumothorax
19,237
SIIM-ACR [[33](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2Fhtml%2F2502.05142v1%23bib.bib33)]
Frontal
Pneumothorax
18,499
Object-CXR [[34](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2Fhtml%2F2502.05142v1%23bib.bib34)]
Frontal
Foreign objects
9,000
COVID-19 [[35](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2Fhtml%2F2502.05142v1%23bib.bib35)]
Frontal
COVID-19
7,597
COVIDx CXR-4 [[36](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2Fhtml%2F2502.05142v1%23bib.bib36)]
Frontal
COVID-19
84,818
MIDRC COVIDx [[37](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2Fhtml%2F2502.05142v1%23bib.bib37)]
Frontal
COVID-19
23,001
BIMCV COVID+ [[38](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2Fhtml%2F2502.05142v1%23bib.bib38)]
Frontal, Lateral
COVID-19
80,889
Total number of images in CXR-1M: 1,005,733
Report issue for preceding element
### 3.1 CXR-1M for Pretraining CheXFound
Report issue for preceding element
As detailed in Table[1](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2Fhtml%2F2502.05142v1%23S3.T1), we curated the CXR-1M dataset for self-supervised pretraining by retrieving in total 1,005,733 unique CXRs from 13 publicly available datasets [[14](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2Fhtml%2F2502.05142v1%23bib.bib14),[15](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2Fhtml%2F2502.05142v1%23bib.bib15),[16](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2Fhtml%2F2502.05142v1%23bib.bib16),[17](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2Fhtml%2F2502.05142v1%23bib.bib17),[36](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2Fhtml%2F2502.05142v1%23bib.bib36),[18](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2Fhtml%2F2502.05142v1%23bib.bib18),[37](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2Fhtml%2F2502.05142v1%23bib.bib37),[38](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2Fhtml%2F2502.05142v1%23bib.bib38),[19](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2Fhtml%2F2502.05142v1%23bib.bib19),[35](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2Fhtml%2F2502.05142v1%23bib.bib35),[34](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2Fhtml%2F2502.05142v1%23bib.bib34),[20](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2Fhtml%2F2502.05142v1%23bib.bib20),[33](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2Fhtml%2F2502.05142v1%23bib.bib33)] that were released for various downstream tasks, including disease diagnosis, abnormality detection, foreign objection detection, and segmentation. To learn comprehensive representations for multiview CXR analysis, both frontal-view in PA (posterior-anterior) or AP (anterior-posterior) and lateral-view CXRs were included into CXR-1M.
Report issue for preceding element
To evaluate the data scalability of self-supervised pretraining, we further created CXR-207K and CXR-744K, denoting two subsets of CXR-1M, as shown in Table[1](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2Fhtml%2F2502.05142v1%23S3.T1). CXR-207K contains approximately 207K CXRs from MIMIC-CXR. CXR-744K contains around 744K CXRs from five datasets: MIMIC-CXR, CheXpert, PadChest, CXR14, and BRAX.
Report issue for preceding element
We used DINOv2 [[21](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2Fhtml%2F2502.05142v1%23bib.bib21)] , a state-of-the-art self-supervised learning method, to pretrain CheXFound on CXR-1M. DINOv2 inherits designs from DINO [[8](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2Fhtml%2F2502.05142v1%23bib.bib8)] and iBOT [[9](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2Fhtml%2F2502.05142v1%23bib.bib9)] and incorporates two self-distillation objectives: the masked image modeling loss ℒ MIM subscript ℒ MIM \mathcal{L}*{\texttt{MIM}} caligraphic_L start_POSTSUBSCRIPT MIM end_POSTSUBSCRIPT and the [CLS] token alignment loss ℒ [CLS] subscript ℒ [CLS] \mathcal{L}*{\texttt{[CLS]}} caligraphic_L start_POSTSUBSCRIPT [CLS] end_POSTSUBSCRIPT . It uses a teacher-student knowledge distillation architecture as shown in Fig.[1](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2Fhtml%2F2502.05142v1%23S3.F1)to learn CXR representations. Masked image modeling uses the teacher network as an online tokenizer, which generates patch tokens from intact images to guide the student network in reconstructing masked patch tokens. This approach enables the student network to learn both visual features and contextual information effectively. On the other hand, the [CLS] token alignment loss ℒ [CLS] subscript ℒ [CLS] \mathcal{L}_{\texttt{[CLS]}} caligraphic_L start_POSTSUBSCRIPT [CLS] end_POSTSUBSCRIPT enforces similarity between [CLS] tokens output by the teacher and student networks. This approach aims to train the network to learn high-level class representations with off-the-shelf linear probe capabilities.
Report issue for preceding element
### 3.2 Global and Local Representation Integration for Multilabel Classification
Report issue for preceding element
For the downstream evaluation of CheXFound, the linear probe classifier is a pivotal tool to evaluate the quality of pretrained representations. However, the linear probe classifier has limited capability to address the multilabel classification problem commonly seen in CXR interpretation, since it generally relies on the global image features from a single [CLS] token for classifying a wide range of pathologies and lacks essential local details to support the predictions. In contrast, patch tokens from our pretrained CheXFound contain rich CXR representations and high-level contextual information learned via masked image modeling, which can provide disease-specific local features to substantially reduce ambiguities arisen from using the [CLS] token for classifying multiple pathologies. To take advantage of both local and global features for disease classification, we introduce GLoRI (Fig.[2](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2Fhtml%2F2502.05142v1%23S3.F2)), which utilizes a cross-attention layer with disease queries to summarize patch token features and a skip-connection to integrate the [CLS] token towards final prediction.
Report issue for preceding element
To be specific, GLoRI receives output patch tokens 𝐮 Patch ∈ ℝ N × D model superscript 𝐮 Patch superscript ℝ 𝑁 subscript 𝐷 model \mathbf{u}^{\texttt{Patch}}\in\mathbb{R}^{N\times D_{\text{model}}} bold_u start_POSTSUPERSCRIPT Patch end_POSTSUPERSCRIPT ∈ blackboard_R start_POSTSUPERSCRIPT italic_N × italic_D start_POSTSUBSCRIPT model end_POSTSUBSCRIPT end_POSTSUPERSCRIPT from the frozen CheXFound backbone as input, where D model subscript 𝐷 model D_{\text{model}} italic_D start_POSTSUBSCRIPT model end_POSTSUBSCRIPT is the backbone embedding dimension. Since there can be a dimension mismatch between the backbone and GLoRI, we use a linear embedding layer to project 𝐮 Patch superscript 𝐮 Patch \mathbf{u}^{\texttt{Patch}} bold_u start_POSTSUPERSCRIPT Patch end_POSTSUPERSCRIPT to the GLoRI dimensional space:
Report issue for preceding element
𝐮 ′  Patch = ReLU  ( Linear embed  ( 𝐮 Patch ) ) , superscript 𝐮 ′ Patch ReLU superscript Linear embed superscript 𝐮 Patch \mathbf{u}^{\prime\texttt{Patch}}=\text{ReLU}(\text{Linear}^{\text{embed}}(% \mathbf{u}^{\texttt{Patch}})), bold_u start_POSTSUPERSCRIPT ′ Patch end_POSTSUPERSCRIPT = ReLU ( Linear start_POSTSUPERSCRIPT embed end_POSTSUPERSCRIPT ( bold_u start_POSTSUPERSCRIPT Patch end_POSTSUPERSCRIPT ) ) ,
(1)
where 𝐮 ′  Patch ∈ ℝ N × D GLoRI superscript 𝐮 ′ Patch superscript ℝ 𝑁 subscript 𝐷 GLoRI \mathbf{u}^{\prime\texttt{Patch}}\in\mathbb{R}^{N\times D_{\text{GLoRI}}} bold_u start_POSTSUPERSCRIPT ′ Patch end_POSTSUPERSCRIPT ∈ blackboard_R start_POSTSUPERSCRIPT italic_N × italic_D start_POSTSUBSCRIPT GLoRI end_POSTSUBSCRIPT end_POSTSUPERSCRIPT is the projected by the linear embedding layer Linear embed  ( ⋅ ) superscript Linear embed ⋅ \text{Linear}^{\text{embed}}(\cdot) Linear start_POSTSUPERSCRIPT embed end_POSTSUPERSCRIPT ( ⋅ ) to the patch token sequence with dimension D GLoRI subscript 𝐷 GLoRI D_{\text{GLoRI}} italic_D start_POSTSUBSCRIPT GLoRI end_POSTSUBSCRIPT . In GLoRI, to extract disease-specific local features using the cross-attention layer, we initialize M 𝑀 M italic_M disease queries corresponding to M 𝑀 M italic_M disease findings, denoted as 𝐪 ∈ ℝ M × D key 𝐪 superscript ℝ 𝑀 subscript 𝐷 key \mathbf{q}\in\mathbb{R}^{M\times D_{\text{key}}} bold_q ∈ blackboard_R start_POSTSUPERSCRIPT italic_M × italic_D start_POSTSUBSCRIPT key end_POSTSUBSCRIPT end_POSTSUPERSCRIPT . The keys 𝐤 ∈ ℝ M × D key 𝐤 superscript ℝ 𝑀 subscript 𝐷 key \mathbf{k}\in\mathbb{R}^{M\times D_{\text{key}}} bold_k ∈ blackboard_R start_POSTSUPERSCRIPT italic_M × italic_D start_POSTSUBSCRIPT key end_POSTSUBSCRIPT end_POSTSUPERSCRIPT and values 𝐪 ∈ ℝ M × D value 𝐪 superscript ℝ 𝑀 subscript 𝐷 value \mathbf{q}\in\mathbb{R}^{M\times D_{\text{value}}} bold_q ∈ blackboard_R start_POSTSUPERSCRIPT italic_M × italic_D start_POSTSUBSCRIPT value end_POSTSUBSCRIPT end_POSTSUPERSCRIPT for the cross-attention layer are from 𝐮 ′  Patch superscript 𝐮 ′ Patch \mathbf{u}^{\prime\texttt{Patch}} bold_u start_POSTSUPERSCRIPT ′ Patch end_POSTSUPERSCRIPT , which provides rich CXR representations. A scaled dot-product attention module is used to compute attention-pooled features relevant to the query diseases:
Report issue for preceding element
𝐪 ′ = Softmax  ( Linear query  ( 𝐪 )  Linear key  ( 𝐤 ) T D key )  Linear value  ( 𝐯 ) , superscript 𝐪 ′ Softmax superscript Linear query 𝐪 superscript Linear key superscript 𝐤 𝑇 subscript 𝐷 key superscript Linear value 𝐯 \mathbf{q}^{\prime}=\text{Softmax}\left(\frac{\text{Linear}^{\text{query}}(% \mathbf{q})\text{Linear}^{\text{key}}(\mathbf{k})^{T}}{\sqrt{D_{\text{key}}}}% \right)\text{Linear}^{\text{value}}(\mathbf{v}), bold_q start_POSTSUPERSCRIPT ′ end_POSTSUPERSCRIPT = Softmax ( divide start_ARG Linear start_POSTSUPERSCRIPT query end_POSTSUPERSCRIPT ( bold_q ) Linear start_POSTSUPERSCRIPT key end_POSTSUPERSCRIPT ( bold_k ) start_POSTSUPERSCRIPT italic_T end_POSTSUPERSCRIPT end_ARG start_ARG square-root start_ARG italic_D start_POSTSUBSCRIPT key end_POSTSUBSCRIPT end_ARG end_ARG ) Linear start_POSTSUPERSCRIPT value end_POSTSUPERSCRIPT ( bold_v ) ,
(2)
where 𝐪 ′ ∈ ℝ M × D key superscript 𝐪 ′ superscript ℝ 𝑀 subscript 𝐷 key \mathbf{q}^{\prime}\in\mathbb{R}^{M\times D_{\text{key}}} bold_q start_POSTSUPERSCRIPT ′ end_POSTSUPERSCRIPT ∈ blackboard_R start_POSTSUPERSCRIPT italic_M × italic_D start_POSTSUBSCRIPT key end_POSTSUBSCRIPT end_POSTSUPERSCRIPT denotes the output disease queries, which we consider contain disease-specific local features. D key subscript 𝐷 key D_{\text{key}} italic_D start_POSTSUBSCRIPT key end_POSTSUBSCRIPT is the dimension of the key tokens. Last, we concatenate 𝐪 ′ superscript 𝐪 ′ \mathbf{q}^{\prime} bold_q start_POSTSUPERSCRIPT ′ end_POSTSUPERSCRIPT with the [CLS] token to construct the GLoRI output token sequence. For multilabel classification, each GLoRI output token is projected by a linear classifier supervised by a binary cross-entropy loss.
Report issue for preceding element
Overall, GLoRI applies the attentional principle, which shares similarity with previous works, such as Perceiver [[39](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2Fhtml%2F2502.05142v1%23bib.bib39)] and DETR [[40](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2Fhtml%2F2502.05142v1%23bib.bib40)] , for CheXFound's downstream evaluation. We empirically demonstrate that GLoRI extracts local features relevant to disease abnormalities in CXRs in Section[6.1](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2Fhtml%2F2502.05142v1%23S6.SS1).
Report issue for preceding element
Figure 2: Global and Local Representations Integration (GLoRI) for evaluating CheXFound on downstream tasks. GLoRI is appended on top of the frozen CheXFound backbone. GLoRI uses disease queries to compute attention-pooled CXR representations and integrates the global image features from [CLS] token for disease finding classification. For the opportunistic CXR interpretation, additional disease queries are created for GLoRI to retrieve representations related to the CVD risk estimation and mortality prediction.
.
Report issue for preceding element
Report issue for preceding element
## 4 Experimental Design
Report issue for preceding element
### 4.1 Implementation Details
Report issue for preceding element4.1.1 Self-supervised pretraining details
Report issue for preceding element
We conducted self-supervised pretraining of CheXFound on our curated CXR-1M dataset (Table[1](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2Fhtml%2F2502.05142v1%23S3.T1)) using the ViT-L architecture with a patch size of 16 × \times × 16 pixels. The loss weights for ℒ [CLS] subscript ℒ [CLS] \mathcal{L}*{\texttt{[CLS]}} caligraphic_L start_POSTSUBSCRIPT [CLS] end_POSTSUBSCRIPT and ℒ MIM subscript ℒ MIM \mathcal{L}*{\texttt{MIM}} caligraphic_L start_POSTSUBSCRIPT MIM end_POSTSUBSCRIPT were set to 1.0 and 3.0, respectively. The momentum to compute the exponential moving average of the student network was set to 0.994. We varied the global and local crop sizes to pretrain CheXFound at a rang of resolutions. Specifically, we set the global and local crop size pairs to be (512, 144), (448, 128), (336, 128), and (224, 96). We set the number of global and local crops to 2 and 8, respectively. For masked image modeling, we set the proportion of masked patches to the range (0.1, 0.5). We trained CheXFound for 100 epochs with an epoch length of 2,500 iterations and a batch size of 14 per graphics processing unit (GPU). We used the AdamW optimizer with an initial learning rate of 2e-4. We applied a Cosine annealing schedule for learning rate decay and a warm up period of 10 epochs. We pretrained CheXFound on a DGX-1 server with 8 × 8\times 8 × NVIDIA A100 40GB GPUs. Depending on the image resolutions, the pretraining processes take around 48 to 96 hours. The project source code is publicly available at[https://github.com/RPIDIAL/CheXFound](https://www.google.com/url?sa=E&q=https%3A%2F%2Fgithub.com%2FRPIDIAL%2FCheXFound).
Report issue for preceding element4.1.2 Downstream evaluation details
Report issue for preceding element
In downstream evaluation, we trained GLoRI with feature representations from the frozen CheXFound. We took the concatenated representations from the last 4 layers of CheXFound as the input to GLoRI. We set the embedding dimension of GLoRI to 768. Disease queries were randomly initialized with a standard normal distribution. For the cross-attention layer, we used the multihead attention mechanism and set the number of heads to 8. To train GLoRI, we used the AdamW optimizer and conduct a thorough learning rate search in {1e-5, 2e-5, 5e-5, 1e-4, 2e-4, 5e-4, 1e-3, 2e-3, 5e-3} to obtain the best-performing learning rate on the validation set. We then combined the training and validation sets for a second round of training using the best learning rate. To maximize the number of images that the GLoRI module processes during downstream adaptation, we trained GLoRI for 10 epochs on CXR-LT 24, CheXpert, and PLCO and 100 epochs on Shenzhen, Mongomery, and JSRT. We set the batch size to 16 for Montgomery and JSRT and 256 for CXR-LT 24, CheXpert, Shenzhen, and PLCO.
Report issue for preceding element
### 4.2 Experimental Design
Report issue for preceding element
To rigorously evaluate CheXFound's in-distribution and out-of-distribution performance, we employed an extensive classification benchmark, consisting of in-distribution datasets (CXR-LT 24 [[22](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2Fhtml%2F2502.05142v1%23bib.bib22)] and CheXpert [[15](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2Fhtml%2F2502.05142v1%23bib.bib15)] ) and out-of-distribution datasets (Shenzhen [[41](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2Fhtml%2F2502.05142v1%23bib.bib41)] , Montgomery [[41](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2Fhtml%2F2502.05142v1%23bib.bib41)] , Japanese Society of Radiological Technology (JSRT) [[42](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2Fhtml%2F2502.05142v1%23bib.bib42)] , and Prostate, Lung, Colorectal, and Ovarian (PLCO) Cancer Screening Trial [[23](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2Fhtml%2F2502.05142v1%23bib.bib23)] ). Following recent works in vision-centric foundation models [[12](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2Fhtml%2F2502.05142v1%23bib.bib12),[26](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2Fhtml%2F2502.05142v1%23bib.bib26)] , we split the evaluation datasets into training, validation, and test splits. To avoid any potential data contamination, we included only the training set in CXR-LT 24 and the training and validation sets in CheXpert for self-supervised pretraining, while keeping the test set unseen. For the out-of-distribution datasets (Shenzhen, Montgomery, and JSRT), none of the images in the training, validation, and test sets were used for self-supervised pretraining.
Report issue for preceding element
Although the MIMIC-CXR dataset is the common benchmark to evaluate the performance of CXR interpretation models, its labels contain only 14 findings. To assess the generalizability of foundation models across diverse disease types, we conducted experiments on the CXR-LT 24 dataset which includes the annotations of 40 disease findings at different levels of prevalence (Fig.[4](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2Fhtml%2F2502.05142v1%23S5.F4)a). To evaluate the model performance, we divided CXR-LT 24 into a training set of 207,096 images and a test set of 51,775 images.
Report issue for preceding element
To evaluate the performance of the foundation models against the annotations on five selected pathologies (atelectasis, cardiomegaly, consolidation, edema, and pleural effusion) by board-certificated radiologists, we incorporated the CheXpert dataset. It was divided into 191,027 frontal-view images in the training set, 202 images in the validation set, and 518 images in the test set.
Report issue for preceding element
To assess the out-of-distribution generalization capabilities of the foundation models, we also performed evaluation on the Shenzhen and Montgomery datasets for tuberculosis detection and the JSRT database for lung nodule detection. The Shenzhen, Montgomery, and JSRT datasets were divided into training, validation, and test splits with a ratio of 70:10:20. Shenzhen contains 463 training images, 65 validation images, and 134 test images. Montgomery contains 96 training images, 14 validation images, and 28 test images. JSRT contains 171 training images, 24 validation images, and 50 test images.
Report issue for preceding element
To evaluate the extended predictive power of the foundation models, we obtained the lung screening CXRs from the PLCO trial and extracted the all-cause mortality and cardiovascular disease mortality labels from the up to 25-year follow-up data. The PLCO CXRs were divided into training, validation, and test sets of 133,543 images, 19,099 images, and 38,058 images respectively.
Report issue for preceding element
Since the CXR interpretation problem often involves severe class imbalance, we employed two metrics to evaluate model performance: the area under the precision-recall curve (AUPRC) and the area under the receiver operating characteristic curve (AUROC). For the multilabel classification problem, we computed the average of the metrics over disease findings. We estimated the 95% confidence intervals of the model performance in AUPRC and AUROC over 1,000 bootstrapped samples. To test statistical significance, we used a two-sided paired permutation test with 1,000 permutations to assess the observed performance differences of the two models for disease findings.
Report issue for preceding element
## 5 Experimental Results
Report issue for preceding element Table 2: Comparison CheXFound and other foundation models when using linear probe and GLoRI for classification. Values inside the parentheses indicate the 95% confidence intervals. Values in bold indicate the best results.
| Classifier | Foundation | CXR-LT 24 |  | CheXpert |  | Shenzhen |  | Montgomery |  | JSRT |  |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| methods | models | AUPRC | AUROC | AUPRC | AUROC | AUPRC | AUROC | AUPRC | AUROC | AUPRC | AUROC |
| Linear probe | PubMedCLIP [[29](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2Fhtml%2F2502.05142v1%23bib.bib29)] | 0.089(.088–.089) | 0.561(.554–.568) | 0.277(.244–.311) | 0.595(.564–.628) | 0.857(.786–.913) | 0.814(.738–.887) | 0.565(.306–.817) | 0.534(.310–.750) | 0.785(.630–.912) | 0.685(.511–.833) |
| ^^ | BiomedCLIP [[28](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2Fhtml%2F2502.05142v1%23bib.bib28)] | 0.117(.116–.118) | 0.643(.636–.649) | 0.557(.504–.607) | 0.841(.822–.860) | 0.903(.843–.949) | 0.885(.827–.934) | 0.925(.791–1.0) | 0.929(.822–1.0) | 0.589(.427–.755) | 0.432(.265–.601) |
| ^^ | CheXzero [[13](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2Fhtml%2F2502.05142v1%23bib.bib13)] | 0.112(.111–.112) | 0.552(.545–.558) | 0.468(.424–.509) | 0.778(.754–.798) | 0.929(.884–.962) | 0.906(.851–.950) | 0.964(.869–1.0) | 0.970(.898–1.0) | 0.759(.597–.885) | 0.620(.453–.777) |
| ^^ | EVA-X [[11](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2Fhtml%2F2502.05142v1%23bib.bib11)] | 0.114(.113–.115) | 0.596(.590–.602) | 0.468(.422–.512) | 0.788(.763–.812) | 0.840(.738–.921) | 0.824(.746–.898) | 0.577(.320–.809) | 0.509(.278–.749) | 0.641(.472–.797) | 0.490(.312–.660) |
| ^^ | RAD-DINO [[12](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2Fhtml%2F2502.05142v1%23bib.bib12)] | 0.114(.113–.114) | 0.557(.570–.583) | 0.463(.422–.503) | 0.746(.715–.778) | 0.883(.818–.933) | 0.861(.798–.916) | 0.637(.369–.842) | 0.561(.316–.788) | 0.747(.585–.888) | 0.623(.456–.778) |
| ^^ | CheXFound | 0.209(.204–.214) | 0.799(.794–.804) | 0.620(.630–.727) | 0.876(.860–.892) | 0.974(.949–.992) | 0.967(.935–.990) | 0.988(.939–1.0) | 0.990(.952–1.0) | 0.918(.826–.975) | 0.856(.741–.948) |
| GLoRI head | PubMedCLIP [[29](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2Fhtml%2F2502.05142v1%23bib.bib29)] | 0.116(.115–.117) | 0.649(.643–.655) | 0.501(.450–.552) | 0.804(.778–.828) | 0.897(.832–.946) | 0.867(.807–.927) | 0.628(.363–.866) | 0.694(.484–.872) | 0.652(.483–.810) | 0.493(.330–.654) |
| ^^ | BiomedCLIP [[28](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2Fhtml%2F2502.05142v1%23bib.bib28)] | 0.122(.121–.123) | 0.643(.636–.649) | 0.552(.506–.593) | 0.829(.809–.847) | 0.921(.870–.957) | 0.897(.840–.944) | 0.900(.738–1.0) | 0.898(.744–1.0) | 0.634(.470–.789) | 0.505(.291–.704) |
| ^^ | CheXzero [[13](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2Fhtml%2F2502.05142v1%23bib.bib13)] | 0.131(.130–.132) | 0.671(.665–.677) | 0.599(.551–.647) | 0.888(.868–.905) | 0.912(.852–.954) | 0.894(.838–.942) | 0.726(.451–.901) | 0.653(.396–.882) | 0.640(.467–.807) | 0.485(.323–.662) |
| ^^ | EVA-X [[11](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2Fhtml%2F2502.05142v1%23bib.bib11)] | 0.149(.147–.150) | 0.679(.672–.685) | 0.614(.571–.659) | 0.870(.853–.888) | 0.928(.881–.964) | 0.896(.835–.945) | 0.977(.909–1.0) | 0.979(.918–1.0) | 0.866(.760–.936) | 0.748(.615–.864) |
| ^^ | RAD-DINO [[12](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2Fhtml%2F2502.05142v1%23bib.bib12)] | 0.173(.171–.176) | 0.723(.717–.729) | 0.639(.593–.687) | 0.884(.869–.898) | 0.909(.854–.952) | 0.885(.823–.936) | 0.909(.747–1.0) | 0.911(.782–1.0) | 0.683(.503–.861) | 0.615(.440–.783) |
| ^^ | CheXFound | 0.252(.247–.258) | 0.830(.826–.834) | 0.679(.630–.727) | 0.908(.894–.921) | 0.983(.960–.996) | 0.978(.951–.995) | 1.000(1.0–1.0) | 1.000(1.0–1.0) | 0.986(.956–1.0) | 0.975(.931–1.0) |

Classifier
Foundation
CXR-LT 24
CheXpert
Shenzhen
Montgomery
JSRT
methods
models
AUPRC
AUROC
AUPRC
AUROC
AUPRC
AUROC
AUPRC
AUROC
AUPRC
AUROC
Linear probe
PubMedCLIP [[29](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2Fhtml%2F2502.05142v1%23bib.bib29)]
0.089(.088–.089)
0.561(.554–.568)
0.277(.244–.311)
0.595(.564–.628)
0.857(.786–.913)
0.814(.738–.887)
0.565(.306–.817)
0.534(.310–.750)
0.785(.630–.912)
0.685(.511–.833)
^^
BiomedCLIP [[28](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2Fhtml%2F2502.05142v1%23bib.bib28)]
0.117(.116–.118)
0.643(.636–.649)
0.557(.504–.607)
0.841(.822–.860)
0.903(.843–.949)
0.885(.827–.934)
0.925(.791–1.0)
0.929(.822–1.0)
0.589(.427–.755)
0.432(.265–.601)
^^
CheXzero [[13](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2Fhtml%2F2502.05142v1%23bib.bib13)]
0.112(.111–.112)
0.552(.545–.558)
0.468(.424–.509)
0.778(.754–.798)
0.929(.884–.962)
0.906(.851–.950)
0.964(.869–1.0)
0.970(.898–1.0)
0.759(.597–.885)
0.620(.453–.777)
^^
EVA-X [[11](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2Fhtml%2F2502.05142v1%23bib.bib11)]
0.114(.113–.115)
0.596(.590–.602)
0.468(.422–.512)
0.788(.763–.812)
0.840(.738–.921)
0.824(.746–.898)
0.577(.320–.809)
0.509(.278–.749)
0.641(.472–.797)
0.490(.312–.660)
^^
RAD-DINO [[12](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2Fhtml%2F2502.05142v1%23bib.bib12)]
0.114(.113–.114)
0.557(.570–.583)
0.463(.422–.503)
0.746(.715–.778)
0.883(.818–.933)
0.861(.798–.916)
0.637(.369–.842)
0.561(.316–.788)
0.747(.585–.888)
0.623(.456–.778)
^^
CheXFound
0.209(.204–.214)
0.799(.794–.804)
0.620(.630–.727)
0.876(.860–.892)
0.974(.949–.992)
0.967(.935–.990)
0.988(.939–1.0)
0.990(.952–1.0)
0.918(.826–.975)
0.856(.741–.948)
GLoRI head
PubMedCLIP [[29](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2Fhtml%2F2502.05142v1%23bib.bib29)]
0.116(.115–.117)
0.649(.643–.655)
0.501(.450–.552)
0.804(.778–.828)
0.897(.832–.946)
0.867(.807–.927)
0.628(.363–.866)
0.694(.484–.872)
0.652(.483–.810)
0.493(.330–.654)
^^
BiomedCLIP [[28](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2Fhtml%2F2502.05142v1%23bib.bib28)]
0.122(.121–.123)
0.643(.636–.649)
0.552(.506–.593)
0.829(.809–.847)
0.921(.870–.957)
0.897(.840–.944)
0.900(.738–1.0)
0.898(.744–1.0)
0.634(.470–.789)
0.505(.291–.704)
^^
CheXzero [[13](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2Fhtml%2F2502.05142v1%23bib.bib13)]
0.131(.130–.132)
0.671(.665–.677)
0.599(.551–.647)
0.888(.868–.905)
0.912(.852–.954)
0.894(.838–.942)
0.726(.451–.901)
0.653(.396–.882)
0.640(.467–.807)
0.485(.323–.662)
^^
EVA-X [[11](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2Fhtml%2F2502.05142v1%23bib.bib11)]
0.149(.147–.150)
0.679(.672–.685)
0.614(.571–.659)
0.870(.853–.888)
0.928(.881–.964)
0.896(.835–.945)
0.977(.909–1.0)
0.979(.918–1.0)
0.866(.760–.936)
0.748(.615–.864)
^^
RAD-DINO [[12](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2Fhtml%2F2502.05142v1%23bib.bib12)]
0.173(.171–.176)
0.723(.717–.729)
0.639(.593–.687)
0.884(.869–.898)
0.909(.854–.952)
0.885(.823–.936)
0.909(.747–1.0)
0.911(.782–1.0)
0.683(.503–.861)
0.615(.440–.783)
^^
CheXFound
0.252(.247–.258)
0.830(.826–.834)
0.679(.630–.727)
0.908(.894–.921)
0.983(.960–.996)
0.978(.951–.995)
1.000(1.0–1.0)
1.000(1.0–1.0)
0.986(.956–1.0)
0.975(.931–1.0)
Report issue for preceding element Table 3: Comparison of CheXFound with the end-to-end trained model and vision-language foundation models. Values inside the parentheses indicate the 95% confidence intervals. Values in bold indicate the best results.
| Classifier | Foundation | CXR-LT 24 |  | CheXpert |  | Shenzhen |  | Montgomery |  | JSRT |  |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| methods | models | AUPRC | AUROC | AUPRC | AUROC | AUPRC | AUROC | AUPRC | AUROC | AUPRC | AUROC |
| End-to-end | ConvNeXt [[43](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2Fhtml%2F2502.05142v1%23bib.bib43)] | 0.170(.168–.173) | 0.761(.756–.766) | 0.657(.608–.704) | 0.886(.867–.903) | 0.923(.870–.963) | 0.891(.823–.945) | 0.622(.362–.862) | 0.670(.458–.872) | 0.750(.586–.886) | 0.608(.456–.761) |
| Img-text align. | PubMedCLIP [[29](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2Fhtml%2F2502.05142v1%23bib.bib29)] | 0.068(.068–.069) | 0.531(.524–.537) | 0.255(.221–.294) | 0.582(.550–.618) | 0.577(.457–.700) | 0.540(.437–.637) | 0.440(.246–.672) | 0.426(.216–.658) | 0.596(.426–.758) | 0.403(.244–.572) |
| ^^ | BiomedCLIP [[28](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2Fhtml%2F2502.05142v1%23bib.bib28)] | 0.071(.071–.072) | 0.539(.533–.545) | 0.356(.317–.393) | 0.653(.626–.681) | 0.795(.705–.878) | 0.760(.680–.836) | 0.786(.567–.936) | 0.714(.487–.912) | 0.692(.516–.859) | 0.554(.397–.722) |
| ^^ | CheXzero [[13](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2Fhtml%2F2502.05142v1%23bib.bib13)] | 0.134(.133–.136) | 0.668(.662–.674) | 0.646(.600–.692) | 0.888(.868–.905) | 0.875(.804–.933) | 0.849(.776–.911) | 0.967(.870–1.0) | 0.969(.889–1.0) | 0.708(.532–.863) | 0.530(.378–.698) |
| GLoRI head | CheXFound | 0.252(.247–.258) | 0.830(.826–.834) | 0.679(.630–.727) | 0.908(.894–.921) | 0.983(.960–.996) | 0.978(.951–.995) | 1.000(1.0–1.0) | 1.000(1.0–1.0) | 0.986(.956–1.0) | 0.975(.931–1.0) |

Classifier
Foundation
CXR-LT 24
CheXpert
Shenzhen
Montgomery
JSRT
methods
models
AUPRC
AUROC
AUPRC
AUROC
AUPRC
AUROC
AUPRC
AUROC
AUPRC
AUROC
End-to-end
ConvNeXt [[43](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2Fhtml%2F2502.05142v1%23bib.bib43)]
0.170(.168–.173)
0.761(.756–.766)
0.657(.608–.704)
0.886(.867–.903)
0.923(.870–.963)
0.891(.823–.945)
0.622(.362–.862)
0.670(.458–.872)
0.750(.586–.886)
0.608(.456–.761)
Img-text align.
PubMedCLIP [[29](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2Fhtml%2F2502.05142v1%23bib.bib29)]
0.068(.068–.069)
0.531(.524–.537)
0.255(.221–.294)
0.582(.550–.618)
0.577(.457–.700)
0.540(.437–.637)
0.440(.246–.672)
0.426(.216–.658)
0.596(.426–.758)
0.403(.244–.572)
^^
BiomedCLIP [[28](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2Fhtml%2F2502.05142v1%23bib.bib28)]
0.071(.071–.072)
0.539(.533–.545)
0.356(.317–.393)
0.653(.626–.681)
0.795(.705–.878)
0.760(.680–.836)
0.786(.567–.936)
0.714(.487–.912)
0.692(.516–.859)
0.554(.397–.722)
^^
CheXzero [[13](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2Fhtml%2F2502.05142v1%23bib.bib13)]
0.134(.133–.136)
0.668(.662–.674)
0.646(.600–.692)
0.888(.868–.905)
0.875(.804–.933)
0.849(.776–.911)
0.967(.870–1.0)
0.969(.889–1.0)
0.708(.532–.863)
0.530(.378–.698)
GLoRI head
CheXFound
0.252(.247–.258)
0.830(.826–.834)
0.679(.630–.727)
0.908(.894–.921)
0.983(.960–.996)
0.978(.951–.995)
1.000(1.0–1.0)
1.000(1.0–1.0)
0.986(.956–1.0)
0.975(.931–1.0)
Report issue for preceding element
### 5.1 Overall performance comparison
Report issue for preceding element
A pivotal characteristic of foundation models lies in their capability to achieve improved performance on a wide range of downstream datasets. To evaluate the capability of foundation models, we compared CheXFound, which uses ViT-L pretrained on CXR-1M, with publicly available pretrained encoders, including RAD-DINO [[12](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2Fhtml%2F2502.05142v1%23bib.bib12)] , EVA-X [[11](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2Fhtml%2F2502.05142v1%23bib.bib11)] , CheXzero [[13](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2Fhtml%2F2502.05142v1%23bib.bib13)] , BiomedCLIP [[28](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2Fhtml%2F2502.05142v1%23bib.bib28)] , PubmedCLIP [[29](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2Fhtml%2F2502.05142v1%23bib.bib29)] , and ConvNeXt [[43](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2Fhtml%2F2502.05142v1%23bib.bib43)] . RAD-DINO was pretrained on a combined dataset comprising MIMIC-CXR, CheXpert, PadChest, CXR14, and BRAX, using the DINOv2 framework. EVA-X was pretrained on MIMIC-CXR, CheXpert, and CXR14 using EVA [[44](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2Fhtml%2F2502.05142v1%23bib.bib44)] technique with contrastive vision features for masked image modeling. CheXzero, a vision-language foundation model, was pretrained on MIMIC-CXR using contrastive language-image pretraining (CLIP) [[45](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2Fhtml%2F2502.05142v1%23bib.bib45)] . BiomedCLIP was pretrained on PMC-15M with image-text pairs collected from scientific articles. PubmedCLIP was initialized with the CLIP model and finetuned on PubMed articles. Finally, ConvNeXt was pretraiend on the ImageNet-22K dataset.
Report issue for preceding element
Figure 3: Detailed Performance for 40 disease findings in AUROC on the CXR-LT 24 dataset. Our CheXFound is compared with the vision-centric foundation models (EVA-X and RAD-DINO), the vision-language pretrained foundation models (CheXzero, BiomedCLIP, and PubMedCLIP), and the end-to-end trained model (ConvNeXt) with ImageNet-22K pretraining. Report issue for preceding element
Figure 4: Model performance under high, medium and low disease prevalence. a, The number of labels for the 40 disease findings on the CXR-LT 24 dataset [[22](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2Fhtml%2F2502.05142v1%23bib.bib22)] . b, Model performance in AUPRC stratified by high, medium and low disease prevalence. Error bars indicate the 95% confidence intervals of AUPRC over 1,000 bootstrapped samples. Report issue for preceding element
To evaluate the effectiveness and generalizability of the representations extracted by the foundation models, we evaluated the linear probe performance across the five datasets (CXR-LT 24, CheXpert, Shenzhen, Montgomery, and JSRT). While linear probe provides a straightforward approach to evaluate the quality of representation, it primarily relies on global image features from the [CLS] token, often resulting in suboptimal performance. Hence, we also evaluated the pretrained encoders using GLoRI, which incorporates attention-pooled local features in addition to the global image features from the [CLS] token. For vision-language pretained encoders, we further validated the quality of their vision representations by examing their correlation with text features for disease finding classification.
Report issue for preceding element
Across all the five classification tasks (CXR-LT 24, CheXpert, Shenzhen, Montgomery, and JSRT), CheXFound consistently outperformed other foundation models in the linear probe setting as shown in Table[2](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2Fhtml%2F2502.05142v1%23S5.T2). On the multilabel, long-tailed classification task (CXT-LT 24), CheXFound achieved an AUPRC of 0.209, outperforming the next best-performing model (either RAD-DINO or EVA-X) by 9.5% ( p < 0.001 𝑝 0.001 p<0.001 italic_p < 0.001 , two-sided paired permutation test). On the five-class multilabel classification task (CheXpert), CheXFound outperformed the next best-performing model (EVA-X) by 8.8% ( p < 0.001 𝑝 0.001 p<0.001 italic_p < 0.001 ) in AUROC. On single-class classification tasks (Shenzhen, Montgomery, and JSRT) with limited amounts of training data, CheXFound similarly outperformed the next best-performing models in AUROC by 11.7% ( p < 0.001 𝑝 0.001 p<0.001 italic_p < 0.001 ), 42.9% ( p < 0.001 𝑝 0.001 p<0.001 italic_p < 0.001 ), and 23.3% ( p < 0.001 𝑝 0.001 p<0.001 italic_p < 0.001 ), respectively.
Report issue for preceding element
We further evaluated the performance of the foundation models using GLoRI across five classification tasks (Table[2](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2Fhtml%2F2502.05142v1%23S5.T2)). The foundation models (CheXFound, RAD-DINO, EVA-X, CheXzero, BiomedCLIP, and PubMedCLIP) with GLoRI generally outperformed their linear probe baselines. Specifically, CheXFound with GLoRI outperformed its linear probe baseline in AUROC by 3.1%, 3.2%, 1.1%, 1.0%, and 11.9% on CXR-LT 24, CheXpert, Shenzhen, Montgomery, and JSRT, respectively. CheXFound with GLoRI also outperformed other foundation models, including CLIP-based models (CheXzero, BioMedCLIP, and PubMedCLIP) under image-text alignment, as well as end-to-end trained ConvNeXt (Table[3](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2Fhtml%2F2502.05142v1%23S5.T3)).
Report issue for preceding element
To show the detailed performance of CheXFound over 40 disease findings, we illustrated CheXFound performance in AUROC against its comparisons in Fig.[3](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2Fhtml%2F2502.05142v1%23S5.F3). CheXFound consistently outperformed other methods across the 40 disease findings in AUROC. We also compared performance in AUPRC over disease findings with high, medium, and low prevalence in Fig.[3](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2Fhtml%2F2502.05142v1%23S5.F3)b. CheXFound outperformed its comparisons under all levels of prevalence, even for underrepresented pathologies in the low prevalence category.
Report issue for preceding element
### 5.2 Opportunistic predictive power
Report issue for preceding element
Beyond thoracic disease detection tasks, we evaluated ChesXFound's generalizability in opportunistic CXR interpretation. For this purpose, we requested access to the CXR arm of the PLCO trial [[46](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2Fhtml%2F2502.05142v1%23bib.bib46)] , which includes digitally scanned CXR films and up to 25-year morality follow-up data. Using this dataset, we investigated CheXFound's predictive capability for cardiovascular disease (CVD) risk and all-cause mortality estimation. We used CheXFound with ViT-L pretrained on CXR-1M in this experiment and compared CheXFound against two vision foundation models (RAD-DINO, EVA-X) and the end-to-end trained model, ConvNeXt.
Report issue for preceding element
CheXFound consistently outperformed its counterparts in both CVD risk and all-cause mortality estimation tasks. CheXFound achieved 0.749 for CVD risk estimation and 0.786 for all-cause mortality estimation in AUROC, significantly outperforming the next best-performing method (ConvNeXt) by 3.5% ( p < 0.001 𝑝 0.001 p<0.001 italic_p < 0.001 ) and 4.1% ( p < 0.001 𝑝 0.001 p<0.001 italic_p < 0.001 ), respectively. For the all-cause mortality estimation task, we divided the test cohort into low-risk and high-risk groups based on the model prediction and computed their Kaplan-Meier curves (Fig.[5](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2Fhtml%2F2502.05142v1%23S5.F5)). The survival distributions for the low-risk and high-risk groups are statistically different ( p < 0.001 𝑝 0.001 p<0.001 italic_p < 0.001 , log-rank test). The end-point survival probabilities are also different by a large margin for low-risk and high-risk groups (78.4% versus 38.4%). Overall, we demonstrated CheXFound generalization capability for opportunistic CXR interpretation.
Report issue for preceding element
Table 4: Model performance on CVD risk and all-cause mortality estimation. Values inside the parentheses are 95% confidence intervals. Values in bold indicate the best-performing results.
| Methods | CVD risk || All-cause mortality ||| ^^ | AUPRC | AUROC | AUPRC | AUROC || --- | --- | --- | --- | --- || ConvNeXt [[43](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2Fhtml%2F2502.05142v1%23bib.bib43)] | 0.249(.240–.257) | 0.714(.705–.723) | 0.638(.629–.646) | 0.745(.736–.753) || EVA-X [[11](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2Fhtml%2F2502.05142v1%23bib.bib11)] | 0.179(.171–.188) | 0.643(.635–.652) | 0.545(.536–.554) | 0.680(.674–.686) || RAD-DINO [[12](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2Fhtml%2F2502.05142v1%23bib.bib12)] | 0.223(.215–231) | 0.687(.679–.695) | 0.615(.607–.622) | 0.723(.716–.729) || CheXFound | 0.289(.276–.301) | 0.749(.741–.756) | 0.695(.687–.702) | 0.786(.782–.791) |
Report issue for preceding element
Figure 5: Kaplan-Meier curves for low-risk and high-risk groups of all-cause mortality on the PLCO dataset. The number of subjects in the test set is 10,509. The survival rates for low-risk and high-risk groups are significantly different (p < < < 0.0001, log-rank test). Shaded areas indicate 95% confidence intervals. Report issue for preceding element Table 5: Model Performance across pretraining data sizes and model scales. Results are given in the mean values of AUPRC and AUROC over 1000 bootstrapped samples. Values inside the parentheses indicate the 95% confidence intervals. Values in bold indicate the best-performing results.
| Pretrain. | Arch. | CXR-LT 24 || CheXpert || Shenzhen || Montgomery || JSRT ||| Data | ^^ | AUPRC | AUROC | AUPRC | AUROC | AUPRC | AUROC | AUPRC | AUROC | AUPRC | AUROC || --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- || CXR-207K | ViT-Base | 0.185(.182–.188) | 0.775(.753–.789) | 0.598(.550–.645) | 0.854(.839–.862) | 0.921(.898–.946) | 0.909(.855–.953) | 0.889(.732–1.0) | 0.897(.742–1.0) | 0.756(.591–.882) | 0.612(.495–.712) || ^^ | ViT-Large | 0.207(.203–.210) | 0.795(.774–.813) | 0.618(.629–.726) | 0.874(.862–.884) | 0.953(.923–.979) | 0.940(.901–.962) | 0.923(.811–1.0) | 0.932(.826–1.0) | 0.775(.620–.892) | 0.668(.537–.784) || CXR-744K | ViT-Base | 0.211(.208–.214) | 0.803(.792–.810) | 0.614(.571–.659) | 0.869(.854–.886) | 0.938(.913–.961) | 0.925(.875–.963) | 0.909(.775–1.0) | 0.915(.785–1.0) | 0.866(.759–.935) | 0.747(.695–.787) || ^^ | ViT-Large | 0.217(.214–.221) | 0.813(.801–.822) | 0.643(.596–.692) | 0.887(.876–.896) | 0.964(.935–.986)) | 0.956(.923–.972) | 0.953(.843–1.0) | 0.957(.845–1.0) | 0.905(.794–.953) | 0.826(.674–.925) || CXR-1M | ViT-Base | 0.219(.215–.223) | 0.815(.811–.819) | 0.632(.583–.679) | 0.877(.853–.896) | 0.957(.924–.979) | 0.947(.925–.963) | 0.923(.788–1.0) | 0.927(.818–1.0) | 0.908(.806–.955) | 0.845(.696–.943) || ^^ | ViT-Large | 0.252(.247–.258) | 0.830(.826–.834) | 0.679(.630–.727) | 0.908(.894–.921) | 0.983(.960–.996) | 0.978(.951–.995) | 1.000(1.0–1.0) | 1.000(1.0–1.0) | 0.986(.956–1.0) | 0.975(.931–1.0) |
Report issue for preceding element
### 5.3 Scalability of self-supervised vision encoders
Report issue for preceding element
The scaling capabilities of the self-supervised vision encoders depends on both the model size and the pretraining data size and diversity [[21](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2Fhtml%2F2502.05142v1%23bib.bib21),[26](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2Fhtml%2F2502.05142v1%23bib.bib26)] . To analyze the scaling trends, we pretrained CheXFound across a range of data scales, with CXR-1M and its two subsets CXR-744K and CXR-207K. We also evaluated the impact of model scale by using ViT-Base (ViT-B) and ViT-Large (ViT-L) as the backbones.
Report issue for preceding element
Our results in Table[5](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2Fhtml%2F2502.05142v1%23S5.T5)demonstrate that CheXFound benefits form both data and model scaling. Increasing the pretraining data from CXR-207K to CXR-1M with a ViT-L backbone leads to significant AUROC improvements of 3.5% ( p < 0.001 𝑝 0.001 p<0.001 italic_p < 0.001 ) on CXR-LT 24, 3.4% ( p < 0.001 𝑝 0.001 p<0.001 italic_p < 0.001 ) on CheXpert, 3.8% ( p < 0.001 𝑝 0.001 p<0.001 italic_p < 0.001 ) on Shenzhen, 6.8% ( p < 0.001 𝑝 0.001 p<0.001 italic_p < 0.001 ) on Montgomery, and 30.7% ( p < 0.001 𝑝 0.001 p<0.001 italic_p < 0.001 ) on JSRT. We observed similar trends when using ViT-B, with performance also improving as we scale up the pretraining data from CXR-207K to CXR-1M. In addition, CheXFound with ViT-L consistently outperformed the ViT-B architecture across different data sizes. These results align with previous studies on scaling ViT models [[21](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2Fhtml%2F2502.05142v1%23bib.bib21),[12](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2Fhtml%2F2502.05142v1%23bib.bib12),[26](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2Fhtml%2F2502.05142v1%23bib.bib26)] .
Report issue for preceding element
Figure 6: Evaluation of CheXFound model on the CXR-LT 24, CheXpert, Shenzhen, Montgomery, and JSRT datasets across a range of pretraining image resolutions. Error bars indicate 95% confidence intervals. Report issue for preceding element
Figure 7: GLoRI attention maps for disease findings of atelectasis, cardiomegaly, consolidation, edema, and pleural effusion, respectively. Each subfigure contains 25 CXRs with their GLoRI attention maps overlaid (bottom) and an anchor CXR with a global attention map overlaid (top). The global attention maps are the averaged attention maps of 25 CXRs after registered to the anchor image. Report issue for preceding element
### 5.4 Impact of CXR resolution
Report issue for preceding element
To assess the impact of CXR resolution used for pretraining, we pretrained CheXFound using ViT-L with a patch size of 16 across a range of input resolution, including 224 2 superscript 224 2 224^{2} 224 start_POSTSUPERSCRIPT 2 end_POSTSUPERSCRIPT , 336 2 superscript 336 2 336^{2} 336 start_POSTSUPERSCRIPT 2 end_POSTSUPERSCRIPT , 448 2 superscript 448 2 448^{2} 448 start_POSTSUPERSCRIPT 2 end_POSTSUPERSCRIPT , and 512 2 superscript 512 2 512^{2} 512 start_POSTSUPERSCRIPT 2 end_POSTSUPERSCRIPT . We empirically found that pretraining at high resolution from scratch cannot produce meaningful representations for downstream tasks. To deal with this problem, we pretrained CheXFound at resolution 224 2 superscript 224 2 224^{2} 224 start_POSTSUPERSCRIPT 2 end_POSTSUPERSCRIPT from scratch and then used the pretrained weights to initialize higher-resolution pretraining at 336 2 superscript 336 2 336^{2} 336 start_POSTSUPERSCRIPT 2 end_POSTSUPERSCRIPT , 448 2 superscript 448 2 448^{2} 448 start_POSTSUPERSCRIPT 2 end_POSTSUPERSCRIPT , and 512 2 superscript 512 2 512^{2} 512 start_POSTSUPERSCRIPT 2 end_POSTSUPERSCRIPT .
Report issue for preceding element
Fig.[6](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2Fhtml%2F2502.05142v1%23S5.F6)shows that self-supervised pretraining at higher resolutions results in improved performance on downstream tasks. Increasing the pretraining resolutions from 2242pixels to 5122pixels significantly improves the AUROC by 3.3% ( p < 0.001 𝑝 0.001 p<0.001 italic_p < 0.001 ), 3.5% ( p < 0.001 𝑝 0.001 p<0.001 italic_p < 0.001 ), 3.7% ( p < 0.001 𝑝 0.001 p<0.001 italic_p < 0.001 ), 10.7% ( p < 0.001 𝑝 0.001 p<0.001 italic_p < 0.001 ), and 35.8% ( p < 0.001 𝑝 0.001 p<0.001 italic_p < 0.001 ) on the CXR-LT 24, CheXpert, Shenzhen, Montgomery, and JSRT datasets, respectively.
Report issue for preceding element
## 6 Discussion and Conclusion
Report issue for preceding element
### 6.1 Interpretation of disease-specific local features
Report issue for preceding element
The interpretabliliy of an artificial intelligence model is crucial to its medical applications. In this study, we trained GLoRI on top of the frozen foundation model. GLoRI inherently provides interpretable attention maps for each pathology. We visualized the attention maps for a selection of five pathologies of 25 CXRs and aligned these attention maps to an anchor CXR via affine registration111 We apply affine registration using the SimpleElastix library:[https://simpleelastix.readthedocs.io](https://www.google.com/url?sa=E&q=https%3A%2F%2Fsimpleelastix.readthedocs.io%2F). to provide a global perspective in Fig.[7](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2Fhtml%2F2502.05142v1%23S5.F7). The attention maps contain precise localization of abnormalities in CXRs and the global attention maps cover the regions where the pathologies constantly occur. To be specific, edema refers to the accumulation of excess fluid and its abnormal regions often diffuse across lungs. This pattern is well captured by our attention maps as we observed in Fig.[7](https://www.google.com/url?sa=E&q=https%3A%2F%2Farxiv.org%2Fhtml%2F2502.05142v1%23S5.F7)d that the critical regions in the individual attention maps scatter over the lungs and the global attention map covers extensive regions of both lungs. However, these attention maps have the limitations of covering partial regions of the abnormalities. For example, the attention maps for cardiomegaly only cover the heart on the left and right regions of the spine, and some maps for pleural effusion only cover the inferior boundaries of the lung while ignore the remaining abnormal regions.
Report issue for preceding element
### 6.2 Generalizability of foundation models
Report issue for preceding element
An important characteristic of CheXFound and other foundation models is their generalization capabilities to in-distribution and out-of-distribution downstream tasks. Compared with other encoders, we found that CheXFound achieved better performances on both in-distribution CXR-LT 24 and CheXpert datasets and out-of-distribution Shenzhen, Montgomery, and JSRT datasets. On the opportunistic CXR interpretation tasks on PLCO, CheXFound also achieved consistent and significant increases over comparison methods. CheXFound's generalizability is attributed to the strong representation quality of frozen features learned via pretraining with large-scale, diverse CXRs. We also demonstrated CheXFound's generalization capabilities on infrequent and underrepresented pathologies. CheXFound achieved significant increases over its comparions in classifying low-prevalence pathologies with lower than 1% occurrence frequencies, demonstrating its superior label efficiency. Although CheXFound with ViT-L achieved robust generalizability, our study did not evaluate the best-performing ViT-giant (ViT-g) architecture in DINOv2, a larger model with 1.1B parameters, which we expect to achieve better generalization performances in CXR interpretation, but it demands more pretraining data and computational resources. Overall, we demonstrated CheXFound's robust generalization capabilities, which we believe can enable diverse downstream adaptations with improved label efficiency.
Report issue for preceding element
### 6.3 Conclusion
Report issue for preceding element
In summary, this work introduces CheXFound, a vision-centric foundation model pretrained via self-distillation on over one million unique CXRs. For downstream adaptations, we trained a GLoRI module on top of the frozen CheXFound, which combines disease-specific local features and global image features to improve the multilabel classification performance. CheXFound outperformed previous methods for classifying 40 disease findings on CXR-LT 24, demonstrating superior label efficiency on datasets with limited training labels, and strong generalization capabilities for opportunistic CXR interpretation on PLCO. The disease-specific local features extracted from CheXFound also carry strong interpretability as visuliazed by the associated attention maps. In our future work, we will continue to explore novel pretraining schemes to further improve the understanding of CXRs by these foundation models.
Report issue for preceding element
## References
Report issue for preceding element
Report IssueReport GitHub Issue
Title:
Content selection saved. Describe the issue below:
Description:
Submit without GitHub Submit in GitHub
Report Issue for Selection
Generated by[L A T E xml](https://www.google.com/url?sa=E&q=https%3A%2F%2Fmath.nist.gov%2F~BMiller%2FLaTeXML%2F)
## Instructions for reporting errors
We are continuing to improve HTML versions of papers, and your feedback helps enhance accessibility and mobile support. To report errors in the HTML that will help us improve conversion and rendering, choose any of the methods listed below:
Our team has already identified[the following issues](https://www.google.com/url?sa=E&q=https%3A%2F%2Fgithub.com%2FarXiv%2Fhtml_feedback%2Fissues). We appreciate your time reviewing and reporting rendering errors we may not have found yet. Your efforts will help us improve the HTML versions for all readers, because disability should not be a barrier to accessing research. Thank you for your continued support in championing open access for all.
Have a free development cycle? Help support accessibility at arXiv! Our collaborators at LaTeXML maintain a[list of packages that need conversion](https://www.google.com/url?sa=E&q=https%3A%2F%2Fgithub.com%2Fbrucemiller%2FLaTeXML%2Fwiki%2FPorting-LaTeX-packages-for-LaTeXML), and welcome[developer contributions](https://www.google.com/url?sa=E&q=https%3A%2F%2Fgithub.com%2Fbrucemiller%2FLaTeXML%2Fissues).