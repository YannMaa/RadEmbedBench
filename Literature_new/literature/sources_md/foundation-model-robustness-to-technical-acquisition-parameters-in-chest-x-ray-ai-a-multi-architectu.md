
**Foundation Model Robustness to Technical Acquisition Parameters in Chest X-Ray AI: A Multi-Architecture Comparative Study with External Validation**
Short title: Foundation Model Robustness in Chest X-Ray AI
Hayden Farquhar, MBBS MPHTM Independent Researcher
**Abstract**Background: Foundation models have emerged as a promising paradigm for medical imaging AI [7], with claims of improved generalization and reduced bias. However, their robustness to technical acquisition parameters remains unexplored. We evaluated whether foundation models exhibit greater robustness to chest radiograph view type (anteroposterior [AP] versus posteroanterior [PA]) compared to traditional convolutional neural networks.**Methods: We compared four model architectures on the RSNA Pneumonia Detection Challenge**dataset (n=26,684 images) and externally validated on the NIH ChestX-ray14 dataset (n=112,120 images): DenseNet-121 (supervised CNN), BiomedCLIP (vision-language model trained on 15 million biomedical image-text pairs), RAD-DINO (self-supervised model trained on 5+ million radiographs), and CheXzero (vision-language model trained on MIMIC-CXR chest radiographs). Primary outcome was the sensitivity gap between AP and PA views, with bootstrap confidence intervals and permutation testing.**Results: On RSNA, CheXzero showed the smallest gap (14.3%, 95% CI: 11.2-17.5%), followed**by RAD-DINO (25.2%, 22.6-27.9%), DenseNet-121 (35.7%, 32.9-38.7%), and BiomedCLIP**(36.1%, 33.5-39.0%). However, on external validation (NIH), model rankings reversed completely: RAD-DINO demonstrated the smallest gap (22.3%, 95% CI: 21.0-23.6%), while CheXzero's gap increased dramatically to 48.9% (95% CI: 47.7-50.1%). Domain-specific**training provided robustness within the training domain but failed to generalize. On PA view pneumonia cases in NIH, 31% were missed by all four models, representing a systematic blind spot. View type explained 61-100% of performance variance across models on both datasets, compared to 0-38% for age and less than 4% for sex.**Conclusions: Foundation models do not eliminate technical acquisition parameter biases in chest**X-ray AI. While domain-specific training (CheXzero) provided superior robustness on internal**validation, this advantage collapsed on external data. Self-supervised learning (RAD-DINO)**demonstrated the most generalizable robustness, with consistent view type gap stability acrossdatasetswithdifferentlabelingschemes(25.2These findings challenge assumptions about foundation model generalization and highlight the need for acquisition parameter auditing in AI regulatory frameworks and multi-site external validation for robustness claims.
Keywords: foundation models, chest radiography, pneumonia detection, algorithmic fairness [12], acquisition parameters, view type bias, external validation, self-supervised learning
Word count: 3,426
**Introduction**Artificial intelligence systems for chest radiograph interpretation are increasingly deployed in clinical practice [1], with applications ranging from pneumonia detection to tuberculosis screening. The landmark CheXNet study demonstrated that a 121-layer DenseNet could achieve radiologist-level pneumonia detection on the NIH ChestX-ray14 dataset, catalyzing rapid development of deep learning approaches for chest radiograph analysis. However, concerns about algorithmic fairness [12] have focused predominantly on demographic factors such as age, sex, and race, while technical acquisition parameters have received comparatively little attention. Chest radiographs can be acquired in anteroposterior (AP) or posteroanterior (PA) projection [14], with important implications for image characteristics. PA views, acquired with the patient standing and the detector against their chest, produce sharper cardiac borders and less magnification. AP views, typically acquired at the bedside in patients too ill to stand, show cardiac magnification and may have lower image quality. Critically, AP imaging is disproportionately used in sicker patients, creating a confounded relationship between acquisition method and disease severity. Foundation models have emerged as a promising paradigm for medical imaging AI [7]. These models, pre-trained on large datasets using self-supervised or vision-language learning, are claimed to offer improved generalization across diverse populations and imaging conditions. BiomedCLIP, trained on 15 million biomedical image-text pairs from PubMed Central articles, represents the general biomedical foundation model approach. CheXzero demonstrated that contrastive learning on MIMIC-CXR image-text pairs enables zero-shot multi-label pathology classification at radiologist-level accuracy without explicit annotations. RAD-DINO employs self-supervised learning on over 800,000 chest radiographs without text supervision. Despite this growing literature on demographic bias [2,3,8,9], no study has systematically examined foundation model robustness to technical acquisition parameters. This represents a critical gap given the documented impact of acquisition factors on traditional CNN performance and the dominance of technical over demographic factors in determining AI performance variance. We previously demonstrated that view type explains 69-87% of performance variance in supervised CNN models for pneumonia detection, far exceeding the contribution of demographic factors. This study extends that work to foundation models, asking: Do modern foundation models exhibit greater robustness to acquisition parameter variation than traditional architectures? And critically, does any observed robustness advantage generalize to external datasets?
**Methods**
**Study Design and Datasets**We conducted a retrospective comparative study using two publicly available chest radiograph datasets with expert annotations and view position metadata. Primary Dataset (RSNA): The RSNA Pneumonia Detection Challenge dataset provides expert annotations of possible pneumonia on chest radiographs [10] from the NIH Clinical Center. The dataset contains 26,684 chest radiographs with bounding box annotations for pneumonia-positive cases from 18 board-certified radiologists and metadata including view position (AP or PA),
patient age, and patient sex extracted from DICOM headers. The dataset included 12,173 AP views (45.7%) and 14,511 PA views (54.3%), with an overall pneumonia prevalence of 22.5%. Pneumonia prevalence differed substantially by view type: 38.3% in AP views versus 9.3% in PA views, consistent with AP imaging being preferentially used in sicker patients. External Validation Dataset (NIH): The NIH ChestX-ray14 dataset [15] contains 112,120 frontal chest radiographs from 30,805 unique patients with 14 disease labels extracted from radiology reports using natural language processing. View position metadata is available in the dataset. The dataset included 68,418 AP views (61.0%) and 43,702 PA views (39.0%). For pneumonia detection, we used "Infiltration" as the primary proxy label (prevalence: 17.7%), consistent with prior literature, with sensitivity analyses using "Consolidation," explicit "Pneumonia" labels, and combined definitions.
**Model Selection**We evaluated four model architectures representing distinct training paradigms: DenseNet-121 (Supervised CNN): A convolutional neural network trained with supervised learning on multiple chest X-ray datasets using the TorchXRayVision library [16]. BiomedCLIP [4] (Vision-Language, General Biomedical): A CLIP-style vision-language model trained on PMC-15M, a dataset of 15 million biomedical image-text pairs from PubMed Central articles spanning diverse imaging modalities. RAD-DINO [6] (Self-Supervised, Radiology-Specific): A vision transformer pretrained on 882,775 chest X-rays using DINOv2 self-supervised learning without text supervision. CheXzero [5] (Vision-Language, Chest X-Ray Specific): A CLIP-style vision-language model trained on 377,110 MIMIC-CXR chest radiographs paired with radiology reports.
**Model Evaluation**Vision-language models (BiomedCLIP, CheXzero) were evaluated using zero-shot classification with text prompts, following the contrastive learning paradigm established by CLIP. For RAD-DINO, which lacks text encoding capability, we trained a linear probe on extracted embeddings using logistic regression. DenseNet-121 was evaluated using its native pneumonia prediction output.
**Statistical Analysis**The primary outcome was the sensitivity gap between AP and PA views, defined as Sensitivity(AP) minus Sensitivity(PA). Optimal classification thresholds were determined using Youden's J statistic. Bootstrap resampling (n=2,000 iterations) generated 95% confidence intervals using stratified sampling to preserve view type and disease status distribution. Secondary outcomes included AUC, calibration metrics (expected calibration error [ECE], Brier score), variance decomposition analysis, and inter-model agreement analysis. For external validation comparison, we assessed whether 95% confidence intervals overlapped between datasets to determine statistical significance of performance changes.
**Results**
**Primary Analysis (RSNA Dataset)**All four models demonstrated statistically significant performance gaps between AP and PA views on the RSNA dataset (all p<0.001, Table 1). CheXzero exhibited the smallest gap at 14.3% (95% CI: 11.2-17.5%), followed by RAD-DINO at 25.2% (22.6-27.9%), DenseNet-121 at 35.7% (32.9-38.7%), and BiomedCLIP at 36.1% (33.5-39.0%). Pairwise comparisons revealed significant differences between model architectures. CheXzero significantly outperformed all other models (all p<0.001), with sensitivity gap reductions of 10.9 percentage points versus RAD-DINO, 21.4 points versus DenseNet-121, and 21.9 points versus BiomedCLIP. The most striking finding was the differential performance between the two vision-language models: CheXzero, trained on chest X-ray-specific data, demonstrated a 2.5-fold smaller view type gap compared to BiomedCLIP, trained on general biomedical images, despite sharing an identical CLIP-based architecture.
**Table 1. View Type Performance Across Model Architectures (RSNA Dataset)**
**Model AUC AP Sens (%) PA Sens (%) Gap (95% CI) P-value**
CheXzero 0.830 89.7 75.4 14.3 (11.2-17.5) <0.001
RAD-DINO 0.905 90.9 65.7 25.2 (22.6-27.9) <0.001
DenseNet-121 0.813 80.6 44.9 35.7 (32.9-38.7) <0.001
BiomedCLIP 0.848 90.3 54.2 36.1 (33.5-39.0) <0.001
*Abbreviations: AUC, area under the receiver operating characteristic curve; AP, anteroposterior; PA, posteroanterior; Sens, sensitivity; CI, confidence interval.*
![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQGYm9GbTMBD9GoF8XsV4NV3pmR6EBVrfF6lcomIpdACsWzaqdM0jFT9buT9FgbNrcc9F29vOZJN0a4kHwhx7VXw899DfDaRvyGhF5tP2EBq5HE6vz959op1NaOdcwo5Pw9jpCmW=w130-h32-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQEB-kkPqMHEfD5FUb3sBX0cQUlkhMKbla6DD-AIhuzC9DLb5j19_yfEd1K55gtzlEqHXh6BwtKQpaBt4s6ZOj20nnPlKVGHGqrWA4vlPuf-REPqyDzA1V1gNRiiT2SOiVhb6jLhYQ=w59-h32-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQFNRTXfPaLb6n9YGQKoOCym-AcLlBav2zD8mZBKSd-u7WuG2uNj00HXcZsR5ItIxoYhTm_-6MgZruBh74OzKuInfUegdRW4PkXB3Qsuwaa5zpdfGPWu503mkxv9hiLg514Q88ee_w=w123-h32-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQGZTHa6g24rEIFf04gOE-HmxxopgiTJ5gHAlxStK0_ZcYavGS6F725FfTf7qFOrdILlENVbepiOUIWtICuKShH-45AdndTAtAI0VXVBjgf4K4m-6a6wiSxiPtxqe-BdMlWX3yex=w123-h32-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQFT7Nr31rxX1FrLwssU2FFHtKlRTxJ4-rBjtUpgQf3AUyJfHqCsEPZkquGQHGzndgoGXgxlHAxG2ss11DgryohVNfgMZsf1ysYK7x4xur-M_bKinFjvTivt_VtkOaFoVdfhM6hMxw=w145-h32-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQGS5T7Q-9sNkqX5gI3VNqJYFnfLERcPNtEQKtC2gjMM34rH6OvqyTUbnoRjYM5JydheLCpNfMCrPaiANaV6C1RItPpuKthwAnAXO3Xqj2CtACd30VWiwgHm8ZAcijadAc9UXWad1Q=w79-h32-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQH5spktGX2ocFMHVQLT5KgLK4G1pUtJGb2sbF3pN-Pap6X3eGOEBTWjyM_9b2SnbwDXPwA-_xtF_L3gc6ZgISJeTekvCWZ6MjtFPHXDxEA-kpuXrHgV_gvl91EHJhka64s-jP9D=w130-h32-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQE5kbi51hFztqJF87ohoPquupGdR5bfZmL8p8TE7ctA6h8wyuFmU4K5Ybwz0hNJaEgxiwGFUQiCyAJR5CCO3iBkNw2QZ29U1i4i6_jZYW2U0TkO0Un8l1DDWGKpaQ7kI1llQeTQ=w59-h32-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQENqj1586C5KTgrKOx_3blQOH9D2-_2Ppqvj_EbnJMPO9CxeTK0L_AVuh5LhAxGyJ5ggzOt_lrhvaQb1Bgq0syFBs2FpfBMriPoFH8mqOe2tc8irCFmH7q5p_6a7KaQ5ObQG_fHKA=w123-h32-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQE-n7_4wGbluJMcAbQ2X-K_I7x1lBV2-THXduvg4wEIN7xQS_C7WHwYKDRFZAJvnUaYxJcd_nF5F0CXV1FUPtFg2z4dT873H2Ju9gxnYGPzlgOP60oW7D3SkYx5oyeK54Q8hHYloQ=w123-h32-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQGCsg2I0ULhL2UnIB9o9JuKo0ewsMERd3AQNU7Km31J91VExeFheSs1PSoCRJxhO-xw5B5h8kPPSJvtdgnOu_wjGU-f5bzdc_lAd7KVNQ-6fZBhJPBTYddmyU4XP2m10j8enDsxRw=w145-h32-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQGkd8QnI6pTmcj1_omIVJj1Lz8WLkPRvjCUj40sCn8Qvh58v7M_dcoC52N7sVXob_h0FqgOfxYvbLoVaB5mj2cbyMxLAidd9IWGpfSJYknQ1IRJz1cLSL2CN9wyd_wJU1R596BEaQ=w79-h32-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQGmlW4mAnTKCJOVIaZmIqmR2RzgdyjZdRKmXWWMU-q9ZYpMZJw3DJ5p9ODNBiWd_6bs7h089mQIqvLABLBuFIMmPvYdc-a8tb0P134jERB1IxGDB06pf9guOtAlOgLT1yBmeZknBw=w130-h32-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQG2dAEfu3LhIov-VuXnrU1PKFvh8paWG8AzPQzpCDU3LoNR4exIBqvkELsHm7ALNDCCmQKNAQNyz3iOAgCvB8e5_Th0F8NCkbhfucgmKJMUQDVS4X1cZbQu6LE0Wp3hTLP8dbf9=w59-h32-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQHftb3KEcvVcumEVHp4hBXW-uRfZvEsUfpyUt2XtiFE1wcVUOaG2vngKpYPtvyxjsmT4tp5urljCXk2MVA8Q87xOLW6HyAPIIeUMgLQdr2Oem6i6c7NC65DOAI6gUfL13GZ3etYAg=w123-h32-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQGnMh3YWsFwIDOEBr-gCC-m49GyLfBgd7CC_2WN0aCj3OhY2cfk88_DzwliwQB4CdC045PbusBr8MqB2tNvXQVyadmQJMNHHRmVTkokQbCNQQdS_3q89-XM_QCM52nSasfln0oW=w123-h32-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQE7USa2W9GH9ueKPAvBzaIgcEee8yZBMz4Q-XqFjHz53atz8rZeQBQ_epREIkYhnJ4CTvoWEM9LsMuB7K36fZ2a88irXAOjAY1c9S8wPGbDWMoBFzwSTRTIuh_GqIC7gSleijUj8w=w145-h32-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQE_YGOSJ_VYZ0WvdP7kR81AC7ryjfbPHqdqUccH-dtXsW2EaPK4I_71zWOIdbif6xM5OpEO699HlkWGxiqtaiFU-t4hiZOv4S7AXToJaZIW9360k82eIJDeiyeGFLTT_GsF1iCPLA=w79-h32-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQF-6fXS3RYN8JT5llJ_cHbYzjsAtqxmql7m_fBF6LO-4C6EfduuPTI34YHc8rO2jjkiAP5nMGRfuprBhzrdlfVrrKTMWb9UnWefu9pNfoONPwq7hk7AlHakTbFFevofpyh2VeND=w130-h32-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQEds1Xru2u9T52nZO9ErRmM-oRwszWzZGs5U4Q6dBBc4q7RejCJz6SxixDuudNtCrrWMihz7sVv4ecSEOdnHlG_D-Z1fffYEo7fV6fPl1Vruxt5qAk7796aat4p4VOGb0AQImd5vw=w59-h32-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQHMwxyvR4JTAKwX914MidQN4YfvQ5ifUVoRs95mn-gEWtD5sGNnJBRem8qVvDwjklAQzh8kh7wkdHpptiAIBBWA5MIqD5fbLH5PS6Y58SknVTOWQPCjVByCeeukWi_NBshFMsRR=w123-h32-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQELJi8S9pxA7gFJdTaASjYKaVmdFhcXG7NjNC5eStK12Gzh1t-46_smEnVGUx-jSg3PBbdE8Dv_f31Wx_9KckzRk3-EDkFZS6Q9BaqZnNdRytEpFYR_XHDLaXsKhBSBnapjdBPZ5w=w123-h32-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQEHfihydCQrwlknUuhYVc2IaYOHMGzgKyJJti0AZy7apPzIvjYG2QmqiADcAvRarKm6PYLePMoZrSuQIBSfb88vQko9jZxh9t5QEw9sUonGkv1fs52W6U7gTrmfIzpUbyLAyGCeqg=w145-h32-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQE8CIf3hssUeJWY36BRXEoF7JEDcYWCUl4Pdvd8x0neypSCx2zssAbolG9KX-ZXdrSC1BjUA_iSlF1U_2ohJdZgXPSn-ktC7PHsiy_LNFA4EaZlxv2ANO3XuDlC3NLhVKgjQV5gmw=w79-h32-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQFYr-zFfs9S6Kt6itsxrM6MQHHc93_MOLYTH6pgq3gB3eUgwXoeXRb93Djyk_d_wIkuFK6iP148XXZIuYMErFQ6EqcEUt3M83kep_4a8AdU_am8Dbd3DsBBKTXXoNc5PwYMWbi5ww=w130-h32-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQE965d9hx3Z7tkvToKAxubCcCLrxQqNQKcTIUUTqOZj1_4Aaq9Vih47HpNvQi5BlYxjredAU47uGz8ILHkbBgGcVxjQ6JjQyg46tkNEGDm4YiGv7p5nr97780dWIfW6Y5uc7Unx3Q=w59-h32-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQFNX_dh4ZUgvuuWgifW-pbC5FLmiEghTVGMfoDxo5g85o7awUFvZMpvb9rVV7cKozB7668izmG2KIWr9FLit61TPMbfP5qgNG0EJ_EkPKuenMreja1HWjWqRK-cH7WOJ4_7N8qY6A=w123-h32-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQGLiyPf7QEX3wFJqnK_X5lZUnxdwb1q6WnU0Rck3FLfDkSsUVcaVj_BOALoObkGfZBHiw_pc1_bpCLLLf57IUK3yM7vh0FW9tA86EnlDBNVZ8gJGHMdKrGgBBRyn8NTrUaaVT2Gug=w123-h32-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQHDUtFz80-2FheY3UVc6gQRArIvhgRb6YbfjKVl2IsX5g1fU89nfBcAJrO89qW5W50QdncQkTtEv1VvpKKLu4qL5QnmTZceCdO-B0RZ_GOtMwBGSmdfaYRQyShms7cQ8ToIbIfioQ=w145-h32-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQH9_-LbcePlJ0vr4rRrhi70u5r-45Naag_rw8a6H9gWZdL7tbfLN5FKbwGQXoUMQ1nX_8nLtz7T3Led25qDLJji2c3oC3ENJcZeAcwwo3QcO5KPTC3xsd4vbAkzvlRaOHOOHSlQ=w79-h32-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQF0QsqeK57VJOKpIrsrOfEm2fxvvBd5LhU2K1BiZV6w-QrX1qicHLBkwP1Gyzc04uBq_ka3IZb6UsF87yDfy_vZD2fXbBGDE78B1dWjOpCZSUQFOmpfT8hqvLiNbFeBS32_a0Dulw=w1280-h768-v0?authuser=0)

**Figure 1. View Type Performance Gap Across Model Architectures (RSNA Dataset). Forest plot**showing sensitivity gap (AP minus PA) with 95% bootstrap confidence intervals for each model. CheXzero demonstrates the smallest gap (14.3%), while BiomedCLIP and DenseNet-121 show the largest gaps (>35%).
**External Validation (NIH ChestX-ray14)**External validation on the NIH ChestX-ray14 dataset (n=112,120) revealed a critical limitation**of domain-specific training: the performance advantage did not generalize (Table 2, Figure**2). Model rankings reversed completely on external data. RAD-DINO demonstrated the smallest gap (22.3%, 95% CI: 21.0-23.6%), showing remarkable consistency with RSNA (change: -2.9**percentage points). In contrast, CheXzero's gap increased dramatically from 14.3% to 48.9%**(change: +34.6 percentage points, 95% CIs non-overlapping, p<0.001). BiomedCLIP showedmoderatedeterioration(36.1
**Table 2. Cross-Dataset Comparison: RSNA vs NIH External Validation**
**Model RSNA Gap (95% CI) NIH Gap (95% CI)**ΔGap**p < 0.05?**
RAD-DINO 25.2% [22.6-27.9] 22.3% [21.0-23.6] -2.9% No
DenseNet-121 35.7% [32.9-38.7] 38.9% [37.7-40.2] +3.2% No
CheXzero 14.3% [11.2-17.5] 48.9% [47.7-50.1] +34.6% Yes***
BiomedCLIP 36.1% [33.5-39.0] 49.5% [48.3-50.7] +13.4% Yes***
**** = 95% CIs non-overlapping (significant difference between datasets). Models sorted by external validation performance.*
![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQHuP1yhqZlqjK42zxNxwoyK1ImUg-_l3KcqG2dZRN9UOWDHAZPsu789Ts16-_BKCqt7nZljtaIGPtE6zRJnjZkF5auqVC-m1Of3Ozyf2cvo8ORMDWNaK4EPezlGfybS08Jru1Rv=w127-h32-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQFXrYs_cXbTWa8KuhUyQppAIhTHDEzkp1tVKZFP6l98pMl7qliYheaTGnB4iFUPrxeuK0FPf8ILd0IJB6q5qSpIR0_dckgPV_Kert1_wj1als6nyBXTJWGxjE3LNXVkCv71Wchsyg=w192-h32-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQEEqMBBaHh0V_sqke26NnwMitnMyHAndUcKGXXg5keNWhue08aKKz5x48pgLeS5H6cfNNOQc76451MOgjdqJhEDmCYmTTbDS7FmRfA7wJVM_MneUmrtsyIT97T_G6TG9k8z64r3UQ=w176-h32-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQHripkeh7L_qPll-Et5xYKDzHQN7uPoJy1gbp2i2DZiDmDcUCNZKarDnMaSbLgLXJtBkzWbIJeIa2F9rgQ2rYwRmn_AC0GV6M1X0zDGw-pRYcUb4kFcSlCMQXaDf3RLTtFQTqyceg=w75-h32-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQHOVtP70SLHDguhH-XOEf4_Yg_LfSvS6kW70xh0fmhjDUDUY5mfxhvjpr3WoPcdzpMYM8l2ZfRUrGnB2s38XdVcJPQBzaJaEr23eT_ihI8pYwiLQConel_E3z5TiIm_0jlHMSZZ=w89-h32-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQG1t8G_pLeO6UQAdUVeffTYjyrs23tPiCMDuDHoITEvIkOUMAxEfqjHzzJaxTSp-G2UYAbVcGQ8qJfZxs0aW7fA6oAecXOCWXDhlCYJdBOfRcNlDz42t141uLB_YZhW2XAu-5qSlQ=w127-h32-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQGWq07nwTqKCrTsaK3Gx6659V_OBTeZDbAJKdbhn_IcVl2vpTqzqZ9XE9Gk8Kv61A_cRU4BwnbAENh0KOs7LKO2g2lQObTWXvCQrCChhFO-kxiMxfmj6k8yCbYWqJcYQ1PeyqV9uw=w192-h32-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQGTReAlF92b4gTDCQhyx-hVqan2ZyboBxJddYkmJ9AvMxDJVxX-AVOdzdBiO1vQZWAuF6pBIPb9ZAsT2uruCp4DE8Kt6nvGB2HoIfA65xjl1k-cQ-CVBBknOtUuH5w3fPE5RpEALA=w176-h32-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQGf2tMC-HUnpQoBAUXma_id41nueSjqXoIUa9aQ0Ossb5se86AgoScQrmCTRgYBYfCKjDshtazVtDGZ9x90BlWsJrq2JPydAkU3kLyhatRWYY9Y32Kxe6Xvtd1X5udkcnbw5qd5gg=w75-h32-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQFeWSDosOdKL_BVZ3kQBHpbrtTTiVXmgaa4HU4a95Fv7lzf2bMXUFTNBdHjQwxzy2HAWqZHpNkI6DCJBIVwfovqg8gwxE5twdit27xST2aCKk3zaxpowEUxm949Smo4rvhy7gFOuQ=w89-h32-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQGPWG57ETyFe2VplSgOcSq9mTyd-LT4KxUiz-4itwJM__lljSaflZq0jI6GWPGV02iVxXvuZe0a7jNurK6p1LgtQ-aK0HzLB_s3vrLzjby0pErSblIRhpJwcSGWxD4ARaBMclbONQ=w127-h32-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQEl_dZRfiuz52veKS_hqvZENcO9QYBPkpj8QbZNXGeM5jkq6WpOtclBTaD4Nbtar3JJcnp22lL5zRv8SK1WO9edEQx0_UGRRNjbkcB8Paqnux4ipR_leZ_IbB3aicgBwYKGcF7Hjw=w192-h32-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQGPrJuQCvSO3L-Xz1PNWEIlN7dt6zb4jfNLK7pO6A64QHzfvr-k0rn9yh2k8LCYdXWbFZVrr61uGmKsViPUt59i-VV1yE_UGRif3l4jGlJzJLAFqfeZGq_-0iPaC0jOYQOQFmbxaQ=w176-h32-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQGMEt_NZH1wd4ngNCwcbjRTAl7A3V9MTCUSZjDnayXeQnsH_K9aUAu4NNcBmJEsJQ3mJJRdNOVEv9Bm3Yy9qeoP7yDu3XOJVo68J7fz75FEMbGWLEA6l4QRqsCZznTRgBPyLMpMYg=w75-h32-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQFT6q8xJ9NTEpZeKamqOgg2RrtkGH52_loAFnSn-hdS4WoKZ1XT3qGxobk9No9awPr_P5-OlpQ88F4NXD4KfBIK1jEqHuTU8mIvhnP8XlNXVrPfeRVhwMna54al3rpmtraG1H4GlQ=w89-h32-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQEHgX7f506y5-AIK6Iydh4wXqlwmxZ0K-PFBKorOmMH6LcWG0F7CDDJp-GOxXOo7WM_qZmxKO8FNUsi9wK4lnRps5ws_XVPsxSFO7rrsa1wCNPMoMyk6CRczn2JuPonIVaDAPWe2Q=w127-h32-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQGG06TnjHUw1uqjXrj5hMloTquk5LYndXZpw60tLP9if903haKyt6nQb3qvmbuWHFu0AM5JXgPx13bmqtD6wDxlHme3AHepYxejZ54oh7a5OWsC9ushFaRK9V9_3fGDNh2Wsj97Og=w192-h32-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQHK3FtNxzTRqwlJ6LyODM62bm3yknBWdP98oEfqsZbKb05cZ3iEuxp4rqqY8qkLYY4-gkLm7sfiYnkZQ59QSWp-N2SN_1Ep9l0iUPpGJJ0xgH4cS0x2d5ClJcwXdgY6vR5jCMmhOw=w176-h32-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQHMzpx4nvg6_xykf1Q_0cWkwMkUmqqO9zX2Fgm2nRrdi9GYp0INHIUmTGjId3DATOYBi_jXgyFoDwETCVt1xcb5WMt7JVjALBp2uEgmxXGBes5NKYX2nGyz1dtTT79RCLRpjcPW=w75-h32-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQGhnxBs7wt1kr76uwZOjnyPA5_1HDVXGvJoArO80_Rc8rdS6S5UCFirQNrURfHR9QE9ttMhBKQFyKYzsSFwVGeKHhBrFUZyFWvFFuDPqHdj_IUfyjt_41JVJYVojjmoSlgoKLM9Rw=w89-h32-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQGCv37LunpfmNrQfGxnCOTdQTaoA7MjMDmgSUtSxCvkpyUURoboVYiYOm_I6LoT27kVFXQrI5GNXGPbYxkWzDTxqYjG6Dc0UiCdWYYHwXAI4zKeFO8w9qds9EbdfhLnti-eCtGMJQ=w127-h32-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQFaCJ-ODEqb7sx4TtjMc69-_TtNXjtYky6XzbhZukq985lN-o-V5__21AC0-u5_NcbwaPAJ2KH-JkbRveJdunpTaDXaurz6H-w5hkWOIbcsxZrx6IOYwysG13oqx3FOTUnE0rJX=w192-h32-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQGl6pFOEBHPoRMGoNLmSuKSi-Uf0lnJEnSNNYTnpdiM_Ogx5-5CWrdXReNur5VmFasuvuN1REGpzA_RsMohGY7AvSMQ9ANPGmpjGuy4K0yf0qCQ_7NcVnftx7jGxBWnSMbIRGfJ=w176-h32-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQFNOsoRUyBRoidtAT4zIzkcmXo3mi4YgCGeHKEM1No8aZU3_WKd3iZQcxusxSh7JJZIxfFY3zK6fjyI2MJYXb4VAciMOzCT8HTvQVEzb2RwPLmoT5Mbh3t_-MRkiBktIPRV4-XzTw=w75-h32-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQFmrarWk1eexgv7KDYHnRikd4ypcorq_tFSMu3dxPbIOntylrvLeEaPKRC2lJqCPeRMEvt530MzFS3Pai6yLMLp5k9DoVlGgVxvO6d17mRbFyV-CYlMv-Ehb7EfcV7gsUjT4Xq6Rw=w89-h32-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQGPPS2ozObbarhIJjvv2weVgakfrBZr44v-I0MijzsthELlxQOf_80nWEM_Oz6x0hVPkv_H3b_DjHUEsSHlvpf25Ov_aA-Okk7B6xsDixhNHP3zR65z0iPXy1pZq2vqRh8dQs9h7A=w1280-h768-v0?authuser=0)

**Figure 2. Cross-Dataset Comparison: RSNA vs NIH External Validation. (A) View type**sensitivity gap on RSNA (blue) and NIH (orange) datasets for each model. (B) Change in gap between datasets, highlighting CheXzero's dramatic deterioration (+34.6%) and RAD-DINO's stability (-2.9%). CheXzero's domain-specific advantage did not generalize to external data with different labeling conventions.
**Table 3. NIH External Validation: Complete Results**
**Model AUC AP Sens PA Sens Gap (95% CI) ECE AP ECE PA**
RAD-DINO 0.652 73.5% 51.2% 22.3% [21.0-23.6] 0.275 0.280
DenseNet-121 0.680 72.5% 33.6% 38.9% [37.7-40.2] 0.391 0.479
CheXzero 0.664 78.8% 29.9% 48.9% [47.7-50.1] 0.441 0.262
BiomedCLIP 0.639 80.0% 30.5% 49.5% [48.3-50.7] 0.326 0.211
*NIH ChestX-ray14 dataset (n=112,120). Infiltration used as pneumonia proxy. Models sorted by view type gap.*
**Model Agreement Analysis**Analysis of inter-model agreement revealed a concerning finding: on PA view pneumonia cases**in the NIH dataset, 31% were missed by all four models compared to only 6% on AP views**(Figure 3). This systematic blind spot suggests that PA view pneumonia detection represents a fundamental challenge across all architectures, not merely a model-specific limitation. Inter-modelagreement(Cohen′sκ)wasloweronPAviews(κ=0.156−0.719)comparedtoAPviews(κ=0.338−0.635),indicatinggreaterdisagreementinthechallengingPAsubset.
![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQEOCrm0SYTCcXeqEl-3enSfTfoh9zGuPEHu3ayfYIz7AMz_Cb-5mQQ7Nb00KY5DSjgqLc2V2KbhUUpt69QEeEw6dBFHVemPeRej0t4COSFJUFvmp-JvyQ3eCwvkR0zNFsRkN-GmkA=w124-h32-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQG0Zn6vTsjir8cFKJBH04KiKi9VN-EtS4PrpdAVh592SPzFofcB6a8GJLj8azUy6xg8Pz7p28EWoSLhTRsR3-w4h7mfUJhR_tJ7rhOK2_sXv6PXOSwPwPmj-1XigPOIIgwqRMWxLg=w56-h32-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQFLTcvINARmrPS7mX_-mmtbfthfY_RdC-uBTVnb0SAaMurdpGHNANOePntPQ6z5iPIl_hBbin3WpmynuGa_uJByO93EbqRusrftXPqaY9nA1vKdhg6mK2eDjoKVelzy6_R9byRADg=w80-h32-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQErYTRbM56Em2BmfGA5o5JfC48qFf0QVHVE5N9VI2KjmFbNhtyZY_M8JNOMc76R2UBKH-7MuCe10FVcGMYGhOSI8roFswnDrfrocIvfeLORjX5fxm1C7unzyjBtFaf_3AVMQr6P2w=w80-h32-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQGGvip5TTHWKZ8DMCbdkXnUtylfB5jd2cGN8PJ2x3oYOUcxqrovvg4ADNqjoJFzZ7cCvFz_cP40HsDtJA-Z9Ym5ODISJSvzOPwGxVZ7Fy8JyZ1SeLIaSkMyohbo0IBQsdGozEwm=w153-h32-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQF9gZQT0lbPGIVuTZJXElocymloNYKcXPa9KyLInUvNSFHpwFIAgY5PK9uv0Emef3MeYWddkS90DBcGftvaa0yMzG9QMRxpAV1r9hqDkL6X7tgnWh4Ga9U4cQyV_lMIL0orkKLu=w83-h32-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQHFbJub_19JQoWdiKuiUKchNY6tfItTN7cAnBC5Rtx-ITj8ZdeIRWLdoECIPnWKfYrPG6TJdmFCSkhfDzPpKfCFHBMBL8usgzraJWmWn8tFEU17UKQEVsb6LUVaeQEJuxGNH7juqA=w83-h32-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQG-i_XyBKLAeX2p8G_fPIPbQ2pEmlwt30NDCdFrrkAKQ_mJP76oW1hhb0S6ygywlZapS_t7gOJlA_LNnoxacxYGIx4-PyZ06IwI7Ycg_NegG7Vwnabr4EttwKBMqmoSNs2T1r5huQ=w124-h32-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQHf6mFygArA97nU1aKhV40m1I2FwfjddVi58Z0RepkIg9K3uR8883ktTKgWtMInrZcEugk1uD1D7ed3s9rM3UWVazUi7C1M_VpRwrkVZIVCzE6psv8SI80YIzRvfj-uMfPK7GVysQ=w56-h32-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQHr7Vq2EJmRTCL2zXJt3tj4ytvoy3OtCR8e5f-c3tx_hMgSEQocrQrzKomYcpJjAppODj6l9O-hzvtBkLsMWIOwdaALM4NlyTylAjcTU2PSd-gQt-ddavkJ0RGIIxiHExmQ01f3YQ=w80-h32-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQGa5ORebsTkodvlZj4ZJPiQ89DtjQHSOAf2GEy3QoxDdkfshCxSqcqhPQmP6hj9DeI0R4DjRhpQ5coBNZuZhYKekwOoktHR2ULkhXZ9rf_9vV1fueCRwDLtbY6lknB43ZGj0vOK4A=w80-h32-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQE5GGCRLxzqpzmKxxuTNRj8WAyFhFL8weVq90hlsWuVfe2Ue6fvttCeqQvkQIZpeENfbGmjOGT1_VsV3Q8pGbrspFemSz5tlynzs-4_8iT4Y4X4B7XG1jSMmfOaHHyf2AOxcaqa=w153-h32-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQEwLpBAE8s7yVNc4i2H1pAOWFEfsDi7JAMg-brYiGvBjhKUdtHQ_4EFPwbzZ6dUkl3mFl2hHsSY9AuRD4krK3CnTA0dqIjRwC2TlDgwMVvuWEX4EIlUrTTx57gkZ78TPo0LQR6mvA=w83-h32-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQHOG141BeIHFzEt6tlJn2bO_zDhVpUv9ZmqT_7EL8tCgu9wqXVnMIp2GdFBXi-pyX6GNKK_G9_ewPfxQgeOp3jzODpeupsTbYv0ZHF-SsaJjMIPa7rPlFxC7AqMLYu_Ys9LeANbMw=w83-h32-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQEqoEnx6l_lBhorZg6qD9D6l2G64OgN6nBfPf4uZyEons9M6Hxpdve4JOhT4cyNJ5Pwu5t7kmB-zfx8_x_3iaaf5A6QO-kJ2JQ0czBBIwNZUbMzfrFlXzrAhzgUNWsrCjyRhmHSLw=w124-h32-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQGmf65a-Y7fTnbVSSB-i30mibzoiysdQveO80gcTPx66P0vtKxFL3X9q1bi33aCiQNW_67CB2VoZhE3UKPH4JzpERa1w2kzrdUz0_5p8evyb9VkIWFf6b40Kpk9VpUVB5OkSbnxqQ=w56-h32-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQFDbEntQMe_Kk2iVy58Y77nNBRlYqPrtZFn3A7v6vMMh80rYDc7PkooHQNeOh1IN0AqCc2XEwUaiMl9Et7yR_ZLN0BxOVwfl9suaJh0jEV8oOmrb09Zl_oDNzX4Zjc6eCa_nOnX=w80-h32-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQHkH7FXj1R-92G3PiFr6GY8uE0jkrP6-k0S2hs6xOmbC6fR7JcHG2U7D5fiLZb_GYX4Eng60G53Zvw1AKj82y5JWVIm2y7DI9lZ5hsDOxEpS0AmrlxU1I93CiU1Bf3CMg8MP9H8=w80-h32-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQFUGo7RqqGSxk12a9l2mLb3hQGx4D4LOlmpkSbluSrJ2E7EMjdhli0Wlk0DgfOhFFdByRvW0Pgj5IetO3SnwagEJbGnvvDojjqxW5CVEhMXRibo6BFp2oz5Oytxu5r_JRyGUrEXbw=w153-h32-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQFbr1Hx0pe9uzE-W3cr_PDzxWD-WiEmgYh1_Qp_zDEJPwjk9uT9mt5FJOL2KnR0V-gAffn1SrA22JNmLWcG2q45aUOZyLTaSkvbDYGQiK4yHdP7Z6zRUQrr-FbxoCZdzFEh1gOn=w83-h32-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQEn0yePF02aSUbrgeTrN1rdfOhQRPojpzP-WvMzs418RH7-mbNmGIwT4bFW2rQXXSTGXgVdXBaFK502NlpFVR6dFuJGArOcEbZCcSsmumMojAHDEkjrfjeu3DWcVEvG_o1fxBaB=w83-h32-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQHH2Hd7EuinrLJXoavinenLkQOigGncw-kBtPAPvPAig3iSQEEo_6VA8NOqK-ki3isWVVeeoERLGzo3PgfEotO4tMjrA_ohJyN4H-WVA2XimdRyNDDrcBOatgSw9esV4JRmR7pz4w=w124-h32-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQF7136QFz3Y5WQ-IaSy_5r_scXnMn7m59mkS9Z2eQ2hOY8n0rpvtrA6Gg-etUF99lJYqFt0ov3ESEiWUNw6ZHvLD1Z5JXOsvm1WnzWFJakEJX_iysBY-D0f7u8-4VaX1IHaasQzuQ=w56-h32-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQFoy52m9l4VTc9iiJa3fJXzwCt3fIJ4Whmzrmj1w-YzAy7rRa9oAV9UJmLL3NLhFwvsQxkVP0aLOlMkeWe3J8XehDNbHoLgh502vrj4WubIb1CiWoi4--92Z4ZJ1yZTY72JKTid7g=w80-h32-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQG7ES0HguCM6SJPTlJuUWNVmDs04zzLUATzqbpy24OnfUnwHzNTQSnJ9v6_aoHLUcFbEu__HXUAcwd7f-YZSKeUfx04LfE5W_nSISpySNwdzwpBVtm-a-l_pc9H5dmK8HzIKhKP0A=w80-h32-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQEvD6XitSn01MRvArXZBfspbB2eN4QLNgfPInPSFokLuhlS4x276MKkXdgi6YknRN1WHCIV-BArSqPf5UqlliKhu18GPt2iC4jYSVFt6LVAbwr51MAhenXki4FvMo6guedz_82qrg=w153-h32-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQGdCgTDKgJAoAzB8Gv6KiJ6fPosOofP7F8XvJ8VvEyrJYX1UJ9hl1OX0vMIKaqje7QTXcKK95PZYO_At_yL8VsIr7ov0KPPCX7ufXzxTxx-gJ1KJQhvTOVopL4cuj-0BaVFxCDTtw=w83-h32-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQECwrr-MLrfZgBH5Sx6ymQN9Dqr7rIigrClAzbS9mtcL9AYXgClaCTcPL103Iu8g163YH-Tr6EIHdZqzV5WZDHsTfJZOKtGSTT1RewRtOkE0bplRALEvuocCv_mwpywRLIgvYyhsg=w83-h32-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQEJsvaKdb3He1sR_zKWcFmrzCpqv9O6v4yDA-zosT9V72btdphehdwh4AqIHf58M01zktZiKctah6bPEfmKW_KUhqHaDfMMiVCYbnk0UoC61zjorIlLjlm8_d8K2t7fVFIwDoDnLw=w124-h32-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQEQRbAJXQ7xAtmnuEOL_bgWPtP5hUsZk3Sevf2v8Lb54dc7UaMAPs79L_XUIhWryefgX3mvrEfs4erBzcD9xUhPf6qsbmaZfng2QC1Y09XX7CG8TrKK9vXwMdmyyGJxO_w_qsviLA=w56-h32-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQFCT42nofe4aHni7svRUe_8O_YM3f0iQep0PyFG1ffhQaFm1AqcQ3iGoS8Pn6NL4gbhPKm54Shqd1OmytbahjKwhLURQnuPWX4u6tmkPNx-E-pQnBYWnPHklLrTqtjceudjv5Q_5w=w80-h32-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQGr7R5p33ft9y8DCm_iIeRdh4hG0lYL50_3PANFiu0JKPcjlAtGd6ysv1DFIiPfQ-JvAgySU5hWdmw72h6h5-Ar1hxzVniztur4cBf1ypa8qEBt6lNtOI7jutQ37qwCmXAiljWWuQ=w80-h32-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQE4Te0jYgTuvMQ9HvTfZFr4j682Z3D8zeRgS75jAZTN0efN0fPFAe-qrFqglLVzGV4aYXEANNhipu5jhyCYOQzhMTpoAjHu0WrwMSo16v0GTSDxlDeEoWCyEngGrZ3cb9afZmk9=w153-h32-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQF7a_2Q8ZQJEdXhZ0gp03N628sh4JEIYax05qaahrbh8hdQeDOutZEF-TQlhUhA3xLzbero3Vn4a1LwDemf-2m9ImD-y4BPtAO75kJWka41ucUcf_kGd_TaNTdN47tQ55ygtScC=w83-h32-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQGBykYs3vK5IOllxq_JNamQRqiGilvc7IopeIWMaN9BMZ4Tk2tsKyNvRp0kZio7CA-XrJKetqvbILJ1nTqDYFtCw4qbIoAqv0r_MJkliIFBtltLTVAtSi0W9P1KLGel4R_bwYNrYA=w83-h32-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQEjOH5WQRhtkV_doie56YcZyql1PClm0HRLoa2T-sd3taZbNwxsHgAN7gQVpymhC13CNc-NqUg1qZQQx1bmuuNPfrnOiE0jZq3pMB3St3ujvHElKhTKcGyd3fbtSoTHIxNduTwu6w=w1280-h768-v0?authuser=0)

**Figure 3. Inter-Model Agreement by View Type (NIH Dataset). (A) Positive cases: On PA views,**31% of pneumonia cases were missed by all four models compared to only 6% on AP views, indicating a systematic blind spot. (B) Negative cases: Higher specificity on PA views (45% all correct) compared to AP views (27% all correct).
**Alternative Label Definitions**To assess whether findings were specific to the "Infiltration" label used as a pneumonia proxy, we evaluated RAD-DINO across six pneumonia-related label definitions (Figure 4). The view type gap persisted across all definitions: Infiltration (22.3%), Consolidation (17.3%), explicit Pneumonia (24.5%), and various combinations (21.3-22.4%). This demonstrates that the view type bias is not an artifact of label choice but a fundamental challenge.
![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQGhPKBNk6HHxOx5mTOYqpFx7tnPVyUmvjj-6Qn1gtIqerdURZhl8KPMryemN8cIRJE7FzB075G1La9XZ1h1ddWLV76ORc49DiikygJxV84n9p8E66Wa1Th1kPENvUVtyE1q49vL=w1210-h726-v0?authuser=0)

**Figure 4. Alternative Label Definitions (RAD-DINO on NIH). Sensitivity by view type across six**pneumonia-related label definitions in NIH ChestX-ray14. The view type gap (17-25%) persists regardless of label choice, demonstrating this is a fundamental challenge rather than a labeling artifact. Sample sizes shown for each definition.
**Variance Decomposition**Variance decomposition analysis confirmed that view type dominated performance variation across all models on both datasets (Table 4, Figure 5). On RSNA, view type explained 76-100% of variance. On NIH, view type explained 61-88% of variance. In contrast, age explained only 0-38% of variance, and sex contributed less than 4% across all models. These findings are consistent across datasets and model architectures.
**Table 4. Variance Decomposition: Technical vs Demographic Factors**
**Model View Type (%) Age (%) Sex (%)**
**RSNA Dataset**DenseNet-121 75.6 21.2 3.2
BiomedCLIP 79.6 19.7 0.7
RAD-DINO 100.0 0.0 0.0
**NIH Dataset**DenseNet-121 72.0 24.8 3.2
BiomedCLIP 80.2 19.7 0.1
RAD-DINO 61.2 37.8 1.0
CheXzero 87.7 9.8 2.5
![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQHTMdYGTfCCXWUmN0YHa98VR3le2jRbnsce4P-Zv6ebhY1iOHI-kpqeaGllw_qCHek0OvFJjYLvjCoGYiionPkAbf1SNOxJ7xjuGWO15y3neLbvQvEVxKlSbcXcZ1Xwfz9ILpBi=w194-h32-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQFb41tbNb9I6OgNKdU0RLUeQ1XdD1-xavZMyv9-j0hOud2eIqA9iNbn1uaR9WvPKAB_ar7mXMUlWbClZ0VRPR62TmY1LI0PyUyd2rS_kcYX3oGvvTPfzbyagYKKzBRBoRm4orYy=w215-h32-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQHHvE203WJAI4pquGjw_U_ZgFozHEuPozC7RY4HBdQi9_yB0VmfVBVcB8BcDl0ZC704iGbhtNVOD2maQHpmBR9sdEDL4dNxMw2_q-4ST8Zm3Z4w-jW7g0ac1-Mqe6FcsAljzcSRNw=w128-h32-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQFYwg-exZjfI-J-H-4Vfg1UYFnbkfBwxCQIWG5kBS9osSp5DsBGaGNaSMBgzMwgZR7Fm_qUWfRdW5IEV2fWMErNrHK8fIRQU2dPPeLoRKe-bby5-RZGf7GUo8tE3-X4GblqIx_Q_A=w123-h32-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQHZkmuUHKYH1j_8WMCaF0kyU-q3wUlJFy4JjD8S9ZMT0biGrxiD_LX_hUbf6F5K0p3TRlZPuqGS6vna_xQEMQ3VxIdCxy1hkKBoLgyWgOrY17f9mc2xAcLMwmWyYEYUZXVh9VUh7w=w194-h32-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQFAIrlGIozVxKolUZte5V5PaHiZOBxkujQ4pjc6p_BMu9VpbnZcVPgd1fNGJ14ULjvKAUBt2dq3dCmiPHg0YeW2EUYiQ1br9Rw6C_xM4ow6WVNkHlOQrfNyHiGOxPS09DDIFQGW=w215-h32-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQG_o4JOAemj--CvdoCqNmCo6FlJmZESw0Ud1QpIZPq8EB_248LJl8G66r__SF5wJcj8whdS8W2wdhydEvC2xVRIGZgzDMqT1gvNZQ6T05Ag2PCAPmdEh5ilVzY-9nTi8SE2W6RyhA=w128-h32-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQHgk47J9yATzOkCzo_A5ALsbe5sBaRNwlV6fnba85Gl2vl-vm7wjrWSy8OOSC9_fshLY1B2WImevpZwTKgQ-yKNX_fG7cp7qMdboUxm5YecE7e2P390mIKcKKDql5v_0Mb864xO9Q=w123-h32-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQE0PrwGPaFi0Naoj40jkYPBdtMqBV2RVdyh4h0H0KHT-kGZAC3-W4kZszfyzTH5w0_UNtqGcgZM-2Y8GNQ0cXi6mfsIcCtkbIUNE7AuAITq_v2Qoqb2DKdh9UTT_7QacCOHUHQ9=w194-h32-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQG4Cqr0SSPhh57fulalfcjDk_wMfD8VP1AIGvMwbB4ViCc1ARe3e-WH0bPWppRzEUuLkA9O2CGTejeQF1yX8lTfwjlCC-la0sEXEPDwxbNJw42mS4MFm85nAkKbAMtr4Dk33JO0WA=w215-h32-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQHHnhTJkUXjmxYm1cGdXC6mxA2Ypkhgcn8nhch_6F_CreYAWqAe9FdoG4F__Njo_3gPO4MjP9ORsfPUMaGF4ZD9QbJ0V5r73GXX6dvBtNpGgPuKohtBPT-UwSW2kVHLdIb3vRHfXQ=w128-h32-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQGP6h0tUlllxyBm-vpS5WZfJjHT1C_tEYxXEX7LMbJdT7fn_x9tIYlVxW_XAzCoxTIj0HZbybgThaxxdk06CAIwCZZF_VXEMetGpcN_QUW6Ix7UPeoavy1iYR2zGvWK7xLLZ2Gdcw=w123-h32-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQGyAPCmZ7mSnvgweGfTeulDfQSJc62omr0m5I-xvYV41BWb_-xY5AsIrzxXm1nZ2LkyBbpE-fFbC4AF09b_jx1Qky1hMgLpUlb6PnQbmhLXqVoWNJqv5RynRluEK5URvnjLtvmbwg=w194-h32-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQHAx5b9VhVRS5rttA_2l1jxd1JwH_Dai54zNWPXlN157noFVql2QPznu2jp20GfR_CXWu_QsfzjYXBOQD7Gd-D_jJSRRyk-Qz_iW_Fa2IK-Xnnb0z6AQypxngAY0ZHhGozmS2WjKQ=w215-h32-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQH1CtGOdqHQkS4L_f43BqaIF1gc2lrvgZuWbbBC1v9Yjw3dz5xARuwqssoUvv4Jhkb8jdbmflGhATiPM31W_SOW_jh_oemvs4sbqjYa8pyY0O4Ema_84jF8EnwM7pBBHddfEGAYdQ=w128-h32-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQEc7VUN7fkSzzmKELQwU5baEU_IKeF1wEIK4hgd7vv-F9pWCXhh3Fs_TbIOH_BdQtjsFKXuFqdTSHFnZVGgkynCMQtnSTnh2LtbL6jhS7gfv8CB8BjoazSEEeUOMPIDXZkQbrWsVQ=w123-h32-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQHz5VM5JzSnVKtpcp3tSCMffYWvxt8RlQVHqhoIVT5cgZL5Yvhr4BYNUnTZq3-6qONR5THr4_qIVGqwh0QZucXp5Y8566XQM30jwd-g8I1Lb23R9_FPxdCqS6liUUw4YMJyWdWyfg=w194-h32-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQEspsyv64-EiyqrJgTo1iZzaeUfYEizM2RLobb9IxZ8jbozjqHdX2yo2Unjs3m0F4rwoNZ4qAUAfF-Le_o5kWR1JPZP8ti2QBIWgnYD_KuqCujd_qh19mwkIPYrPcezPYS-FBls=w215-h32-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQFdzrodQh4fkpj9i03eKkQdSPyi2eZwSPpPLdH8LoxVAVKlgJ181aGRoL1rKQ-LTa1Qrhwrn2xtgw00pGR5jCRuhyAdbia6KZhXMZ_GhcDZwWS0dsBrPCBZMHTD1fslzT1pOgs_7A=w128-h32-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQGxbH0gs7b7Gw_UXc2aRaOi6cCqHVA4hybkX3c8EvzAh06ndIaJC4xQ8tz3i2HUPoUJcRe9aA-Ad80-bICwf-3-IcflEYts1kewACgnEoEhFngccoTHMv95GcsSb01X6MHr8Kukqw=w123-h32-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQGCGOq-3wkEYCBYWs1N9MyW_Vum-J99MLgjDl2olChIC-yRMw234E7tCnedAFWtdf7aOrOX6S2Rrs7YPXZjRBLGW2IY9rtd8A1tUvluIpqnyV_dMu2wLKxTceEDwOrwx3CYkW3-Zw=w194-h32-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQHLErPdb4o6482aXGyjcpfTHMxfkHXmF40ZiGngo2dbqAcJVtzhbKqKzk6JrUj13rPO4kDaaFwA1EcB4uD_rlJMeGkTGlmD7FNognmbVAVzIL_KiRLniyPgI5G-EfgzEE3UWBgyPw=w215-h32-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQHcb_kvB1FI7BYpwn41FNMXhGn52wPK4v7RCmoHIxtZ2le0zVdfPdnk4KswpBmUZYc023KgKNIK-YpeN4TmMZAM9_TQhaLw3rAkJ2hCSPArxLZs6iYmch5WXxHXjKseLGBNyXQ9uQ=w128-h32-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQEfSxKYgNajTJVDmR64c-iGg-_OT_5-_NvYfeHgX05YuL4RQShEvtGkl2kyt3Wu01SjHAy2tsFKbj6WC_B2XsjVV8HiytvO4fr7X0zSn7zGUCp0O32r8xEkFDWCPBkXa_nucBUQTw=w123-h32-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQHgVZbC-QoqFs1HYtmBYcJPNRqcf1Tk6tcZEVz8GQvFvtbKwvYp7CCISxRuY64ll3cLDjHTOGJJRkK4z7Sq9Tc6Aq8l6iqPRi7VyUzSUdRpFrvCtwbelD_JrMuyUGmTCbO_2_MDXg=w194-h32-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQEwUTHKkGYaKPYls4054zqk5xd654JnbodH6I9kcykxwLsZ_p9R2sGL4doutVtGo9JqOcPAoiqDQyyzFndmvWqY24vdGywEHNyx9bnRU1x-otpfSrQrFTUSR-TOFxYeSmde9R4daQ=w215-h32-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQECDNwZ7O-jk5jIIS4RQaIodzOcOj-HBb2qmrjsW6r_V-QvmINRbxpgisq_Ss1QBhYtmObdasCz_g22UjWSHbRj7Egz4rZO2NuMoihqS7XcYNf0FQnD3qup9rwwGSELk7v9ZY6oRQ=w128-h32-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQHr4X2Ci6lnNutC2cCvR85oazUjSpCU7yPOCWmFrKoIvXs0eTbWxif815ZCYjbIe_xoZB-PDKSz2emsufW0I7GCJz1vipWwjux3kza-_-4gAv_H8y405dBZ4EtZPOq2REgN6QgC=w123-h32-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQGML1AnXGLFBAdB2hhKxdfAONTP_faE9TMms8wsk46lt2evgZMhEKnuF7oLYSDeYYgTnbrOxT9tORfpLAp47L-a3L_gOZTS3SrX2Gx_HaeDHungN9Fx7MZeeUpZ9s8URcBFbHjp=w194-h32-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQG7qFN5fEGfOreGy8tZ5KkKakgDz7f0Dw2y-e7TBqGt0dNzdhSTF644hYgm2DTD6jH3VX9rpJRDyLAENwA048yeJVwr9fc7UA-4vo1WAbYoq-FJ-rTCE2vTe1P8mg08efr6K9pT=w215-h32-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQE-0KhMkV75Wyve2wlwN8cbF8S2B9BpgOglA4w3nfSO0GPGAtnZdbBL_wIoEM191dllg6ipOVNkZEzLpvdi_87P3EADSO_MkroP0WwCnbJJSwqSzfuM_YMnVBvrcM2ZZG_VDgHtNw=w128-h32-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQGTl1_4Hvv_yDw4edPaybagXUcKIV3eUrzHbSzrbhX-cV7qt0Odot1XjDBd0JKr49IZqiPjC7PjzBZWbNtwIqCtwUsEOMAmgIU0siIADh9iTIE1ZuB-lY6RyNA3e3mmBCl6mN4ErA=w123-h32-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQEJpANzTk8ISVPUOEaG-Ri_qBxSZWmRQoPlhrOkgvCQaNzZT8lzaZkKPmp-Q7mygsw78iA3hxSXFdY-gt-7vEVvgCezDLE5Cn-J-cw-GTvm5cTWFiVIzp0FtYq3RXkkBMJWzVYGgA=w1209-h726-v0?authuser=0)

*Values represent percentage of total sensitivity variance explained by each factor.*
**Figure 5. Variance Decomposition: Technical vs Demographic Factors. View type (blue) explains**76-100% of sensitivity variance on RSNA and 61-88% on NIH, while age (orange) contributes 0-38% and sex (green) less than 4%. This dominance of technical over demographic factors is consistent across architectures and datasets.
**Calibration Analysis**Model calibration varied substantially across architectures and view types (Figure 6). RAD-DINO demonstrated excellent calibration stability across view types (ECE difference: <0.01 on RSNA, 0.005 on NIH). In contrast, DenseNet-121 showed marked differential calibration, with substantially worse ECE on PA views (0.428 on RSNA, 0.479 on NIH) compared to AP views (0.218, 0.391). CheXzero and BiomedCLIP showed paradoxically better calibration on PA views than AP views on NIH data; this occurs because when models consistently output low probabilities for PA pneumonia cases, these probabilities may statistically align with the observed frequency of the majority class (negatives), yielding low ECE despite failing to assign sufficiently high probabilities to positive cases to cross decision thresholds.
![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQFMFZ3mv_ad6jQQq-mYUptCVwxmpTD1K8Z_FdCyncFgsnTvPnbG5eP6B2IrcsY-f_J2Fst9Il-7l5V_JbFgs__AgfTELKzL_tHKmyXbnnQ6miaZfE7yLc5u5B0aruqIqs9QnmIJtg=w1280-h768-v0?authuser=0)

**Figure 6. Calibration Curves by View Type Across Models. Reliability diagrams showing**predicted probability (x-axis) versus observed frequency (y-axis) for AP views (top row) and PA views (bottom row). Dashed diagonal represents perfect calibration. RAD-DINO achieves near-perfect calibration on RSNA (ECE<0.01), while other models show substantial miscalibration.
**Clinical Impact Estimation**To contextualize these findings, we estimated the clinical impact of view type bias under a hypothetical scenario of 10,000 pneumonia patients with equal AP/PA distribution (Table 5). On RSNA data, BiomedCLIP would result in 1,805 excess missed diagnoses on PA views compared to a hypothetical model with equal sensitivity. On NIH data with its larger view type gaps, the clinical impact was even more pronounced, with BiomedCLIP resulting in 2,475 excess missed diagnoses on PA views.
**Table 5. Estimated Clinical Impact per 10,000 Pneumonia Patients**
**Model PA Detected PA Missed Excess PA Missed OR**
**RSNA Dataset**CheXzero 3,770 1,230 715 2.84
RAD-DINO 3,285 1,715 1,260 5.21
DenseNet-121 2,245 2,755 1,785 5.10
BiomedCLIP 2,710 2,290 1,805 7.87
**NIH Dataset**RAD-DINO 2,560 2,440 1,115 2.65
![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQEyIooOkrbr0MUgpOcga78MKSovJzLfW0kEK79lzFBu8S6_ZvwJbVLCYOXp77q-SyKIx61z3E0Z4p3oYPw17A1xNoY9OyAfZw_eNSXlB-dBy3_39vgzD8lBu1x4G1dLTTGtwCuIHQ=w149-h32-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQGRDSPInhlMTVFbp7zl7Ztan6SqaS2E68nkNX6v-tB90lPoLHxwS-90FLnpjkYkUbQr2saig4cyb9VdZErScUQeKz6aUL6XK_kaLShZTjkRJt_5EDgyoJ-QoPDn_ZdI1j5AxDjFAg=w138-h32-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQGRTbW2rUYGHDyWzWfB3DDdCCiepCEkDGMjv3brXIageuExuYsBK2OWaoUfr-FYh6rKygAnw_UubKin59eyXM53xVgiwO4VWj1c5GYEVY2Q_RPoeCYszzCnQIyIwLlGbiMJx3KqBw=w122-h32-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQHACTpp-TIc3gl1L-g2V_woSFWIlhNG_FL9YJAmIeXEms6U5vUt2HEPtMT-NkVr_l9C1dv-3JnZCimCTF0hI07XQE6I2W8_KFL-5bCJlPK-_YYUhc9RUKeEYpCJkirU-kxUG6y6=w193-h32-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQECucV7cgRVwvHUTxucsUIG0TE5iOjVqwLNrYl4zJO_eUldF4Jfq2HbKqpICXaQ3ru3_PpcsBqt-5flUuozWAuLmhMvousxQg7CBVY63xHbDl03tcS_xBPavRalEKLWeb3iTvWZqQ=w56-h32-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQEuhPuvDr_BiBjw-yZ3vjrGBDTxrGiiWIf3MyfvQThv8WEXZs2Z6stE-L8m37IAQaDw6qu3tkO6fH7L7gKhSVpDR1vsg4tohSz3IfpRZEAZv1K_pbsfiAbqIlr3y-fg_PlB04_gkQ=w149-h32-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQGJT8dcm-zYRAfvpwTAA_Anai15XGVYT7xCxIvS9KAaqK9ppm0t_GwuSYc_-RvN7nnCtcn3qBGaoipCimMMIMqpqkj8z3Rj5GSahU4jglcvv1ocLePNn-x6AHbO6Xwkc8C6IJCJsA=w138-h32-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQG3LLgDih_4obkdpqqFBRhtpy1vvfPc393f-2kzb-Y1ani-a3DoetUo2W1YeFf8idLBluY5ojK_A8hsAwBMGXmBnG5UJDePY_FwQx5Dg8maiNEzZGSnUYXdaiaj_IjmUB8PoPtThw=w122-h32-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQG3WIwAnYt17mALb2-JJu1p91ubH0QsQsM3eW-YgA60Yq5nTeNj9lQ0f1WzeBSMzBSZqnj8V-gVHQaf7UlLsHXf8uZ0ec7-Wk8Vsw_bzUvQtB9_2GyAa13iCzVerX8h2IdQHCh98w=w193-h32-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQEWeY9miiJcTLt43fv1jXECA2hgXr4Oc7n8KmrOSZIh78f__2Bnypt8dmDglkd543XpssSfn3wkLHfM_S4cUc8g2qGXBaIUuEfMm909b5TCXlc4rlpjjN7VWDH6pb9_SXDp5CMwyA=w56-h32-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQEvcLVs9uhfo19Hx__gQSVClU3wZTT7bN7uO6_QWGIhyzqL9T9SyTqkZYLGWUy4QdSq802XmU1wptcfQb4UrNfIAS3gbfYwfDToS-fQQWUoef3zUHDct3lqWGwsSdR35tUDNI41QQ=w149-h32-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQFF5Kw-LrBz7aO7usyJFrp3lSYZYeDpZImYgZ6IDlxFtvYRY0N84oY-Pbwp0_oyIxH6tvvXGNlyHhZUKEfuzPDyiZuED70nivCNZq-NsrPNtJAw60Z2rdcd6Qdlcu4qEIzdzD6B=w138-h32-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQHf-wYYmcyaH27HJNNownST0-0glIEvRqdxKCpZYv0WZTE-aJiGmSQGH_5QQduLtDa7eO7Qi_wJp0xotXpkHLWttbn999Kf4UdVaTyk8ibVcLH-fXOGuDYgtdcdw11Rhaqro6x9=w122-h32-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQFlkyZtOzlJjvDjMfX5UHK0Osl-DLORf8bZ0qKpqtp5LeM6bduvPBj-VblIo4_INZLWx0q1mPhp0-HBpHquWgEqxz0QEJywSpt0wg-Y_UsKTUoueO4h49j8oPq0Gul0aZ-3G02maQ=w193-h32-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQGz7VVUtQBMyssCVhJZb_-_EFQrgu0klJrp6XsaBOHEcypHMD825N6oQc1ZC3m3jKgMUb4UH2VYLEeS4u50cccresgYEagnmIl2dGod0jq37-pK02NA-3i-ohQkStUt3EGGXbvsLA=w56-h32-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQFzodl-g3e-97gQKInawCaZjgts-rbHSMRM7eeL_y9IHFT9CZdS1GNw0UDbmY4XXjW8tgJlfrX1wptoKUKOfCQmEMONWhO4HdYi2_83tbLbMosEZsa13rWh1tmuUz31CeBcHGX6mg=w149-h32-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQEv5uppMsj-QmzjhXRzBQ_sb8NsFzbMrpAqoQVtgEB7p3HiAykMRwVjoO_A_whmwbNO7t38skVuCzkNCuzfZb7REPSkYJUFw2DXniu-m74Rp0pQI7EOmNiiBPgozjPySDJ9FDak-A=w138-h32-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQFOzuPlO1ElSjn4imV3TD4aHOYHyFaNSHVRAipSVi9QPBAnDHN82G04ZQkfYnNQlmhn_fOSZ1TqcomqUElLfk3s982rdCVvP5wEf8cF1qWNg_eZIa9goY_JHNmmwahZeXOhaNQ5Xg=w122-h32-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQHj0SDfvvat_c5h8NNYqW8-ISymjJzkHSWm4iD7c4I8YMA2Si-PnrylYcLJMr4Ci7na6pz-TnrPF6IsHq2y-BVCOvpaDPKzgNSITKct7O-aGos2lCCNyTZiN0mJTVLrhTb2vhKZSw=w193-h32-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQGxHFNCuBKZ0M3WNLyAsVz7k7UBz-37p24cWjeuwiJ0ziN-MaT8tcrQqR50tj3G2SQK2YbD1C_ivvprymCgb7KbPKZs_JI3knMsNwaFTrknG_Z-6JWX9zZqqErR8NwVU-dnYAtK=w56-h32-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQFpTsIvIrd41WX0BBGaZQPjVAUVN1X8SxA2QoHWtRksftPEsmOflIQ4Khl2nwF986p_FfZh_SaDMosbb3pK7St2ETqsuWmvqT04iVlS49bzB3KAUsiIbBBNTA8U2tFp-3Xy-MDv1w=w149-h32-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQEbEr2XM3g870nJ5YccJm60l0VaVBnjC9yTilgp0eXCfauSSG7A9SnjQItKd0jp1_Srhz8meEL6knT0KSjJlrwCgx662MT-8CzNeHS-dwPQBPs5u9zjQwwTS4xaKUu9ouo0iOyt5Q=w138-h32-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQEG6ZOhLzYLtRLeqHRgZXde-I7JzcAS7bbFYu6kT25e3SklXdIlpU8QKPjdn5XWGdWTMw_2-uv6RMhPMBXJg_Fwrvwu8FRnqaBt6cMrVgtrHFzoYX6voogusYHtRJ2k-ixrVtA4Vw=w122-h32-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQGWUjBiT0nnW3uROCidyjTfWcVZFTAeC5BNiGo0kPfw740rRAVXkfheDzn6vWGV8KNmqErwgalRr2l13lLy3mLUePq1d5VSftro-XO8EsFSWWgkp-497W206SSeXnK-Ifi87Kv0YQ=w193-h32-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQGaZO7cEYxK6MkQ_KOzhhFBonYC_HZatGiZ0Se5rgU1hva7gckjRVm1yUU_FDq8qc47sUMoAa-GrJ_yV1pljhyvbSDpv4HLNytCHCZ_sJVP5EbSwXsRyvnGpvUJZZj5kRUIPEkT=w56-h32-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQF21ACKeEs26PiHg0zBZEgvvt0qtMKyMezTXAE_102bwHWCH_FLZj8p8SBcYcH6-ei1Sbb7s5oZPsJ7MvMoLQX_TnuoBWrV2E9BmIscqhRp22Vlfv-wk_e3jbUX74aT3nq_qYSSbw=w149-h32-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQHdbkiotK-F7ajse-Cc86oEXq4HCF0_xTPxREOJW4qOmnKFeP6NKBzq5i6jZwUIZMNkHpluXvoOzVNA5d-MNlUinvAqRHpJEEEj-VYndIt4noO4IDu_69A0KJ3J45TXs_cwTV45Ug=w138-h32-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQEECeJixcKvE8Xbjc9s8jCwI6ef1Eg5m1fkpEi8_TA4m_67B4DD6LaKQIiEYRgj3n-n2no4zb7Z7GHaOrTY9dvprD4BmNum6aHUpeLwww_2ybAjcM_UJUdS6ph3_-NnN_BXBuVI=w122-h32-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQHi3Duu7z83ckBegcZPOx7ddZKkgg8Gxd4IEEes2uidJlYjYFlbspKnrSBdzeHgPMftZitcZKOUEMM-zrN0y7rtsc4AfcU_hHA2XaL-TAsdxTGmb_R7SAp3_YIaotbzIEwlU6DB2w=w193-h32-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQF0MRE8dQjxhF98lgSFHdLT2ROlp1qXMnBbIOTlF-sWtpFondvBAs42O8ffqm6J6zfSve2feX8Y0ybqWWR-xciormL4uRIsyqyFQOx2sQx5OC2f3M_z6ZMrK4tMsSBs_TnoXtlVyw=w56-h32-v0?authuser=0)

DenseNet-121 1,680 3,320 1,945 5.26
CheXzero 1,495 3,505 2,445 8.85
BiomedCLIP 1,525 3,475 2,475 9.29
*Assumes 50% AP / 50% PA distribution. Excess PA Missed = PA Missed - AP Missed. OR = odds ratio for missed diagnosis on PA vs AP view.*
![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQGXyI3Rhn6aHNkjkonL3Rpm-uCwPlYybO_mkaTcDiWqudkegkTqxSwIHXcMOtZ74_jBl4rYEPDh9Aoq5mld3wFu9sPM6_CRCtGr9luX6zOQwwrfPBrVvwzMpOe1KLU0qXdtgv6WWg=w149-h32-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQHM4LcLxk0ZDu2UKk-Y6f-eHQn2wDX_3YGoO-HYGDGTRgYrj3kZ2TOePRn7mB0iazO1gjj3q_3DtOIoHZgHCqZqDiBrAangWNFk2xNShdMeL_iVsTu62AElC075FIT9rAoCkdL21g=w138-h32-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQHka5ahv2x_cRISeN7JarEtbPvuXOe_skXncEzRJKVaxrGuHKTde-u5wMlqYThajcoU6MlWWJxNwfM_zSVeHKMnIhkye-U05Hmbw4h5CChn-yZTG2sKi2aoFwTXslfMV96QVG9lmw=w122-h32-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQFzQQQLl3DYDX9i9ldALZCjN6ylKIsehdO7WUIMzLe27D7VyeyZ6FjmB3giTifD6BdSs5njaeQMeFdgBnl6wqyrOFyzrptgmJ_J3VbhdYu1Qdkwl2eKdWwCB11XvRe1uCjZdGJd5A=w193-h32-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQG1KAoyA_65zFi0Q0HWRWKUqH3KvaM0pbjI76rtB-32TmsYeb1lWmBqx26i1RbdhNDTTHvcst1S3wz-46xeSduh1LkanvBrMM9MekIlcPQYRE21k-VaVGPwjEDxZmg0tkoAp2qppQ=w56-h32-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQHLQNZS9g6rY4zMEKXN1RxhvIqyWOri5EpScCcV7LUFsquPNqmlvOisTzPZaQjTzRgmdzt85JUlHeYkGYov5grGZze3P6ccFSgOQ9bMEFYPwjohkTTe4E9nldihy0VuMgzXev9IHg=w149-h32-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQG_NGqyrIrs6JEpFvltIqMxN1Pzg3bwf1knhbTKlMOU0YJXj8HPGlKYty5WamZP7acTeQLZEceLGpeodCs0oWAJTz-2aFAIiSEh44D8tYDNJof9pf_PrlwWEOqGCUKwtzhRlG196A=w138-h32-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQHpRJWfsSIrWsL_NUCSOka9O440pjoQlCdyFquVIxhXwly7MjuRi_SLnPylOVy4y06ELI7L1FOm4pza1FWuMOMcPxQQ5bhrP609Lb8Ji16440NZkdq7fo9QtglkZRvOFvHxE84fhA=w122-h32-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQHOlOzQ5ZbB95akgP8setv_5rU6iiX4Q4b4VY6mRoeA4Z_czAnFUFE3ObNoBCr-ZhPHO283cwgk6iX2KZbbUkFDkb1JdZ86R_QpCZUCEZi9fna21JBaJISJekOrmZmtEd4WeRSf_A=w193-h32-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQHXt1lp-QPC55yvTEek6augP6jyPINvzf28eKqvDYT6vFfoUPha3NaSH4BoVJ4hydl2NW7FpJ_RsOr8JfzEmE5QtI1saVbD5PyBsfoIR9zgCd8_bCy4Pacsy-O91DAtlVqkN8tLbA=w56-h32-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQEOq_6sf8l_eAlTTkOPjToNyf3THJAwYhhx1Pga8AVPJyNJ2KdYg7ndxldy6n7IahmwKeMvjtXtPvkb1oGlrQ0DMccgoS84fEZwh0oj50Opwh35v5BuAZkWABLH-f86zlKfe1xqig=w149-h32-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQET9vdUQrgjNsg9zfMCm_HBG15hCvKhOTyP_2FjFupwCCNBPSU-S9RuFB2sngf0hjTVonCpMzJ4X0jMuFA1jcXVQVuzP3MuIqPJfPaGEiDBdb3SJpbeYMttjK_KuFmEXynn3r1I=w138-h32-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQG8pAEmBQYEndzrl2RPHDMWb4HmoYjMMgo8L7QcdRYqQF41ej6RBEq27qWqM4625gTK_wLtu6V7JXBxr-Lju2hZOCjMlrfVBtm1K28skniSw6_XpxkDqxcOT5z11oCH65_e1B_ffQ=w122-h32-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQERKca3R5Z-qKxJmgQnVDvYChbUiwB158SfWCyUL6Efza6AvEqT53gGoDQav_6gYVi_EQly0EUB0_SkNOO8GnDtGOb7zcbw57PceRX5na6r5CKa_98PScoaphmbQIWSZsF5tz9wkg=w193-h32-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQEK5iHHEIFbgiN3U3CSKrla2tTYH4wuJj1GJIBWAfTQG5Lq7BrK1xY5QwY0STDCpYYJOJS_PjgdzJimh_C56j6yjqhMdhpqnLxmiKDArId0GWHr6coXhSI2kpdvwxTNI_6woNtySQ=w56-h32-v0?authuser=0)

**Discussion**This study provides the first systematic examination of foundation model robustness to technical acquisition parameters in medical imaging, with external validation demonstrating critical limitations of domain-specific training approaches. Our findings challenge the assumption that foundation models eliminate or reduce technical biases inherent in traditional supervised learning approaches.
**Domain-Specific Training: Advantages and Limitations**Our initial RSNA findings suggested that domain-specific training (CheXzero) provided superior robustness to view type variation, with a 2.5-fold smaller gap compared to general biomedical models. This advantage emerged despite a nearly 40-fold difference in training data volume (CheXzero: 377K vs BiomedCLIP: 15M), suggesting that data specificity outweighs data volume for acquisition parameter robustness. However, external validation on NIH ChestX-ray14**revealed a critical limitation: this advantage does not generalize across datasets with different labeling schemes.**CheXzero's dramatic performance deterioration (+34.6 percentage point gap increase) likely reflects overfitting to MIMIC-CXR-specific labeling conventions. MIMIC-CXR reports use similar annotation practices to RSNA, whereas NIH labels derive from NLP extraction of historical reports with different terminology. Additionally, there is a potential semantic mismatch between CheXzero's text prompts (trained on MIMIC-CXR report language) and NIH's NLP-extracted labels. The prompts optimized for "pneumonia" or "consolidation" may not align well with NIH's "Infiltration" label, which encompasses a broader radiological finding. This suggests that CheXzero learned to exploit dataset-specific correlations rather than fundamental radiological patterns.
**Self-Supervised Learning as the Path to Generalizable Robustness**RAD-DINO emerged as the most generalizable architecture, demonstrating consistent view typegapsacrossbothdatasets(25.2[6]'s self-supervised training paradigm, which learns visual representations without text supervision. By avoiding text-based learning signals, RAD-DINO may learn more fundamental visual features that generalize across labeling schemes. RAD-DINO also demonstrated excellent calibration stability (ECE difference <0.01 between views on RSNA, 0.005 on NIH), suggesting that self-supervised training may be preferable for clinical deployment where probability estimates inform decision-making.
**Prompt Engineering: An Accuracy-Fairness Trade-off**Our prompt engineering analysis for BiomedCLIP (Supplementary Table S3) revealed an inherent accuracy-fairness trade-off that may apply to CheXzero as well. While the "Report Style" prompt reduced BiomedCLIP's view type gap from 35.2% to 16.2%, this came at the cost of substantially reduced AP sensitivity (81.6% vs 90.6% with standard prompts). This demonstrates that while prompts can modulate the gap, they cannot eliminate it without sacrificing overall performance—suggesting the bias is embedded in the model's learned visual representations, not merely in text-image alignment.
**Implications for Foundation Model Development**
These findings challenge assumptions about foundation model development strategies:**1. Domain specificity is not sufficient: Training on domain-specific data improves performance**within that domain but may reduce external generalizability.**2. Text supervision introduces label-dependence: Vision-language models learn correlations**between images and text labels, making them sensitive to labeling conventions.**3. Self-supervised learning may be more robust: By learning from images alone, self-**supervised models avoid text-based shortcuts.**4. External validation is essential: Single-dataset evaluations may overestimate model**robustness, particularly for domain-specific architectures.
**Regulatory and Clinical Implications**Our finding that 31% of PA pneumonia cases were missed by all four models on external data has direct clinical implications. Current FDA guidance emphasizes demographic subgroup analysis [12], but our results suggest that acquisition parameter auditing should be mandatory for chest X-ray AI regulatory submissions. Furthermore, the dramatic performance differences between internal and external validation highlight the need for multi-site evaluation requirements. Models showing excellent performance on their training distribution may fail systematically on data from different institutions or labeling practices.
**Limitations**Several limitations merit consideration. First, NIH labels derive from NLP extraction and may differ in accuracy from expert annotations. However, the consistency of view type effects across multiple label definitions suggests this is not a major confounder. Second, we evaluated a limited set of foundation models; emerging architectures may show different robustness patterns. Third, the lower AUC values on NIH compared to RSNA reflect the different labeling schemes rather than absolute model quality.
**Conclusions**Foundation models do not eliminate technical acquisition parameter biases in chest X-ray AI. While domain-specific training (CheXzero) provided superior robustness on internal validation,**this advantage collapsed on external data. Self-supervised learning (RAD-DINO) demonstrated**the most generalizable robustness, with consistent view type gap stability across datasets withdifferentlabelingschemes(25.2These findings have four key implications: (1) external validation across institutions with different labeling practices is essential for robustness claims; (2) self-supervised training may be preferable to vision-language approaches for generalizable medical imaging AI; (3) acquisition parameter auditing should be incorporated into AI regulatory frameworks alongside demographic**subgroup analysis; and (4) the systematic 31% miss rate on PA pneumonia cases across all models represents a patient safety concern that warrants urgent attention in clinical AI**deployment.
**Data Availability**
The RSNA Pneumonia Detection Challenge dataset is publicly available through Kaggle (https://www.kaggle.com/c/rsna-pneumonia-detection-challenge). The NIH ChestX-ray14 dataset is publicly available from NIH (https://nihcc.app.box.com/v/ChestXray-NIHCC). Analysis code and model predictions is available at https://github.com/hayden-farquhar/FM-robustness.
**Acknowledgments**None.
**Conflicts of Interest**The author declares no competing interests.
**Funding**This research received no specific funding from any funding agency in the public, commercial, or not-for-profit sectors.
**References**1. Rajpurkar P, Irvin J, Zhu K, et al. CheXNet: Radiologist-Level Pneumonia Detection on Chest X-Rays with Deep Learning. arXiv preprint arXiv:1711.05225. 2017. 2. Seyyed-Kalantari L, Zhang H, McDermott MBA, Chen IY, Ghassemi M. Underdiagnosis bias of artificial intelligence algorithms applied to chest radiographs in under-served patient populations. Nat Med. 2021;27(12):2176-2182. 3. Gichoya JW, Banerjee I, Bhimireddy AR, et al. AI recognition of patient race in medical imaging: a modelling study. Lancet Digit Health. 2022;4(6):e406-e414. 4. Zhang S, Xu Y, Usuyama N, et al. A Multimodal Biomedical Foundation Model Trained from Fifteen Million Image-Text Pairs. NEJM AI. 2025. 5. Tiu E, Talius E, Patel P, Langlotz CP, Ng AY, Rajpurkar P. Expert-level detection of pathologies from unannotated chest X-ray images via self-supervised learning. Nat Biomed Eng. 2022;6(12):1399-1406. 6. Perez-Garcia F, Sharma H, Bond-Taylor S, et al. Exploring Scalable Medical Image Encoders Beyond Text Supervision. Nat Mach Intell. 2025. 7. Jin R, Xu Z, Zhong Y, et al. FairMedFM: Fairness Benchmarking for Medical Imaging Foundation Models. Advances in Neural Information Processing Systems (NeurIPS). 2024. 8. Zhang H, Yang Y, Gichoya JW, Katabi D, Ghassemi M. Demographic bias of expert-level vision-language foundation models in medical imaging. Sci Adv. 2024;10(43):eadq0305. 9. Glocker B, Jones C, Roschewitz M, Winzeck S. Risk of Bias in Chest Radiography Deep Learning Foundation Models. Radiol Artif Intell. 2023;5(6):e230060. 10. Shih G, Wu CC, Halabi SS, et al. Augmenting the National Institutes of Health Chest Radiograph Dataset with Expert Annotations of Possible Pneumonia. Radiol Artif Intell. 2019;1(1):e180041. 11. Lotter W. Acquisition parameters influence AI recognition of race in chest x-rays and mitigating these factors reduces underdiagnosis bias [2]. Nat Commun. 2024;15:7465. 12. Chen RJ, Wang JJ, Williamson DFK, et al. Algorithm fairness in artificial intelligence for medicine and healthcare. Nat Biomed Eng. 2023;7(6):719-742. 13. Zech JR, Badgeley MA, Liu M, Costa AB, Titano JJ, Oermann EK. Variable generalization performance of a deep learning model to detect pneumonia in chest radiographs: A cross-sectional study. PLoS Med. 2018;15(11):e1002683. 14. Hosch R, Kroll L, Nensa F, Koitka S. Differentiation Between Anteroposterior and Posteroanterior Chest X-Ray View Position With Convolutional Neural Networks. Rofo. 2021;193(2):168-176. 15. Wang X, Peng Y, Lu L, Lu Z, Bagheri M, Summers RM. ChestX-ray8: Hospital-scale Chest X-ray Database and Benchmarks on Weakly-Supervised Classification and Localization of Common Thorax Diseases. IEEE CVPR. 2017.
16. Cohen JP, Viviano JD, Berber P, et al. TorchXRayVision [16]: A library of chest X-ray datasets and models. Medical Imaging with Deep Learning (MIDL). 2022.