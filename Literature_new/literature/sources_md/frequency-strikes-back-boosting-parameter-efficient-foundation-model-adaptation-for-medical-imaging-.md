
![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQGnF3aekT7ZQTmt44T98aNE0dEMB9DC1NOnzVPaWNeg5TqQyR6ZSzUO49K5gbUOlqwCv8hqXusSYYezS0beywlvjNi6CDi0zrpB64mXRbk3kutlrtDhhSwl59y13AsPJ5chqGkPxw=w1280-h241-v0?authuser=0)

Frequency Strikes Back: Boosting Parameter-Efficient Foundation Model Adaptation
for Medical Imaging
Son T. Ly1 and Hien V. Nguyen1
Department of Electronics and Computer Engineering, University of Houston, USA stly@cougarnet.uh.edu
Abstract. Adapting vision transformer (ViT) foundation models with parameter-efficient fine-tuning (PEFT) has become increasingly popular in medical imaging, enabling efficient adaptation while updating only a small subset of parameters. However, existing PEFT methods process tokens independently, overlooking cross-token dependencies and limiting their ability to capture global contextual information. To address these challenges, we propose FreqFiT, a novel Frequency-based Fine-Tuning module inserted between ViT blocks to enhance model adaptability. FreqFiT is effective and seamlessly integrates with existing PEFT methods to improve their performance. We evaluate FreqFiT across 2D and 3D medical imaging datasets, such as PAPILA, HAM10000, ADNI-1.5T, and COVID-CT-MD. It improves accuracy 9% and AUC 10%, surpassing the original PEFT methods on both MedMAE and DINOv2 backbones. Despite using only≤1.2of full fine-tuning parameters, FreqFiT achieves state-of-the-art medical imaging adaptation efficiently. The source code is available here.
Keywords: Foundation models · PEFTs · FFT
1 Introduction
Deep learning has transformed medical image analysis, but training models from scratch is challenging due to privacy constraints, dataset imbalances, and the high cost of expert annotations [22, 4]. Foundation models (FMs), which leverage large-scale pretraining followed by fine-tuning on domain-specific data, have proven effective across various biomedical imaging modalities like ultrasound, histopathology, and radiology [7, 16, 20, 14].
However, full fine-tuning of FMs requires significant computational resources and large annotated datasets, which are often unavailable in medical domains. To address these limitations, parameter-efficient fine-tuning (PEFT) methods, which update only a fraction of model parameters, have gained attention for their efficiency in domain adaptation tasks with minimal computational cost [6, 8, 3]. PEFT techniques have achieved comparable performance to full fine-tuning, updating less than 1% of parameters, making them ideal for scenarios where full fine-tuning is not feasible due to privacy concerns or limited resources [10, 4].
2 Son T. Ly and Hien V. Nguyen
Despite their efficiency, PEFT methods process tokens independently, ig-noring crucial cross-token dependencies and limiting their ability to capture global context. This limitation weakens their adaptability in medical imaging, where understanding complex relationships across tokens is essential. Addressing these challenges is key to enhancing model robustness and ensuring reliable, generalizable performance across diverse medical scenarios.
To overcome this challenge, we propose FreqFiT, a frequency-based fine-tuning module that enhances adaptability while remaining computationally efficient. Integrated between ViT blocks, FreqFiT aggregates statistics across all the tokens by leveraging the frequency domain to capture subtle patterns that spatial-domain methods often miss. Its plug-and-play design ensures compatibility with existing PEFT techniques like LoRA, delivering consistent performance improvements across diverse medical imaging tasks without requiring architectural changes, making it suitable for both research and clinical applications. We evaluate FreqFiT across 2D and 3D medical imaging datasets. It surpasses the original PEFT methods on both medical and natural imaging pre-trained backbones, despite using only≤1.2of full fine-tuning parameters. Our main contributions are as follows:
1. We propose FreqFit, a simple and effective frequency-based fine-tuning module that seamlessly integrates with existing PEFT methods to enhance model adaptation.
2. We provide theoretical support for why FreqFit can capture image features that existing PEFT methods cannot, such as information across all the tokens.
3. We provide empirical results on 2D and 3D medical imaging datasets on both medical and natural imaging pre-trained foundation models.
2 Related Works
Parameter-Efficient Fine-Tuning (PEFT). PEFT methods reduce the cost of adapting large-scale vision models. PEFT methods, such as LoRA [6], AdaLoRA [24], BOFT [13], address this challenge by fine-tuning a small subset of model parameters. LoRA introduces low-rank decomposition to reduce the parameter overhead, while AdaLoRA dynamically adjusts the rank during training for improved efficiency. BOFT focuses on block-oriented tuning to preserve spa-tial hierarchies. Despite their effectiveness, these methods often overlook the frequency-domain properties of medical images, potentially limiting their ability to capture subtle anatomical variations. However, these spatial-domain methods may overlook the information across tokens, restricting their ability to model long-range interactions and capture subtle anatomical variations essential for medical imaging.
PEFT in Medical Imaging. Fully fine-tuning foundation models for medi-cal imaging is challenging due to modality variations and limited labeled data. Recent works have explored PEFT to address these issues. [4] benchmarked 17 PEFT methods, showing up to 22% gains in low-data scenarios. [12] applied LoRA to chest radiography, outperforming full fine-tuning in 13/18 tasks with <1%
![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQE0gdg6degqsVkKtfH_qzNGHUzSbKTR2wLLyF59AL4pF0o9t0JFugD_B3mUF3XKV5MbWIaxwnNxjhEKVikBwOlUPSAQQ6wNI2ZJFJZZ5q7UhPGvcWM4yQFDvn60Sth_lELqegIiwA=w1280-h379-v0?authuser=0)

FreqFiT - Frequency Strikes Back 3
(a) Overview of FreqFiT (b) Difference between FreqFiT and LoRA
Fig. 1. (a) Overview of FreqFiT. (b) Methodology differences between FreqFiT, utilizing Fast Fourier Transform (FFT), and LoRA. Given input tokensX∈RH×W×D,while LoRA operates on the channel dimension D in the spatial domain, FreqFiT, using FFT, processes both theH×Wand D in the frequency domain. This highlights how FreqFiT and PEFT methods like LoRA complement each other. See Sec. 3 for details.
tunable parameters. [9] used PEFT methods such as LoRA to explore fairness in medical applications. Other studies have applied PEFT to specialized tasks, such as volumetric organ segmentation [19], multi-scanner PET reconstruction [10], and organ segmentation across imaging modalities [2]. These studies underscore PEFT’s effectiveness for medical imaging adaptation while minimizing computa-tional overhead. However, these studies do not consider the fall short of PEFT methods mentioned above.
FreqFiT distinguishes itself from prior approaches by uniquely integrating PEFT with frequency-based adaptations, enabling robust medical imaging adap-tation. ItsO(1)parameter complexity ensures scalability to both 2D and 3D inputs, all while preserving the integrity of the foundation model. This makes FreqFiT particularly well-suited for scenarios where retraining the entire model is not feasible.
3 FreqFit - Frequency Fine-tuning
Here, we formally introduce the frequency tuning method, called FreqFiT, as illustrated in Fig. 1. FreqFiT integrates a frequency operator consisting of a filter basis followed by a residual connection, between ViT blocks. Given an input tokenX∈RH×W×D,we perform FFT along the spatial dimensions to transform the input intoXc,as in Eq. 1. We modulateXcby multiplying it with the learnable filterK∈RH×W×D,which has the same dimensions asXc,as in Eq. 2. Finally, we convert the modulated spectral featuresX~back to the spatial domain using the inverse FFT, as shown in Eq. 3, and add a residual connection from the original inputX.This process can be mathematically presented as follows:
Xc=F(X)∈CH×W×D(1)
X~c=K⊙Xc(2)
X~←F−1(X~c)(3)
X^=X+α⊙X~+β(4)
![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQG81sDH1C1hBhm3kMb9ffd50445cVhokjvwZkY6ytdQG_BuFtO3xWqIWr7jbLTrCMeMyf0iGd7KrXX5Frcf4mE-3LBvlVEos7nYL8dNEUAj2YduVlNsBKngqv5VNi2HrdPD8PVNPQ=w239-h124-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQHnY0tOFO4EmKwfy9tp7MDNUuTtOrg6m_oSOjysjlG0qXRqKey6QDknV3OMEUQoQ6a30ZKyzdwfrohRS5zZS4zi5WidWAHc_tOyZlhhgaYWWiw35ar4i6ZFrAYvaDoM4M2vWkj_pA=w243-h120-v0?authuser=0)

4 Son T. Ly and Hien V. Nguyen
where, F and F−1 are the fast Fourier transform (FFT) and its inverse.K∈RH×W×Ddenotes a learnable filter,αandβare the scale and shift factors, and⊙is the Hadamard product.
How Does FreqFiT Improve Performance? The basic idea behind frequency-based tuning FreqFiT is to learn the interactions among spatial lo-cations in the frequency domain. We provide the theoretical foundation that underscores the importance of incorporating FreqFiT into the existing fine-tuning paradigm. See also Fig. 1 for better understanding.
Proposition 1. FreqFiT withO(1)parameters can create a feature transforma-tion that spatial-domain parameter-efficient fine-tuning methods cannot replicate.
Proof. Here, we employ LoRA to ease the proof as this can be generalized to other PEFT methods. Given the input tokensX∈RH×W×D,where each token is a D-dimensional vector spread across anH×Wspatial grid. The LoRA transformation and FreqFiT are as:
XLoRA=W0X+BAX(5)
XFreqFiT=X+F−1(F(X)⊙K)(6)
where,K∈CH×W×D,andB∈RD×randA∈Rr×D,r≪Dare the low-rank matrices. For simplicity, we do not presentαandβparameters for FreqFiT.
For FreqFiT to replicate LoRA transformation, and vice versa, there must exist a filter K such that:
F−1(F(X)⊙K)=BAX(7)
However, this is not generally possible because of the following reasons: (i) Filter K and BA operate in different domains, i.e., frequency and spatial domains, respectively. (ii) K is a 3D filter that modulates information in both the tokens 2-dimensionalH×Wand the channel dimension D. (iii) BA, in Eq. 5 is a token-specific modification, where the D-dimensional representation of each token is updated. This modification captures relationships within and across channels, such as correlations or dependencies among the features in D.
As a result, FreqFiT introduces implicit cross-token interaction via aggregated statistics across all the tokens. Whereas, LoRA operates locally, emphasizing token-specific updates in the channel dimension.
While LoRA transformation is not full rank, FreqFiT transformation is full rank. The Fourier transform ofX∈RH×W×Dis given by:
X^=UHXUTW// Fourier transform (8)
Y^=FX^=F(UHXUT
W
) // Multiply with F (9)
Y=UHHY^(UH
W)T// Inverse Fourier transform (10)
whereUH∈CH×HandUW∈CW×Ware the unitary Fourier transform matrix of row and column grid. TheUH
HandUHWare the conjugate transpose ofUH
andUW, respectively, i.e.,UHHUH=IandUH
WUW=I.Thus, if the inputXis
FreqFiT - Frequency Strikes Back 5
full-rank andFis a full-rank diagonal matrix (no zero entries for all frequency components), sinceUis unitary, the rank ofXis preserved in the frequency domain, then the resultXmust be full-rank.
FreqFit hasO(1)parameter complexity, as the frequency modulation filterFcan be parameterized efficiently, focusing only on essential frequency components, regardless the input dimensions of X.
Proposition 2. Combining FreqFiT with spatial-domain PEFT methods can create a feature transformation that cannot be achieved by FreqFiT or any spatial-domain PEFT method alone.
Proof. Letfcomb(X)=fFreqFiT(fLoRA(X)),wherefFreqFiTandfLoRA,as defined in Proposition 1. Assume, for contradiction, thatf∈fLoRA∪fFreqFiT.Iffcomb∈fLoRA,then
fcomb(X)=W0X+B′A′X(11)
for some low-rankA′,B′.However, this form cannot capture the non-local, frequency-aware masking introduced byfFreqFiT,which operates globally across spatial tokens—beyond the representational scope of spatial PEFT. On the other hand, iffcomb∈fFreqFiT,then
fcomb(X)=X+F−1(F(X)⊙K′) (12)
for someK′∈CH×W×D.Yet, this form cannot represent the intermediate channel-wise transformationABXapplied before the FFT, as the Fourier transform is linear. Hence, nofcomb∈fFreqFiTorfLoRAcan reproduce the composite transformationfLoRAandfLoRA,and therefore:
fcomb/∈fLoRA∪fFreqFiT.(13)
Proposition 2 provides a compelling rationale for combining two comple-mentary approaches: FreqFiT and traditional PEFT methods like LoRA. By leveraging their distinct strengths, this combination enables a significantly more effective fine-tuning strategy. Our experimental results across diverse datasets strongly validate this theory, demonstrating substantial improvements over using either method alone.
4 Experiments
We evaluate our method using foundation models pre-trained on natural or medical image datasets, encompassing diverse learning paradigms, including DINOv2 [17] for self-supervised learning on natural images and MedMAE [23] for masked autoencoding pretraining on medical images.
To assess FreqFiT’s versatility, we integrate it with various state-of-the-art PEFT methods—LoRA [6], AdaLoRA [24], FourierFT [5], and BOFT [13]. These methods serve as baselines to evaluate how FreqFiT enhances parameter-efficient adaptation across different pre-training strategies and datasets. All experiments
6 Son T. Ly and Hien V. Nguyen
Table 1. Comparison between the state-of-the-arts PEFT methods and their FreqFiT-enhanced counterpart. The gray-shaded Bold indicates that the performances in both ACC and AUC are equal to or better than the original method.
Tuned Params MedMAE DINOv2
M %
to Full
PAPILA HAM10000 ADNI-1.5T COVID-CT-MD PAPILA HAM10000 ADNI-1.5T COVID-CT-MD
ACC AUC ACC AUC ACC AUC ACC AUC ACC AUC ACC AUC ACC AUC ACC AUC
LoRA 0.44 0.5% 78.6 0.78 87.7 0.88 76.0 0.81 73.5 0.60 91.1 0.93 86.1 0.89 75.0 0.83 93.5 0.97
FreqFit-LoRA 0.88 1.0% 84.0 0.88 87.1 0.88 81.7 0.85 78.2 0.82 94.6 0.97 86.8 0.91 81.7 0.85 94.1 0.98
AdaLoRA 0.66 0.8% 59.0 0.64 84.2 0.86 49.0 0.61 78.2 0.82 83.9 0.91 82.9 0.88 75.0 0.78 85.3 0.91
FreqFit-AdaLoRA 1.11 1.2% 76.8 0.80 85.5 0.88 78.8 0.77 78.8 0.82 89.3 0.92 88.1 0.90 75.0 0.82 87.6 0.92
BOFT 0.11 0.13% 80.4 0.81 82.2 0.87 72.1 0.76 77.6 0.84 89.3 0.93 85.5 0.88 73.1 0.79 93.5 0.97
FreqFit-BOFT 0.55 0.6% 87.5 0.84 83.9 0.87 80.9 0.80 80.0 0.83 93.0 0.96 88.7 0.91 80.8 0.86 97.6 0.99
FourierFT 0.025 0.03% 76.8 0.70 84.6 0.84 60.6 0.70 75.3 0.69 89.3 0.93 85.5 0.88 74.0 0.80 73.5 0.70
FreqFit-FourierFT 0.47 0.5% 85.1 0.82 84.2 0.87 78.8 0.85 79.4 0.83 93.0 0.96 88.2 0.91 75.0 0.78 89.0 0.94
use default hyperparameters, including low-rank configurations, from Hugging Face’s PEFT library [15], applied to all linear layers.
For downstream tasks, we conduct binary classification experiments on diverse 2D and 3D medical imaging datasets: PAPILA [11] for papillary thyroid carcinoma, HAM10000 [21] for dermatoscopic lesion analysis, COVID-CT-MD [1] for COVID-19 diagnosis from CT scans, and ADNI-1.5T [18] for Alzheimer’s detection using MRI. Data splits and preprocessing follow [9, 4].
5 Main Resutls
Table 1 presents fine-tuning results on various imaging datasets, showing that integrating FreqFiT-enhanced methods consistently improves accuracy (ACC) and area under the curve (AUC) across various tasks and foundation models. FreqFiT-enhanced methods outperform their baselines across all datasets, demonstrating its effectiveness in handling the complexities of medical imaging data.
For the MedMAE [23], FreqFiT-BOFT achieves top performance on PAPILA (ACC: 87.5%, AUC: 0.84) and COVID-CT-MD (ACC: 80.0%, AUC: 0.83), surpass-ing the original BOFT by 7.1% and 2.4% in accuracy, respectively. FreqFiT-LoRA also improves on ADNI-1.5T, raising accuracy from 76.0% to 81.7% and AUC from 0.81 to 0.85, demonstrating its ability to capture subtle clinical features.
For the DINOv2 [17], FreqFiT methods show strong improvements across tasks. FreqFiT-LoRA achieves 94.6% accuracy and 0.97 AUC on PAPILA, sur-passing LoRA by 3.5% and 0.04, respectively. FreqFiT-BOFT reaches the highest performance on COVID-CT-MD (ACC: 97.6%, AUC: 0.99), highlighting the ben-efits of frequency-domain adaptation in volumetric data. Compared to stronger baselines like FourierFT, FreqFiT variants consistently outperform, with FreqFiT-FourierFT gaining 5.8% on PAPILA and 5.9% on COVID-CT-MD.
Although FreqFiT introduces additional parameters compared to original PEFT methods, the total parameter count remains small relative to full tuning. FreqFiT-based methods tune less than 1.2% of the full tuning (∼85M),showing that FreqFiT remains parameter-efficient while enhancing performance.
![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQEhBRUFJRkWBuvUjeeY18vax_4XPu9jvEK4VJyCPhoh_HUgH1YpDzsM8oNlENTXwklsKMTV9tC6wqRojDlN14jiTW1ralob9cjlLI89rEn0z-7t0OZabR5GGYyCNOiNfDDvv85-zA=w259-h96-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQHbTXwGxNxp-6qode0dRokDdtMurSQ8ShLbdShcP8Hls6NBxS94PQmnGEuQ9_ZdlTCq1GrsGc2SfHn-3D3RcF9rhOApGYVwVGX_yenPGnHwACD4kNrIadcSZVr22e8hAGuHZZ6Z=w259-h96-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQHlUG6rSALYEvVvgjFjAOnDC7-Tuo51ZgtOLkzMARvgBWFg6ejjDoiCaE03ssbQbHV3hkpOSVI383lOHHQCHtUergkf-ugKKnSoLQtVC_Purclv9CTqU8wke1qg6UAWnI8_Jr6VBg=w259-h96-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQF6b3gdqZzeY8sdvWhErVbh0fCbOEcqpY5OUrOpI18MVq0qGy_BNaayhO1q49VxC8bCwVRZvbFAa98bn2rDcWqdo7UYHyRl3HZ5ReQIpnwso-65yXBdmj59T9m8p0B_5Kpq4cBG=w96-h100-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQEVaSdK5kvmsrtKDOo2K4CtW6O1sNnzoG8ReTs7FK8J3J2VZ2SXr386mOjUS3wrz6dpJcCTv-y2PauAJ1ktD4_xNn7IEL-T_ocnHVWKNcuYEMuGcbNwddkrI0v0_GG7HUUNnc5Nxw=w188-h59-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQH5Pycjk0OmmCTqFcg75U1AhCAF71k_kOFuyq1SNqWOtftTwZP96W2x4rKR_C9mbZcE1wIEIW-5w2GujcOspeQDvUYkYKklwQ7IuSRC2tEMTluVHG5_vJcFovZKJ5lT6PA_ZLndcQ=w96-h59-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQGqQNYkAWtRXdXNHeykas6Eukwzk_JbEpGl9RhMdKfkDAbMZYTg0UweojXsadRhTbqeqtcgjwzbvnWszIgQQ85CEfvZ-rMKx7fQp9K_B4nZHMSBv6G9IQUE5HlBEbiSL3l8lzAwXQ=w96-h59-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQEQ2nKRw5mRhcPfmfmdXL8Ga1ihRZI0p-fGl0ogFM2PhH43dGaLuOhHWmVB5b7Fn0dwyVXasAj3_xeHRdmervpNVky1QaC92i3I0oGXCKBbxyVAP5TRG7GrELcCQr8oBr2TQ6kc=w96-h59-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQHMyro1ndVP4LswG2KzcM2TIwJ2ajVBhfhxtS5XQ5O-hYcWiaUfeBI_dvVGy7eaOI51CCagzZrfdI_H3GxAtawaXPfbBgVOJb3p0QJPlQKU-qByuk66-9a29Zbp0g5gd8u3X04xhw=w96-h59-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQHiZKcJU7zBJmHaOTzksKztV4gM-VY4JT6R1vxkiQR3mgkYNdWwHGenb4nVEF0q3kXPDNEKsmGY44--GIgJ3kvgoQrjFIxYG5aEnPC6LPI136-m9lveK48aJbyTIqNfWpLjAyH1=w271-h59-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQERDCqORu92DM54bqM80VKtsSDFYq5dHpZT5mL20NsJK-gTp44wHmjS6hvoC17PwJKEGEsd1jHwqvOjHW4KCoLnR7QzjgxiySp6UbHhbTl0HDE_Um6E8wGWSbX1fJW3Ywfhe-uh4w=w275-h55-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQHFOEVC0_vr8CQOgPQWrlt02BNWb_Gz-wsYI1XfA11XDC__wCqKPpKAHERiHWjg2Wx-J0zZxnQy2-0Pgjh0MLK8dIlRADkhFT6Kq8w6yeqEYgjHogBwSddEzWz1GDBj9PkNPiHv=w184-h55-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQEP9N1RUNVwyAcGgwXRYri-MG6ET7GuRTtQOORbCTOH_Do-wex4q7RvsUK6d67cdawn2LGwUsTGH0IzDAfqGyWBIJdhaZ3r00Pn-pEiFtpJl6l6q0xGx7_t9dQDa243eojMwzV5JA=w184-h55-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQFM1HDqOd0izsGc6ibFwWp008UyrWXaVom_TP6Gmad_yknQ9DJJf7r0vn-m8hlJTViooNjuAKMACeh39rDFgfBAdVyxnze6YPyKPqDzFKcKCjbzZ4qv7P6-CFqTMB7ihbZDDr9tWQ=w275-h55-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQGMrwt-k6NC1IinHiNHLUtzyuI-7fnF2Yp6XUgRHTWiLkLPMEB6h-3cvN1tm7XEkVSPIALU7Vt4ri4YcHSNXN5qBcak6OuDjFWwaSz3HFhG4CjkDjIrKjTp3lXxiDE0Ik8sqrElRQ=w271-h55-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQHRpCHwg4ZN61wX6OwtEKoFd7PAuUGNJOcplQA30qcJXe7WF4ThNm3ZrKddxqPHNyphGXLNpClr1WneswUxBvXUD-CyVKHI4rzygaDdsCNm0fBnD2gIYbvfH-SX2yHhmQvUveM3xA=w275-h34-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQHMFIc2QZH-yN4Y1n6yrVAD8NvcReDrMqAkTumG8VY9gbeJEtep_jMBzEFoM6PPqVZIDZmeSsArnGPm-1KMi-Qg52JSRHw0zRY3vhNF3Sh2A2n-vSyknaKYfKXakoat_fv5_3KA7Q=w184-h34-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQF8kBYdvmxVrQM20TNLr4FcR8preDjhMXmYQ3OAa-uJcHhs_L3bd-3iLEz32IopUW_XLa6D4Et5xAPSfY5a2XbdcEhFLorI35R1E8lzuXK_wQfVKqDnGyf0IaUe1cvKH7NXR_IT5Q=w271-h34-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQHU2eJpr7EFwsY2djV3Bo5ccjUNLapgUPsO56TrCLpbF6uUKJfESc7FFIwRZAVNThTMN5sCPFxY3e0v3QHBFXif1uHpAj2SrfcNEgpw5UCWpAzV4N2o7-pczxQM27GEE52iL_gs1w=w271-h34-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQEf4sHTh2IRUe9fIT2mZisnFfsR9eSNKL6e_PNFlNlm0oPFtsgHk6JmAr_Ems3ZIwzSG9W5dupB0JZSqaaCIFHEWC0jA44ZjJSRkoF93UCzlp1zMC0ALOfOpDhmX9fnnAc5Csma=w271-h34-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQHCFLh7q7zbCynePA5DOIN8e-lEH6I2O6J2mDTHOyCKtvMswCPUjTH-EHQ7Yt0lEXEGaangjfjbrwa8xbMt2-4kKStuzkoMeW2jFMrCj6EqaCF1d9t2lHzvOX3DQltgD6iSXdr35A=w96-h34-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQFe8bQ8ED-61Lf_q_wxw17-oUZUje988UgkcZGV9a4AGB6ofoF2gK6iFHh8CqzQWNY2l3NXlBDL3Yx51O7qmAWp1l07et0-dmvVbQlNa05jYIJrfaxC-RD88Xdtq4ylHIFvuMtq=w271-h34-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQEGTQ7v2aXSo77xkiCrHu9_jLcvfx_hEil3YJYk-tOJWXWR9rcwBPNpipSlOXYYMTnj-JPT9gQu90AoW-1pjYD9sluOVFYG5pd1T0EJyLPRhEK4_q_Dh7RsBAW3J2iqZTgXofBxCQ=w271-h34-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQGSTxTNStSKv9CGaqroWIWjyuOFhjwb7H6aypW1It1uFBBaecKdjOwaqS-ENKLLSjwX20ibv8-J08pMX848FxvTOgmGk-kRdrt6j4lEkihCmULNU8tP5EtB-znjQR89acts38z5aw=w275-h34-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQEpDymwXroMmWfF1gtaTBRoV7u3AsPBjOcEB3mWqGB_aH1SUJjZXkzCulGtxy49mJAx9JzDVPnVGD4ovwgM-iedmxVhRjcVMAyFoIyo_M3ympjneW1f2qVxRBOX31q2Jyx0dHzm6A=w271-h34-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQF4-lRvUELaJDSmVATOcumCbN42bJQh77vCLRjiTr_jmejFCC9etk4-rJVVdg8HkNgfkIrGzgCuLjsF8tO-afGwa3XErFJwlPo2t3NMOKhLg6aYXB9WIZkCfcb73bu4zbDl3hcx=w271-h34-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQEHrfQqGvcBXtFHbyZBp-eHrmTBs3YrB_c_yq3cy5dYnGI5SrWANYRtH81Uo-EfOTj1mqhgO9tRosDzxyLrPB0twbW18fmrwzE1nyqYvJrh-_n9-rH0TBWV6I4QIZS-XPenTFLm=w96-h34-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQEmSu7mptwbRbxjJB6aXWK8srSUVB3RFokHbyzBVJQ33xb2UJgqEg-q3aEpclD1wrvAaWHPXHdtOCwpOSpimIifzDSVnxvREaX1t07YH6vDQ9-tY6QVNqA7ow24q3sg6gfqBDnIXA=w275-h38-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQGt60uPSAztAEYD0LZJyJ30qtuS6uXTV_3Qt585iqRYdkN-v5v73foPWRac2m5Bjv044PHCbCTz8p9NOTdW7sgs-u1whPsFMBGgFfjurt_XzTlCYTFvt1EX9s2pDW0o7QSgcJ9z=w271-h38-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQGpT1B8grq9QZ10NbsfQMY8eInnxN3yepUfZus1heZfKJcevb4duXfcplGRi8kOymGfTQXvqcA4JrZcOgSnFgSwoVOxkZ8yJkEXGYV9As12uKaQZ6xu9TsAMubbtO4Ch4-cg2cNEg=w271-h38-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQE--2JcBMhlv7mX2cLxR7rMcTajDN0JLSCSHk14sG3X2oLgGIkmNCQYyqv2VK8KrfLctg7IHp1Dxz2d5Okt1TIWXRJAxeQl1Rn5ZQpNN5xynsilyUVRS8zaIyCShgKh3g4O_N39GQ=w271-h38-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQEvsD-IoUmiSJZ2NCyYiPL1JW4FIMSWZx1-GHg1FCQDS8WMaWiGjejyEFpnQdQoPjxjjrL8vb6nNIS3I0f4Xf4bMpRCIUFQ30bfLcFfCdUKu3lj90b-bEs_VA8TZCTlnzioeDgTuw=w271-h38-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQFuKezwoaD6eJDxJwrYWwtdURAHEbIEdA1yT6MruNVTfqpwv8ILB9nu0jVBVcKMmSOKJIPoGTTd6XBQjYm52bawUjb3FyoqL2Tam7qkSxdq1QTPa2JG8lzQd4qTuU45uKcPZjBWcw=w184-h38-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQGvyYgznYepf2xqA3uOQJUF8uy86TEiLkhVNb4xD-k3xs9Zt7wJWBUqlDBGVXjtvQXv9AvDY-S66PiobIMe_YC5axZZLn_FH8FKgWPN5WYTNldz8hR4Mdq3_V6NUD4Ayeheuem71w=w271-h38-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQFurB4HjMdKPe1gz3d5VPzMAS92vHq8SW3RtMEJZNff4seI8w2KnWAd_5rjfasZyksrZUwt9ZJNCsqKY7qIDkU1uEgx47MbCWW5JWulKQvIW9UO47Kj_58PeEydxViA8MBa8wBekw=w271-h38-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQGx3nw8uuq8j84MKYcpyhplo5Dl3LfsvD2oSKYKptgxQfhlVUub53tmWlXyOmbz6zpSakFkSUunyHpNxBPCUJwuASWxVOgLueMYVugD8fMeDdENSfU2xA6rFEg_5JMsztboVCmebw=w275-h38-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQEOecevA8WmfJiU4gihEBV0e2O6AoAwmLsPdarkY0br1c7YFn796bNiC9GvNz6Fm-DjJjoAbegTrMwj1xdZrNOfzAMB5d9xaDnClBhALMxtppZmHtyDAGkg8FOnkxbTcjVfjYW40g=w271-h38-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQFIuIY-NafManaWC-DTsv32XmcAibkKTWG3Ok1XDT9hfT3M3pfHBh8WeMGIKufydquS1-I_0C4ng418iuimiVovbKZgk_xLsC-pJFFFwvoqMi_gApjcCWUFeKEEG3LWJlglSbtuAg=w271-h38-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQEuuAFMFkDAqjEX5n9GNuoNzDBbtTsCvEDQPqC4vPtMk_NkKboqeP1Fo3jGkKrPGIwQOHyQoDrboEE0XT-Sn9NNs993tXPGpybP12Glw-9pnd86uf6HrvePR4IEYi-ldHv5I6sG8A=w96-h38-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQGS1fEVFM8fPLl37l_6wbeOpd2Xjy5O_97DpyEfmML5PdBrJkExRzT5zM9yLBaza6PoScFtInZiXS7bssPWUqNOtA6ezJwQoY9D8qH1cgLLTU3XyuQC9F37f63JkwOBfFHWRcxaJA=w275-h50-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQEkLSXUj7EkIiyqrmG7PcOUjfxBSMWRyVF9outLY26UOf4Z9-E3IMYzq_gtxi016JbEi6RCWjjROA_ND_eH4q8oq2pNGLR44keyGPuD1rmMl8-Khrnwim9E4IdRnlo4AxyJBYT-=w271-h50-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQHqbiWjozKTNl5nycAMM3zHBoxQw-Yohv0UspvzLlc8MJ875aJzTEnLEH7JHW5P8fSIVo3MMg3BCb7Xba2uksSFbUE0Q6kiPkke-dXtEMWoz6CsScFVZzsUg_7Md5LGSRC5dq04FA=w271-h50-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQH-YBcKE441YQut-k77-ZcNRFqiy-BDNIM2uQaVaRMAJDOUHPWnOupj8PsCLQjnIcZtmT0urqoJeRk8mndcGfJdBdSqevxaxgwmE2QLRqK08wn5EIVjaCsK1okPRBfaDXLnHu17=w271-h50-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQE2XpjSvQICGGHt86079agDgqJY0RL7YiJDvUkyO428x-U-TQBvRsijW6tqeK31C2Hzomyx79VnxKzcqFSOS59tuErQNeeefAMFhafs6dpSsPqQ-fvxs-R6ZjJIPefhB-Q50XoDIw=w271-h50-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQEyjColLHGLZBhD6iOCNJAnk3Z0X9PbbOdn_cohoe0nLPyHT44Q9xZ9sAk39myD77FhYtxjiRZUMoOGo1CTRMo4Z5drz9q6pju53fkh6cJ1gMZ-VKmUonyLhfVEL5ingUn1Vfxvbw=w271-h50-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQFhKpr3ZismBTGh8wk6CR3_iGeFabHcUW7gtPRyjwYoBgfytTrIEm8Ql7xH_GgAhfsxPso-53opJbA0sCdPCXab3sV4ttl13_GgaHjJ7z2OE_5uiqQocZSQ22VeSGxlgiGnK3Sg=w271-h50-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQFV06o3ImH8Y9UIt2xmUl_2GRN5VyxLtdv4EE16LVimmLFPlRLUPD6oWfLEOlq-T2onzx8UlonkNDo4P23Rqb_TyfqX37N05G65CNGFYp4inQmlIsfQjy8--g3i10b_duMSQpv1vA=w271-h50-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQHGetZQ1w0XlAXwZmufsHPcze4RQq4mGQeyC8yLKIuY0dicRvTy_lvtRfv11Kmzh0rQCSUEv_vLSHVapUm80-euS3ywH3QEmPU_sSF2_cYdf3Mz7StwJkCoa5LaEwY7PyjbQaENgA=w275-h50-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQH5xfINHW_lw4lMGXp6znBWrPCho8ODSPRmNfA_atv28pA5JWzHDEsnUrVf6_9RsTxNOhCw6fed67apfyphXcyOU-6rFyTOpBwMtG0EJkHLn6gX8zX_IZBej2LKR6_nNopdg0CjoQ=w271-h50-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQGX9UpjDBVBeUf3wb3KDcweDP4EkOhQQBaGaZjjYOJnZBjmC14AudP0oa79GeyO7fFxNwe5Tqp8sqZUX_nqPys2m7k5qA59lJFl8ca6Jt6Ga-bS5AZHETWuSgsMvvNE7WXjv6CWVA=w271-h50-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQE_iHZQo3gAV6IG0wTS9Bic7qDArAu57iKRBRYg5Fxqt5AWD0LTbIRiWsST7JJfXaaWDy56vY0oILEDxyxUm2c1r3GWgk7IRVGkY_Sei3-lXF1rX2T6sj4Q6SIcLwTR1AUtrHLNSw=w96-h50-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQGnJlARFcJSRu86ErO1QXmjAjr9Q7Xdvk_OxLpuXlNX-bv8_mYkY4pSE-xu1hsX98ArcQAa7u1RC4EegPH4fflDkSnqGGaSSpcPjMDj1rptLW5fMIy2dzAVO0xCQbUs3bzdGjkC=w275-h34-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQFZaGD5W69qMNrOiGYvPJAsFCFmnwX2NfWPv6Ag3cr5aw4tyghZDqGRv45fdHtD7w6-S3coAeX79wbllNvDTEmd5XYUFgf9PFg60He3k5Ifgw9MGu2h6py32rGx-jC37YsQHEv97A=w271-h34-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQH6x0FAB9f5WaWQ6FKVnyPS2ihAxpNDsSzUCctFXXU90or2aYK3MqSCIebddvxUdn9sbuuhr9-S1cCT3vJSgAVJIZBi-htD4-tM4GbX805_qhIGnTyMRjGv9GRXlWLCfmN0fmeFSw=w271-h34-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQEdLOFDn1PrwMb-cW_0ruFX5gwS8Z6vyBPQmmfvkddiG7H4DBFiWYNVtTRj7GpqTx0IkdZOhMbRosomd-K0_VVq6Ff3dN7HAjL-QD7McHk01isaIQsQxyAgiwgeXCD6F8FIPdc7Zw=w271-h34-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQFHbs-o31af7KQjZCB7tc7nKXJdchNnLD6A57dn-NqU73flVDnLRPM6CrbHMQGVPCZutW6zUsuyEsa9kM06Q4xLgqpZIv5awgAOQQofR6Xn3eqpG8xMzCcoEZhxBnk1i6C8uKBP=w271-h34-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQEsJpV1zSlBm3EUSoHgHlCzTMG30A6_NVMyZSm1v27rpAtR7f8eMoT-hvwS6fU8UVvEyVqtBIN1RjRO-YiWXDnCo_CGtP6pshzV9TMTZjuh8CcpeCbNL3tS0bgl9NOOkYpuVJ7-Bw=w271-h34-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQHMPn3b09IAWyOrbSYNtOcxfJtYsMGcwCBH2cXYmE_Sio6yDuVNFT1Gg_eO0ZAwUbMXiZERJSn5nBNLvlUfX__f-R7coHvccUTRYZuBdM4wr9n9PaS9mE14ghH7P3qnsJ5lHL4E5Q=w271-h34-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQFYhBu8Gc9KflBxNfptgYQZeIuIekWt0Q5DV3iyVzaWXbh4B_5_s5TYxpQk8B--JSaUNcu2X1__l-hBRcrvP2ytzUgg02ieHTLMWWyGCM1ZSBj4CAzJJDivk6NYU6XB1mGF8eGvqg=w271-h34-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQEkt4XP4Rja-yk6bS2LfxUXjel7c2zCWJK-8LsYBN69wATGMOD3Hq5kH_Wb4ZhtcpjBswGf7_PRf1fnCwCla2w8clPyUFyuBhC3Jn19_GVTfftb_v0dgXM0Rn_cI5Y05yAR_cbXYQ=w96-h34-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQEWc6qwOAzXd2SM93LvUdWgQ7wZulrHvw4ExG2oxzSxK3UVqHea9YW03yOk3_ZvKcc4e1wn1LpoKJa1jNCntJsDtzu-eCLcUZKROebfYJFZSe2MJM5pEd2z_Ld_La9BD-8XZFq2=w275-h34-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQE0QjPSzSBsSXNHPNPriKmHLw04KQiKFoh7TfBix8wrjAdawRHX9BHhgS1WvE_OjHOVsuPUx11lX69eolqgOP0Z4wpryDo5Liu68lD4bJWpWgKfwO0BYxzMvxp-1RpidVidTnj8Zw=w271-h34-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQFz2GyU31i0o25K3I_KiLQU9rzNO57qzJysAemqTKwIfITBa6rs-gKFvVakpRnYyTEsE5BI8JUAbCnS2rUWw6s7I0axu8SMv8FYIAPpUFoSRi36rG0pqr782XzXTr81qyI8UtItdA=w271-h34-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQFg2_KSSHEUyqV-757SSDYN-9xY160W5A5REfBAS5wod9K3rC7UXNcNuhAI_7hCT7KrluM_9yGbct3j0cyxNkUdwxTazRksmJZHKxJfPg1WluGidyRjw-RtwiIGGKaa7-Gmm0E2vQ=w96-h34-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQGmnuPJc7N7ur_kjgPusELFv-2-t3u75IpkqpaxRDrkSp5I6FsH2U3tlI4xI_t77_y_MygQqO-HM7oOPVuYWpCaCDJn85PhyefWbUNr_g2nEhIlYMt3t_l_wrnWSQjMiMETW4gsWw=w275-h59-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQEitusTS2JI8vmOGxppMrIBvx4Xu8a-sMNIaKGMFrxKOHflCmh_fpBEBcaL-VHl0Csxfwienp-tLTYdZpG_tKN8RHSh5wuEflcBvKiyt7NoMMicDyI7j49z6XvH9QCL9pAawW5U=w271-h59-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQHDqcxn5CBTViwZ1S2qrjsHQxxZJIEUJEM7-Gtjs0C82sdWfaFzkNc7zj3G-XYp7UwU25-pJ7xrzIb97YdTyqHFzojeQuWfeVkGu4fS_oEf2A1B5cdXz915fMujdenZCzw-Wlh6=w271-h59-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQEocv83tqXHPOfaP6Lzw8dx-0MVPiZo6cM8qlVbWULqBOUqznYZPNSqVn2Xi9WG2hxIH1ln2pMA-3DDMf-RHehb8lA3J71A8PulZ81Yow8LfeScSEaHCJDqsFi_MbuzZFzpBa1alQ=w271-h59-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQHu6HjSU69BscBZJNd6RHivYKI5ohWeqcJTr76LBWJN71-2kC6NyUMUF4PDpVJTttzdP03vJx3rbHtxcXZezhThGuAty2SteqKOZ9lThYTx1BWSbgGx9MKLQpQEK-_JD2Wdp8yKiQ=w271-h59-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQG44tDIVQ5yumSRpR94ocQT-eWvAr2LSgIbI-n6tFTFl8jwz5k-YYvDeZXNznv0Hx42YVE75kPR5se3B7LbyBmwqwkCT72aWwLjo6W7l9yIvZpFiyvYjJrMx1cXHNEaPgpytrEY=w271-h59-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQHk0j5Z8cbzj0BtddO-shaC82gEFSfr-8-emuNnMbR57s7iSElrRtAv4w4QwmqeWtzkuBAFKekhe8xroA9cK8-NhcRWrdP8YqSKLExi3YpwLc3BOOF9wOL8vt7Mx5b2imhn9BiV4Q=w271-h59-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQFUmhhhj_xTlaIZ5nVCG3-Cp6xXn_YvfvL0Gs6X27VJDDMktMbDiQryeKPWyTWHl0H5VQ_SoYvyWrBlXv_cKTrEiSVVhsH8iDK6rtEsm48tjRhPNa01oHxYQtDTNzfSn-Bq3Zog=w271-h59-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQEk1Z-beg4mIh5MuLuYCscA87hhk5grqoM64uN9Ods0xDZsLRsK19xEUasAEcjpe-AQ6Uh_KQhLveRYG49PzLwQmcmb3TFLNKK4HaMxgehDaC2u8yBnokjZoDuvfqdKlvr0OWPm=w184-h59-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQGkHE5_MwBig57Mesr4lUXS8WVFGkf1BUnCL4cTb2_Vaz_f5Fg6yeuYE4bQ1xwy7GHOMK6o4Y3gGJW2Gvh7GCb2yKYO4-siiEya0ZB11a7uutkw-6_emkbdJX5unep-VQdiW2q2bQ=w96-h59-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQEtSONWPbeQcaQWQuTLopPIDCbe0PjMj73Ty6s9u5R0wI83h81aoy0clxyDjqrtOpFai-jcyC-02aHJ4SkJr-4cTHtM1wFMI4eGW7A0k1y4Vi62RiKCFuBuijK9XNzW4pDsX-UpXw=w275-h59-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQF678n-7aSkOk2DMQFJ_4pb4kPBJJyZ1O7lh5Y0IB4jnmBRLaTWkvzUan7Cj0hhELb6RJS-hAdn8-9QkgMnd4h3BVxV0Ob55tmo1mOUxyMZ8eSjUVoRx15X-sHMweBMlZmJXIJxDA=w271-h59-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQHqcJD2VebfABjETWBOG02hoO9XGxkHiapPDE8LnxG1v90Y6kjKPnTBuesDy0B_WJEFMsFN5-p9javhzkDLhuQf_sMxVszxgtYQfHR_traoKcEoWP_ElRTXcehOrZC5_h8Mhjd3ew=w271-h59-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQHPcqnBn__xLCKG8VuTjeY-2h6o0ukSNup17YuXcHRzO_bd9J1PU6ldfLWmlhVOtES5AzujphwNy8kSx70ZfhcUhmP0ME1GibvM_W3nK4-kHNX7T5UHfxCvm4UIXB0ojEgpKyf94w=w96-h59-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQGEEw7Ofw5qECGa09WIg65RnRCKdzFYHMKfRzCnj21ixt43tspNa0hp2F-zIP4HnUJcEspj_G2IN2u1UpslPfYf1j_s_tWMWhwZ0IXrwXWTytRjThTLdc6dGocuH26tlwSZR1n-uA=w275-h171-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQFGeMQJdLz21VYpbe-FYIhhHVR1CyfGqSE1MPgeCEL8kdbn3S-8bwuulXeX-y085XEbmMUwa5LFXDdX91Z3uYktqPcsfTFA0FXWiii4My9bonR1hooxWc6b6iks_oEsvDixEhgwUw=w271-h171-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQGGbKG3FwyFBg0K3AICEIIgIYrOJDsR76uKppcfXrHg-lG_BBMkToiT47KssiUD0kMvrTp8MOOViJOaiXea9Yy2Bpb209LY4WvLz-3jn5ajqr7grVeFxMhw6RVfrplbHPpyX83a=w271-h171-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQGGUC2TssFvVoqJ_BV3581v57YKSHfmbsDcY8j-SqiqAMepnv1Ce7rWYdUgYlv_00mc-LmIRSToyn8EbvXOpa-qBwvKxePXd6AMJ0PiZdH7mA8SNpTyoKicGGdwkZ9z9KMWbrQW=w271-h171-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQH-wGXtNgJrNigwt1D4i5m34GMIEdWaMn-t9zseQ1mLGccXgaKEx8sWcK5YFLgH1DDzwVfL5PB5cs8M_3itqlRjuDZvxkr3piIZa4ZfLdGTF9pyhGhZh8yyVK4QjINGNmqOThtQsg=w271-h171-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQGsIzY7g_gnDlMdHqXrWzCkUIIweQ98SafbtqOlSaiIv7jO8fgeH3_wZGBlpFYvTvzMb04vc_QcNzhSrp8cf7os72eNYiLoAEQ22sp3-iNV1scf8_iKwtlhu10NbouaMNR8f3d7Vw=w271-h171-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQGmpDhLp0e-j5ByOJ0DX6AChYS5hU2x9VDlPVSGPDZt0pdF6Us_s2qz2h6h12eyQlzv_fuT81quba25s8TOAVQhuMSRe79MwCHihJZBllYP8YKGjoMQ-30XyOWbOdKJhFPk1jsVFQ=w271-h171-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQH8VeXNDqB3ukZ0j427uiFkBwEONyvNVZroWsAscM15PhDdASzRZhUgwp2sAjNKqWsDIJh95bMX3DgUGCmyuoMKDtFGhFUnYalJbmnjIbe0daAeqvpa6l4nrLq1enFz3FvwYmzr5g=w271-h171-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQEP9Yd7tm9NAEGTkXIsBUK1oAjAaWYK4L_FTVwBxc4h8ld18JFK1F5lvyA40yawhMEpPyshr-4ucI0PuCM3mBLu4lo1WcJNEylxX1NxNnJVY_0Hu4SyFz3J1kInQ97rvFP-rXKUWg=w184-h171-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQFDnHGeMkLdZhk8EqoKX-s-2CFvLauf_TB06ndk2AnXcCNxI54PGPYQuSv9gY6h9ngNfgkycTqVwMvRmDHvSnZJ2kYhPQjB5Y6lXweLsICdud85wwJP_ihypE-g1yH33N8YQrzfFQ=w96-h171-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQHwHPeLW7a4fQ9ANy2XCrsmQB6Du3ftoFi0wEJNenQ9oVopk8uRoG18kVPISHq2IXOdnsRXCL9h3KkMhTyznOjneb-qHoI8QKodC2N6URjOACYQP788rBg7Ag2ugzDHvBzo0KL2Jg=w275-h171-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQF6xrixms8j9wn5svQnkin71CevO9OaOeTZYWMKobfnDNxfZkoZVf1kAwPcMT_OYCgqq62e1wz47y-MR3E4gh_3g-KaUyCP_cVYy5tqJEqGYzhuL2zaqz1E0oUE4b2YG5c0-Hy3=w271-h171-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQFnB7UDluAQ1iTklZMxMp-eYY49jXIK4X4EoRE07GA1FNhXXDO19dvdMRN13tvL7l7am8V1iJEAMdWUS1w57k9xRXW6wvZCer8olu_F5YrDU-CHPOKoWcuEIym9JtxK8TALX09sVw=w271-h171-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQF3xHpZnMTHLqAka8_RaotJ-cgFGMdqBe2EYKnzybpi0OGSSRnCpTPSQ0WJ0-daPYii15SvpddP0P3zfH4ADlu6BEmDJkxvIxpyg1xUmwF5fWR9o90WZN3xjzOoIrmYMiJOuIzuYQ=w184-h171-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQEl0SCsD_nYcjpOpp9pci8I9QE-o_TkfJBRNQ30EDvD_wAE7WA5jlIJTpNVBhBsculTPba9eawc_u5gZs5K2JTb5sj-GcwQSTa8Vr1MafvRj63T5yQuazMmmPwuJ8R8YIvn6QDS5Q=w275-h42-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQE-XfclNAH8PZT8XqHLp54eq_xmAS8uPaeYo0qlcPJ14GDkae3LurrKGBoTJ71REnSj4-0rqql-Gopms26EDzTLaIUnUJxCwVUl8dr62hz9cxzXJEPzrNO7li5HqnNdoedX5TtEjQ=w271-h42-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQEFoXDZ6kae-jOZdrCob88jOtQmn2EdVm4Yw050SsWJmWutdIU1jwZc_e99xajliNQQWLu02tIgabvTglalUV0nM29j8JQd6IiuzAmnu03BUTRZGwqfSgYa23_YK8P-OS8irKk_6w=w271-h42-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQEvPIVpY9q112u8IxrjszxB6y94u8jJA361jR9QBEl48KMFBL_0udW9LwD1Z59d4RvsuEvsoj58vKcbnaOkiHueEEmkA7vtiS1n4uyIjWLdkuxqFmhW5hdpQQ0Y3A4UsJxzdqbGRw=w271-h42-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQEKqUazuMH2iu81Wv_00_yjrmcJyx0rmFFcXLUJk6Wv51Q9L11ekoiGhtWPvJNHnv7c5uCmjB3JqOABrCpEC2MvTKM8pDyeYe13Qd8IC5iB-idrUosYMc8nW5e82N_-shR5H0ko=w271-h42-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQGh4-Wv3-2_9RwhKK15kDTS8RP1LknjzwMawBJt_KH1HahSG5ExMJZgFrKHIjKzB7WWetmVIkeKjlffMewbooo8gajdo-MNYcKDKaWsChAKYIPbb0qmMCZclQvKtSSkhY7_V0vBWA=w271-h42-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQFObiWzeqFgPQ86tCY13ODwoxZ6oAiJM8Z86wjbIKYTMPiXuAt10KDuTEfPfP9pbEleVBpxuetnR_yLFeGupMnTu3-ovza27s49cCw9zPKuYIoCpx8PjEhSAG4t0sAteE-xSi8k=w271-h42-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQH8Rkx0xJI2FEbPBi_Nl1GC6-WMTeZP4vZU-Zam3U64CDbJ4I1dVC2CDA_O_76FzlaDYowUvTUOzCCTH8rexpibvmOENleZPkiWaDTCP_SyWSYV1SMGO8eEa7YpEsiwsemmj2I2ng=w271-h42-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQFHLIWouq--FMfD5rKhSOYQqG2m2ZVZHYebGlv5DPivwQCywDDS9lqM4dOSCGG5t0Kqi4YitrbmMsXzLNuwhKi3qX3ZB55iNV4L9RyBxKAa2GkMwE--LVpJmSwC-FPWNne-jlaMaw=w271-h42-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQFxuImcjKzpObgrtlQb-qfciBXq8cn4Ef0vMnqVrOdNQZLDQ9VpEa5Qtx3fEiVAR740MGoEDPnVDnB_gD1l_hss53TqOdZl8Od8PkTNWkidlBCzbErOYn729rF9j7PxeAaXM6Sb=w96-h42-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQEVN_u9i4G_XCffEDb_WoTfbm8-3FUuKo3DPonUTgwWUZXhmSbo-9Zo2HVFQymTfzOrIhcRelWXWt-C2OGo_iq07TdLFX4OPmIbamgqgrlI2w7SXoPMCCDBQuD1SjeLkm3LhRI6GQ=w96-h42-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQHbpnhdX9Ad70rsiHcLwEDt4VbwZ1DV_Lma69WPaxiLrwjXw1xMQeD1Qn39J33uackQrmmz7ZliI_1Z-f61sTTWPLG32zYtxI0rY7xj8NwmESX1QcJ7lHB7zSJgFOEIltgvYw_ZHw=w96-h42-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQHQA-VJFKKeCIJl6pwnbBNS9lBa1ln--A1iz_fU9ny9NQJlTu8BVbVvgnICEJ_Cz8-JZp65ZDRdmsQgzlnD0FgjR6--hrSZoslJowDSfO6aKpjL06dkQ4l0Wxmh4IKQk9TF7L1vGw=w96-h42-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQGcB2lCruD8ptj6dnVgb1lOStgUioV5SYC6VrpYgYLAYjpgIyhFVOpnwEVUxHnnCg9bkNYo3nFbTX8ziFwlf5ruLNwn6zuoLJBU3285CLb_9Bum2V0VYZyOfLhKZfvUA0oYz7zZDA=w275-h42-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQHSgMGtoWAQFletAAKkwWGekKUWYJVjlPH-8JF5NxH8I1YLzlM-h_nZq73dB2vQttwxBeNyQXIxYkEZmjFLAAtPBYaklCGn5V-ioq5oHVgUPc12bJ_iY06OfVD7mINvcWYgP1bGJw=w271-h42-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQEfSS7te9JMHlJ-QXvMgCU2ae5OEyptHcZc1o1ARwqXcu-FN9jIGdGESSO7Ac9Qno-Kymds36M1mFUnW7cONRQ1AW6h8SH-zHVm8vabX17wWBEO9MKfUQPsONiAkDbli6B8_YRVjQ=w271-h42-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQGhwNCkz_xLkxcwF-bu0ZfkJ0cA_C8SRCuRYewSRVaLuVwZC2JnL0IbKtzCFn9a-0VXE4szYcgrPhm7pSkdpGSuEQ6Ie0_MSq5KBdTM72r4-cHWgLBcn9sCn-e3mAIDNvwuSUVYYg=w184-h42-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQGd3nXYaUiOlt5IXuHdOblQNf3d6ZEQnWkkLFAtKPx4iJx-L_lD0mukOSIMvZ6F7fjGxO0Pt9goq_laaj9TUpRG0oGgI_7ni1U5W3FEihS_KZbe-Qa3J3-gWytsdcmz6-MvN4BG=w275-h405-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQE2nPoA7M-DZam8Voho1PjH7-og7Mx33cyhXEpnUogT3vo3-iQxcxhiq_W5z4NQz5dGoK0BlRS-i8MFdt89N_kBraZ9Tv235eAqn0upEJvDg9Dag9GAQLu6OElcqE8PjWKUUGxy=w271-h405-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQF8pDvvINSR8UgqRscBw9Et5ckwXAnV2ynVCfYROvb_OVtq6aAJ6hCSzhAki5NMC4dEjbR3Mxzd7mr-9j5hJp2n-LqHOQ36-y3iLcDXHXhmdFcQ6SLol8is1y05EMhGVvQvPNX5lQ=w271-h405-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQECDX1nwqUIaJJrGrZHOigAJJ_5g3Jrz8j9C08Ms25Aq5GiNbUpukla9NuFpwiAPGP8QTtSDL7xY9G4fyk-qYwLcenxDETRutnf-CPQ0GGmQJFLcFMfz3VhHSu2wPY7I2AfZV0N8A=w271-h405-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQGkG0N7X0RudqWihAPw8u3qiAzasxiwLZGABMwa8GIz_eTfuSQHGI2mZbXfBkCRUPUME3hxuzIVlGm2vrfvP_Dbn1J3__rtTxGHcuSzMDdWUfSS19dokw29G9QgoDitegnLVFUkBw=w271-h405-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQGQg59IxOaRXSlLRz6B3R-4yZzwTiIwEmYRtkVqMj9oYHe6UiGG5zRL2T76msCsrdpNKSVE3MCk7U1EYqo1NAm2kRcDoxyuzP8O3Wd8HY3ftzvmlgcL7GR_d2h4Q9DHvpd_cjGw=w271-h405-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQEwPl75W0n3H65oLXZmuQ1JlYP7JD-rxfhJhFP2YDBJPfymqxYlgrMghHzVD9Np33AYcO1KrQ4PpNFZsUT0_0XnSE21-PwYlOuOjhEtSwyilV8iLMEs4Ie9s-DRnj6QAiWrYp-Hnw=w271-h405-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQFlPQLk3fBY6lKsr_iByeBdmgU6-THTIyrqfyk1UMb9og8u9Y0jBxhYRPwfHvs8tQx61T-Rfut6jqROegviZ_RrTpvErT74Vd3D5WcTyB1FhrP8ntUT4Qk-6NtkLB-j1psVbgciJA=w271-h405-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQHlZPdvDFlbicfllM7rWvrLnsvl7-l_Wy8Fr1lvEfQvBQbpEZSUKeo6RpKI6EJhACHIs3Gtyxmg2PKciUQw_9qsG1dGm0_pMO0uiXeaKIBdA2olJpuXa4Spz3Bf8JTNkO8BzT37ZA=w271-h405-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQG4Kukcafj6yc1EawehjdkL7-mwb3yv9KCRyq9S3AEbmb4FBZ3CVv9XkJTK0IlTtAaKrk8P3rE8QJrs2ox78asO-j3JXcXxJE1-XUiSmr8dvQs_oPFbQrQ610mpbKymiqEcDoEI=w271-h405-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQHAhETmYvclhRxt6vDwNGZh1owFJRI_PCMbHV-8lSaVvhrPdRT2BdBnWKcyDr9IsXQlJoUznrZLlClM4cJQxFYso0XvasiHOMqtDdnyW7zBfpQJww5Z0yrhIcSOzbuD2GWNNGAcKw=w271-h405-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQHpe4uw3GbevaS1U2-s20xDYDlokqWxRyj4njuYCx8MfE_e1gZ9iDVYeFuRnoGuKBntCti-Nly-divArV4HTyGGDHgaTTkF8MHoYnZPxBCMcJhvh9dOG5O8LNCefVr9ejkl_XV3kg=w271-h405-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQE5n5ar5gmGmsHcpxY8CkXkFTlPhWOsNw4n6RYv73VECI2AalvRWkorZyq4boqIlwAow_htHGsbVcEfOfg0_1WsClfTSQg2il6-U5ZpvlnssIMyEKLyPZLUtmzrSM1TF_htCjSuGQ=w275-h405-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQGt4TQTKp1TKyZ9TCHcq_U201DKd1LdzFE_47Urs5WuA8L62glaO79JW1xGq5BKZ9d5VUOYtA36Keeh5Kt-0PMN40kQAMbEUI9o44BslTrHT8_BF76zEDER1SLvoWSCtdjyT_t4=w271-h405-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQHPqRUCAuRaRTtMCBmM4G82SeD8YoGnS4II5i6grMEoL1_kaitBqgNamPDX8h13bXnRt_bpjMp7WCnEfwH29AAqfSK_V_tFgI05r49r0hnVHN2_vM5HWdjGLB8fZ9_kDLO7dJZ5Pw=w271-h405-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQHZHzIdNWlzXcWfCgmul7FVQuT97dx-K3ZOvvwAbl4o4D46H09le3Vc13jBK0J7Fkjy0HS7Q_hffja0T04vQQEHP8ob4InkX1FKj4_O4hkEmG4h5d5NrXpgWAwowHwNjIUMDy_Kfw=w271-h405-v0?authuser=0)

FreqFiT - Frequency Strikes Back 7
## LoRA Ada LoRA BOF
## T Four
## ierFT708090100 A C C
# PAPILA
## LoRA Ada LoRA BOF
## T Four
## ierFT
# HAM10000
## LoRA Ada LoRA BOF
## T Four
## ierFT
# ADNI
## LoRA Ada LoRA BOF
## T Four
## ierFT
# COVID
# Original Scale-Shift FreqFit
Fig. 2. FreqFit and Scale-Shift-based methods, a simple linear transformation, consis-tently perform better than the original PEFT methods.
Overall, these results highlight FreqFiT’s robustness and versatility across different PEFT strategies, backbone models, and imaging modalities, achieving consistent gains with minimal computational overhead.
6 Ablations
Frequency-based Tuning is better than Linear Transformation. We compare FreqFiT with Scaling-Shifting-enhanced and original PEFT methods on medical imaging datasets. Scaling-Shifting applies a linear transformation with learnable scaling and shifting factors between ViT blocks, adjusting the amplitude and mean of input features. As shown in Fig. 2, FreqFiT outperforms Scaling-Shifting, achieving an average gain of 1.3% in accuracy (ACC) and 0.04 in AUC across all methods. This improvement highlights FreqFit’s superior ability to align input features with the frozen model parameters, especially when dealing with the diverse anatomical structures and imaging modalities inherent in medical datasets. Unlike Scaling-Shifting, which adjusts features globally, FreqFit’s frequency-based approach captures a broad spectrum of spatial dependencies by modulating both high- and low-frequency components. This enables the model to better represent long-range structural patterns and fine-grained pathological details—crucial for tasks like tumor boundary delineation in PAPILA or subtle lesion detection in HAM10000.
While Scaling-Shifting approach offers computational efficiency and effectively addresses moderate distribution shifts, its global feature adjustment limits its capacity to capture intricate spatial dependencies and frequency variations. As observed in COVID-CT-MD and ADNI-1.5T, SS-based methods underperform compared to their FreqFit-enhanced counterparts, particularly in scenarios requir-ing the capture of subtle structural abnormalities. While Scaling-Shifting provides modest gains in PEFT, especially in domains with minimal domain gaps, it lacks the nuanced adaptability that FreqFit offers. The consistent improvements with FreqFit, even in challenging 3D medical imaging tasks, underscore the benefits of frequency-domain transformations for robust and adaptable parameter-efficient fine-tuning.
![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQHll2-8BdqBkQe3hNvHb7s1Z63RDOlbxt3lFImcQC9c4AA8tIhNx8FQ4wPr36y1RAr6h41vrd4ephVp6hqvo-1OxPIW4IvRLEXCS1IHYpQ64XQ370Cw4WqYlwu133hAt97WDfcPtA=w488-h133-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQFwHqmlheaWxHy2PlqIfMqrVP9pLApm2qknSCg0boR3diYe3_6LNZZcYBod701sYCI5u5PEYcl6g0gxWk6sHlSZAVqtNGYW5AD8dog_Wh9VVo1L_SUL6gZEJqHWexxwaZLaTCF3uQ=w1159-h34-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQFcT93aw12ln22TA8LvQmWYdByqWqe0jEMNPCB5oRBUF21ndrzPgTdO3RbU9JIBaIjDgtVijbs_ZrxUCW25vzEZL_BbGd8J0Oj2Z20-8A-H3wz2babqVB6QfD8BgaORZ9X31fjdhA=w1163-h34-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQGgcH32FvF0GG5h3MyMxpOKK4QBRsQkGumaGRo4ZTq4rrA6kU-O4IOelDppZAGYnPJPKt1LaIA_4BvGdHWadusnwPaUHgsonxzIzUAW_cBHS0J_lXKpa6ePOuU_wjgGfUOtSUkp=w1159-h34-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQH2J44yVZR1RafzWYRu_NvdhM9GRsdi6i4OrBOXXgdS4yavy5Ro6g5tAkjWdnxBBEn7qrn57IQOLy1lGkcT3YHSAyyKk33xvDIFb_5f_4TWC_vyuv7py7p8zrXXRRYdJG1KBdYCFg=w1163-h209-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQFJjWPNqU-eLQrN-LAPkFd7XqtFnA2oDM-l-aS43QjoOrVUPX_XESDV5cP128MLX0JNaHV5Fy2JsNRZdEiYC2TwoRon9OIglAb3V1ySid4Vw7ZX7JN6hdpr0SJzEBzBhCPm313RCw=w1159-h209-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQGGpZsO_aGoK8AMedUQPgxdSM8yiVhOelqJj_es6q4ppYOxzJcutPqlbJrs7h2i8IGnFHk1AJlWv0bYUn3mZmE2_LKq_wkrsAd1lQDBuVnZF1zXQUOXMUBDMgxXRgsR72iw0fMs=w1163-h209-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQGD0jzHU7PYRdzB9Y5HUo7m-P9hDoTm7QPOwO-9jPZBz61WDEPMI29TLquO9Suyq-BJn39ecBciRi23S1Q1RHMbkjnqS6ienOElsS3UoHBiQ4PZF855AvpgIuGHhE6NwLyMhJjodg=w1159-h209-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQGHpteobKxSrqyVnvDHJI9DC0MK39ybXyjgfHG__yjUO1CDSeq815SDnfr8xJJY5GtktZNpjXdS5H3li8FqBcOgeo52EMH11dUeA5C5TLhn7u-mS55E3qUgcBA4vQSbSMCC0mqzYw=w1159-h492-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQF5daoRqi0g9PfHcMe2q2fP5Hg9G2dJwoEqZD-QbtjIOVGNm0MHALKb6nHQaGlyLasUu6lZ7ixyN4ljYVGfAt66y3t0eYayea0qyioStICpJDtUXLQ2Vl_kanA1WGQlEqz1lr1tmQ=w1159-h492-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQH4LYJ6SGb4XtEvelTjii6qXDm-4SLMUT5NYk33E1JKtykNdXSVrhyQmYKp_B6bVzGpDDSCWUDnXrPxjk_F-HEoN_HKl0p4BWIWYajtfpU3-khle2jt5XyaG9N35KzKswWnx7VS=w1163-h492-v0?authuser=0)

![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQH8FodfLWAL7k4uNd9NcGnvpgR6s6dXSed70edSUyrbXMV47wdSdIp6kPaqdWEGwpJnIWbIHoRu_pf9352H284BLVqr6saU2Y8Yi6NaHac8LmqJT-DMlxHZxIlJLvuvIE_sDNlYlQ=w1159-h492-v0?authuser=0)

8 Son T. Ly and Hien V. Nguyen1-shot 5-shot 10-shot 62667176A C CLoRA1-shot 5-shot 10-shot 58657381 AdaLoRA1-shot 5-shot 10-shot 63687378 BOFT1-shot 5-shot 10-shot 61667176 FourierFT
Fig. 3. Comparison FreqFiT, Scale-Shift-based, and PEFT methods on few-shot settings. The size of regions around markers are proportional to the corresponding AUC scores.
It’s also important to note that while Scaling-Shifting still lags behind FreqFiT, it improves performance over original PEFT methods, highlighting that existing PEFT techniques could overlook features’ distribution alignment between frozen ViT blocks, leading to suboptimal feature alignment.
Few-shot Setting. In Fig. 3, the results on the HAM10000 dataset highlight the effectiveness of FreqFit-enhanced PEFT methods across different few-shot learning settings. In the 1-shot scenario, FreqFit consistently outperforms both original PEFT and scale-shift PEFT (SS-PEFT) variants. Notably, FreqFit-LoRA achieves the highest accuracy (73.1%) and a strong AUC (0.63), improving upon both LoRA (68.8%, 0.57 AUC) and SS-LoRA (66.8%, 0.59 AUC). Similarly, FreqFit-AdaLoRA and FreqFit-BOFT demonstrate superior performance com-pared to their respective baselines, indicating that frequency modulation enhances adaptation even in extreme data scarcity.
In the 5-shot setting, FreqFit continues to show significant improvements. FreqFit-AdaLoRA achieves the best overall performance with 77.4% accuracy and 0.78 AUC, surpassing AdaLoRA (68.6%, 0.72 AUC) and SS-AdaLoRA (72.6%, 0.71 AUC). Likewise, FreqFit-LoRA (72.6%, 0.79 AUC) and FreqFit-BOFT (73.0%, 0.71 AUC) outperform their respective baselines, demonstrating the robustness of frequency-based adaptations.
In the 10-shot setting, FreqFit methods maintain competitive performance. While the gap between methods narrows as more labeled data becomes available, FreqFit-AdaLoRA still achieves the highest accuracy (78.6%) among all ap-proaches. Meanwhile, FreqFit-LoRA (72.8%) and FreqFit-BOFT (75.8%) sustain their improvements over standard PEFTs. The results suggest that FreqFit en-hances parameter-efficient fine-tuning by preserving essential information across tokens while mitigating the instability caused by frozen model blocks.
Overall, these results validate FreqFit as an effective enhancement for PEFT in medical imaging, particularly in low-data regimes where traditional PEFT methods struggle with token interactions.
7 Limitations
Despite its effectiveness, FreqFiT requires slightly more parameters than standard PEFT methods. While it only uses ∼ 1% fraction of full fine-tuning parameters, the additional overhead may limit its deployment in resource-restricted settings.
![image](https://lh3.googleusercontent.com/notebooklm/AKXwDQEhqZ8_fEIfDCbk03qFBBuTv4sBNrLKY5r8_fZGMBTDVfyzKMC4-K1HWZvxvTxRrT5nHmpp-eE1VnBg8azqWcyRxM0p3mBF1HE12QRx41aiLj-xbhjC_r-9qyjlLBFBVtJdbIeeYQ=w488-h98-v0?authuser=0)

FreqFiT - Frequency Strikes Back 9
Future work could explore further parameter efficiency optimizations to balance performance gains with computational cost.
8 Conclusion
In this study, we introduce FreqFiT, a novel frequency-tuning module that en-hances PEFT methods by modifying ViT frequencies, addressing overlooked tokens information. Easily integrated into existing fine-tuning approaches, Freq-FiT operates in the frequency domain, enabling models to capture subtle patterns more effectively. Extensive experiments across 2D and 3D medical imaging tasks demonstrate its effectiveness, consistently improving performances. Despite mini-mal parameter overhead, FreqFiT achieves state-of-the-art adaptation, surpassing standard PEFT methods in medical imaging.
Acknowledgments. This research was supported by the National Institutes of Health (NIH) under Award Number 5R01CA277739-03. The content is solely the responsibility of the authors and does not necessarily represent the official views of the NIH.
Disclosure of Interests. The authors have no competing interests to declare that are relevant to the content of this article.
References
1. Parnian Afshar, Shahin Heidarian, Nastaran Enshaei, Farnoosh Naderkhani, Moezedin Javad Rafiee, Anastasia Oikonomou, Faranak Babaki Fard, Kaveh Samimi, Konstantinos N Plataniotis, and Arash Mohammadi. Covid-ct-md, covid-19 com-puted tomography scan dataset applicable in machine learning and deep learning. Scientific Data, 8(1):121, 2021. 6
2. Naif Alkhunaizi, Faris Almalik, Rouqaiah Al-Refai, Muzammal Naseer, and Karthik Nandakumar. Probing the efficacy of federated parameter-efficient fine-tuning of vision transformers for medical image classification. In International Conference on Medical Image Computing and Computer-Assisted Intervention, pages 236–245. Springer, 2024. 3
3. Shoufa Chen, Chongjian Ge, Zhan Tong, Jiangliu Wang, Yibing Song, Jue Wang, and Ping Luo. Adaptformer: Adapting vision transformers for scalable visual recognition. arXiv:2205.13535, 2022. 1
4. Raman Dutt, Linus Ericsson, Pedro Sanchez, Sotirios A Tsaftaris, and Timothy Hospedales. Parameter-efficient fine-tuning for medical image analysis: The missed opportunity. arXiv preprint arXiv:2305.08252, 2023. 1, 2, 6
5. Ziqi Gao, Qichao Wang, Aochuan Chen, Zijing Liu, Bingzhe Wu, Liang Chen, and Jia Li. Parameter-efficient fine-tuning with discrete fourier transform. arXiv preprint arXiv:2405.03003, 2024. 5
6. Edward J Hu, Yelong Shen, Phillip Wallis, Zeyuan Allen-Zhu, Yuanzhi Li, Shean Wang, Lu Wang, and Weizhu Chen. Lora: Low-rank adaptation of large language models. arXiv:2106.09685, 2021. 1, 2, 5
10 Son T. Ly and Hien V. Nguyen
7. Joana Palés Huix, Adithya Raju Ganeshan, Johan Fredin Haslum, Magnus Söder-berg, Christos Matsoukas, and Kevin Smith. Are natural domain foundation models useful for medical image classification? In Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision, pages 7634–7643, 2024. 1
8. Menglin Jia, Luming Tang, Bor-Chun Chen, Claire Cardie, Serge Belongie, Bharath Hariharan, and Ser-Nam Lim. Visual prompt tuning. pages 709–727, 2022. 1
9. Ruinan Jin, Zikang Xu, Yuan Zhong, Qiongsong Yao, Qi Dou, S Kevin Zhou, and Xiaoxiao Li. Fairmedfm: fairness benchmarking for medical imaging foundation models. arXiv preprint arXiv:2407.00983, 2024. 3, 6
10. Yumin Kim, Gayoon Choi, and Seong Jae Hwang. Parameter efficient fine tuning for multi-scanner pet to pet reconstruction. In International Conference on Medical Image Computing and Computer-Assisted Intervention, pages 518–528. Springer, 2024. 1, 3
11. Oleksandr Kovalyk, Juan Morales-Sánchez, Rafael Verdú-Monedero, Inmaculada Sellés-Navarro, Ana Palazón-Cabanes, and José-Luis Sancho-Gómez. Papila: Dataset with fundus images and clinical data of both eyes of the same patient for glaucoma assessment. Scientific Data, 9(1):291, 2022. 6
12. Chenyu Lian, Hong-Yu Zhou, Yizhou Yu, and Liansheng Wang. Less could be better: Parameter-efficient fine-tuning advances medical vision foundation models. arXiv preprint arXiv:2401.12215, 2024. 2
13. Weiyang Liu, Zeju Qiu, Yao Feng, Yuliang Xiu, Yuxuan Xue, Longhui Yu, Haiwen Feng, Zhen Liu, Juyeon Heo, Songyou Peng, et al. Parameter-efficient orthogonal finetuning via butterfly factorization. arXiv preprint arXiv:2311.06243, 2023. 2, 5
14. Jun Ma and Bo Wang. Towards foundation models of biological image segmentation. Nature Methods, 20(7):953–955, 2023. 1
15. Sourab Mangrulkar, Sylvain Gugger, Lysandre Debut, Younes Belkada, Sayak Paul, and Benjamin Bossan. Peft: State-of-the-art parameter-efficient fine-tuning methods. https://github.com/huggingface/peft, 2022. 6
16. Michael Moor, Oishi Banerjee, Zahra Shakeri Hossein Abad, Harlan M Krumholz, Jure Leskovec, Eric J Topol, and Pranav Rajpurkar. Foundation models for generalist medical artificial intelligence. Nature, 616(7956):259–265, 2023. 1
17. Maxime Oquab, Timothée Darcet, Théo Moutakanni, Huy Vo, Marc Szafraniec, Vasil Khalidov, Pierre Fernandez, Daniel Haziza, Francisco Massa, Alaaeldin El-Nouby, et al. Dinov2: Learning robust visual features without supervision. arXiv preprint arXiv:2304.07193, 2023. 5, 6
18. Ronald Carl Petersen, Paul S Aisen, Laurel A Beckett, Michael C Donohue, An-thony Collins Gamst, Danielle J Harvey, CR Jack Jr, William J Jagust, Leslie M Shaw, Arthur W Toga, et al. Alzheimer’s disease neuroimaging initiative (adni) clinical characterization. Neurology, 74(3):201–209, 2010. 6
19. Julio Silva-Rodríguez, Jose Dolz, and Ismail Ben Ayed. Towards foundation models and few-shot parameter-efficient fine-tuning for volumetric organ segmentation. In International Conference on Medical Image Computing and Computer-Assisted Intervention, pages 213–224. Springer, 2023. 3
20. Hari Sowrirajan, Jingbo Yang, Andrew Y Ng, and Pranav Rajpurkar. Moco pretraining improves representation and transferability of chest x-ray models. In Medical Imaging with Deep Learning, pages 728–744. PMLR, 2021. 1
21. Philipp Tschandl, Cliff Rosendahl, and Harald Kittler. The ham10000 dataset, a large collection of multi-source dermatoscopic images of common pigmented skin lesions. Scientific data, 5(1):1–9, 2018. 6
FreqFiT - Frequency Strikes Back 11
22. Martin J Willemink, Wojciech A Koszek, Cailin Hardell, Jie Wu, Dominik Fleis-chmann, Hugh Harvey, Les R Folio, Ronald M Summers, Daniel L Rubin, and Matthew P Lungren. Preparing medical imaging data for machine learning. Radi-ology, 295(1):4–15, 2020. 1
23. Junfei Xiao, Yutong Bai, Alan Yuille, and Zongwei Zhou. Delving into masked autoencoders for multi-label thorax disease classification. In Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision, pages 3588– 3600, 2023. 5, 6
24. Qingru Zhang, Minshuo Chen, Alexander Bukharin, Nikos Karampatziakis, Pengcheng He, Yu Cheng, Weizhu Chen, and Tuo Zhao. Adalora: Adaptive budget allocation for parameter-efficient fine-tuning. arXiv preprint arXiv:2303.10512, 2023. 2, 5