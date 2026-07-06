
MIMIC-CXR-LT Dataset Overview[](https://www.google.com/url?sa=E&q=https%3A%2F%2Fwww.emergentmind.com%2F)
[Papers](https://www.google.com/url?sa=E&q=https%3A%2F%2Fwww.emergentmind.com%2F)[Videos](https://www.google.com/url?sa=E&q=https%3A%2F%2Fwww.emergentmind.com%2Fvideos)[Whiteboards](https://www.google.com/url?sa=E&q=https%3A%2F%2Fwww.emergentmind.com%2Fwhiteboards)[Open Problems](https://www.google.com/url?sa=E&q=https%3A%2F%2Fwww.emergentmind.com%2Fopen-problems)[Email Digest](https://www.google.com/url?sa=E&q=https%3A%2F%2Fwww.emergentmind.com%2Fsubscribe)[Labs](https://www.google.com/url?sa=E&q=https%3A%2F%2Fwww.emergentmind.com%2Flabs)[Pricing](https://www.google.com/url?sa=E&q=https%3A%2F%2Fwww.emergentmind.com%2Fpricing%3Futm_source%3Dnav)[Updates](https://www.google.com/url?sa=E&q=https%3A%2F%2Fupdates.emergentmind.com%2F)[Log in](https://www.google.com/url?sa=E&q=https%3A%2F%2Fwww.emergentmind.com%2Fusers%2Fsign_in)[Sign up](https://www.google.com/url?sa=E&q=https%3A%2F%2Fwww.emergentmind.com%2Fusers%2Fsign_up%3Fredirect_to%3Dhttps%253A%252F%252Fwww.emergentmind.com%252Ftopics%252Fmimic-cxr-lt-dataset)
Research Explorer
[Papers](https://www.google.com/url?sa=E&q=https%3A%2F%2Fwww.emergentmind.com%2F)
[Videos](https://www.google.com/url?sa=E&q=https%3A%2F%2Fwww.emergentmind.com%2Fvideos)
[Whiteboards](https://www.google.com/url?sa=E&q=https%3A%2F%2Fwww.emergentmind.com%2Fwhiteboards)
[Open Problems](https://www.google.com/url?sa=E&q=https%3A%2F%2Fwww.emergentmind.com%2Fopen-problems)
[Email Digest](https://www.google.com/url?sa=E&q=https%3A%2F%2Fwww.emergentmind.com%2Fsubscribe)
Labs
[AI Panorama Generator](https://www.google.com/url?sa=E&q=https%3A%2F%2Fwww.emergentmind.com%2Fpanoramas)
[Hybridarium](https://www.google.com/url?sa=E&q=https%3A%2F%2Fwww.emergentmind.com%2Fhybridarium)
[Pixel Art Bench](https://www.google.com/url?sa=E&q=https%3A%2F%2Fwww.emergentmind.com%2Fpixel-art-bench)
[Science Tweets](https://www.google.com/url?sa=E&q=https%3A%2F%2Fwww.emergentmind.com%2Fscience-tweets)
[AI Pixel Art Generator](https://www.google.com/url?sa=E&q=https%3A%2F%2Fwww.emergentmind.com%2Fpixel-art)
[All Projects](https://www.google.com/url?sa=E&q=https%3A%2F%2Fwww.emergentmind.com%2Flabs)
[Pricing](https://www.google.com/url?sa=E&q=https%3A%2F%2Fwww.emergentmind.com%2Fpricing%3Futm_source%3Dnav)[Log in](https://www.google.com/url?sa=E&q=https%3A%2F%2Fwww.emergentmind.com%2Fusers%2Fsign_in)[Sign up](https://www.google.com/url?sa=E&q=https%3A%2F%2Fwww.emergentmind.com%2Fusers%2Fsign_up%3Fredirect_to%3Dhttps%253A%252F%252Fwww.emergentmind.com%252Ftopics%252Fmimic-cxr-lt-dataset)[Discord Discord Logo Streamline Icon: https://streamlinehq.com](https://www.google.com/url?sa=E&q=https%3A%2F%2Fdiscord.gg%2FBhfTC4mTXq)
5
MIMIC-CXR-LT Dataset
Papers
Topics
Authors
Recent
[View all](https://www.google.com/url?sa=E&q=https%3A%2F%2Fwww.emergentmind.com%2Fhistory)
Search
Search
Search by paper, topic, or author
Research
Succinct overviews based on relevant paper abstracts
Deep Research Max
In-depth responses based on relevant abstracts and paper content
2000 character limit reached
Chrome Extension
[Install our Chrome Extension](https://www.google.com/url?sa=E&q=https%3A%2F%2Fchromewebstore.google.com%2Fdetail%2Femergent-mind-%25E2%2580%2594-arxiv-int%2Fhgmnadjffdiipehljmhagdgpaoiiklml)to automatically enhance arXiv.
Sponsor
[Promote your business](https://www.google.com/url?sa=E&q=https%3A%2F%2Fwww.emergentmind.com%2Fsponsorship)to millions of monthly visitors.MIMIC-CXR-LT Dataset Overview
Updated 8 December 2025
The MIMIC-CXR-LT dataset refers to a family of large-scale chest radiograph collections, derived from the MIMIC-CXR archive, explicitly curated for research in long-tailed, multi-label, and (in the most recent releases)[zero-shot disease classification](https://www.google.com/url?sa=E&q=https%3A%2F%2Fwww.emergentmind.com%2Ftopics%2Fzero-shot-disease-classification). These datasets exemplify clinically realistic imbalances, noise sources, and co-occurrence patterns, and form the basis for a range of MICCAI/ICCV/ICMI benchmarks and challenges in automated chest X-ray (CXR) interpretation. This entry reviews the technical design, label ontologies, data curation, split statistics, downstream benchmarks, and methodological consequences of the MIMIC-CXR-LT series and directly related variants.
1. Dataset Genesis, Curation, and Versions
MIMIC-CXR-LT is constructed from MIMIC-CXR-JPG (v2.0.0), a de-identified corpus of over 377,000 chest radiographs (JPEG format) acquired at Beth Israel Deaconess Medical Center (2011–2016), paired with corresponding radiology reports ([Rubin et al., 2018](https://www.google.com/url?sa=E&q=https%3A%2F%2Fwww.emergentmind.com%2Fpapers%2F1804.07839),[Holste et al., 2023](https://www.google.com/url?sa=E&q=https%3A%2F%2Fwww.emergentmind.com%2Fpapers%2F2310.16112),[Lin et al., 9 Jun 2025](https://www.google.com/url?sa=E&q=https%3A%2F%2Fwww.emergentmind.com%2Fpapers%2F2506.07984),[Lai et al., 2023](https://www.google.com/url?sa=E&q=https%3A%2F%2Fwww.emergentmind.com%2Fpapers%2F2311.17334),[Huang et al., 2024](https://www.google.com/url?sa=E&q=https%3A%2F%2Fwww.emergentmind.com%2Fpapers%2F2411.10746)). The dataset family is heterogeneous by design, reflecting evolving community best practices in handling long-tailed and multi-label disease distributions:
All dataset variants enforce patient-level splits to prevent data leakage and stratify splits to preserve the empirical long-tail.
2. Label Taxonomy and NLP Annotation Pipelines
MIMIC-CXR-LT's label ontology is built to capture both high-prevalence findings and very rare abnormalities. Annotation relies on automatic NLP methods:
In some variants (e.g., LTML-MIMIC-CXR), rule-based outputs are manually reviewed on test splits, and data-driven denoising strategies are implemented for improved rare disease[fidelity](https://www.google.com/url?sa=E&q=https%3A%2F%2Fwww.emergentmind.com%2Ftopics%2Ffidelity-alpha-precision)([Lai et al., 2023](https://www.google.com/url?sa=E&q=https%3A%2F%2Fwww.emergentmind.com%2Fpapers%2F2311.17334),[Lin et al., 9 Jun 2025](https://www.google.com/url?sa=E&q=https%3A%2F%2Fwww.emergentmind.com%2Fpapers%2F2506.07984)).
3. Data Splits, Class Distribution, and Imbalance Properties
All MIMIC-CXR-LT datasets enforce patient-level stratification. Split sizes and class structure from canonical releases are summarized below.
| Version / Split | Image Count | Label Set Size | Head Classes* | Tail Classes* |
| --- | --- | --- | --- | --- |
| CXR-LT (2023/2024) Train | 258,871 | 40/45 | 9 | 15–16 (<1%) |
| CXR-LT Dev / Test | 39,293/78,946 | 40/45 | — | — |
| Pruned MIMIC-CXR-LT | 182,380/20,360/54,268 | 19 | 9 (>10,000) | 5 (≤1,000) |
| LTML-MIMIC-CXR | 206,477 total | 39 | 13 | 12 (<1,000) |

Version / Split
Image Count
Label Set Size
Head Classes*
Tail Classes*
CXR-LT (2023/2024) Train
258,871
40/45
9
15–16 (<1%)
CXR-LT Dev / Test
39,293/78,946
40/45
—
—
Pruned MIMIC-CXR-LT
182,380/20,360/54,268
19
9 (>10,000)
5 (≤1,000)
LTML-MIMIC-CXR
206,477 total
39
13
12 (<1,000)
*Bucket definitions follow published papers: “head” (>10%), “medium” (1–10%), “tail” (<1%) prevalence ([Holste et al., 2023](https://www.google.com/url?sa=E&q=https%3A%2F%2Fwww.emergentmind.com%2Fpapers%2F2310.16112),[Lin et al., 9 Jun 2025](https://www.google.com/url?sa=E&q=https%3A%2F%2Fwww.emergentmind.com%2Fpapers%2F2506.07984),[Lai et al., 2023](https://www.google.com/url?sa=E&q=https%3A%2F%2Fwww.emergentmind.com%2Fpapers%2F2311.17334),[Huang et al., 2024](https://www.google.com/url?sa=E&q=https%3A%2F%2Fwww.emergentmind.com%2Fpapers%2F2411.10746)).
4. Preprocessing, Standardization, and Noise Handling
Image preprocessing pipelines vary by release:
Successful teams employ generative denoising models, Noisy Student self-training, and manual review to mitigate noise—reporting a near doubling in mAP on gold-standard labels versus the full noisy test ([Lin et al., 9 Jun 2025](https://www.google.com/url?sa=E&q=https%3A%2F%2Fwww.emergentmind.com%2Fpapers%2F2506.07984),[Lai et al., 2023](https://www.google.com/url?sa=E&q=https%3A%2F%2Fwww.emergentmind.com%2Fpapers%2F2311.17334)).
5. Benchmark Tasks, Metrics, and Modeling Methodologies
MIMIC-CXR-LT supports a range of research tasks, all formulated as multi-label classification:
**Metrics:**
m A P = 1 C ∑ c = 1 C A P c \mathrm{mAP} = \frac{1}{C}\sum_{c=1}^C \mathrm{AP}_c mAP= C 1  c= 1 ∑ C  AP c
where A P c \mathrm{AP}_c AP c  is the area under the precision–recall curve for class c c c ([Holste et al., 2023](https://www.google.com/url?sa=E&q=https%3A%2F%2Fwww.emergentmind.com%2Fpapers%2F2310.16112),[Lin et al., 9 Jun 2025](https://www.google.com/url?sa=E&q=https%3A%2F%2Fwww.emergentmind.com%2Fpapers%2F2506.07984)).
**Methodological Innovations:**
6. Usage Protocols, Access Control, and Practical Recommendations
Access to all MIMIC-CXR-LT variants is gated via PhysioNet; compliance with the data use agreement and prior MIMIC-CXR credentials (human subject training, IRB approval) is required ([Holste et al., 2023](https://www.google.com/url?sa=E&q=https%3A%2F%2Fwww.emergentmind.com%2Fpapers%2F2310.16112),[Huang et al., 2024](https://www.google.com/url?sa=E&q=https%3A%2F%2Fwww.emergentmind.com%2Fpapers%2F2411.10746)). Usage guidelines and best practices include:
7. Limitations, Critiques, and Prospective Directions
Known limitations span from inherent biases (age, sex missing in most public releases; ICU bias in AP vs. PA) to residual errors from NLP labeling (false negatives especially on rare classes) and lack of multimodal clinical context ([Rubin et al., 2018](https://www.google.com/url?sa=E&q=https%3A%2F%2Fwww.emergentmind.com%2Fpapers%2F1804.07839),[Huang et al., 2024](https://www.google.com/url?sa=E&q=https%3A%2F%2Fwww.emergentmind.com%2Fpapers%2F2411.10746),[Lin et al., 9 Jun 2025](https://www.google.com/url?sa=E&q=https%3A%2F%2Fwww.emergentmind.com%2Fpapers%2F2506.07984)). MIMIC-CXR-LT does not incorporate longitudinal data or non-pixel context.
Recent recommendations emphasize:
MIMIC-CXR-LT remains a pivotal open benchmark for research into real-world long-tailed, multi-label, and zero-shot medical image classification, enabling systematic development and evaluation of robust, fair, and generalizable diagnostic models ([Holste et al., 2023](https://www.google.com/url?sa=E&q=https%3A%2F%2Fwww.emergentmind.com%2Fpapers%2F2310.16112),[Lin et al., 9 Jun 2025](https://www.google.com/url?sa=E&q=https%3A%2F%2Fwww.emergentmind.com%2Fpapers%2F2506.07984),[Lai et al., 2023](https://www.google.com/url?sa=E&q=https%3A%2F%2Fwww.emergentmind.com%2Fpapers%2F2311.17334),[Huang et al., 2024](https://www.google.com/url?sa=E&q=https%3A%2F%2Fwww.emergentmind.com%2Fpapers%2F2411.10746)).
[Markdown](https://www.google.com/url?sa=E&q=https%3A%2F%2Fwww.emergentmind.com%2Fusers%2Fsign_up%3Fredirect_to%3Dhttps%253A%252F%252Fwww.emergentmind.com%252Farticles%252Fmimic-cxr-lt-dataset)[Report Issue](https://www.google.com/url?sa=E&q=https%3A%2F%2Fwww.emergentmind.com%2Fusers%2Fsign_up%3Fredirect_to%3Dhttps%253A%252F%252Fwww.emergentmind.com%252Farticles%252Fmimic-cxr-lt-dataset)[Upgrade to Chat](https://www.google.com/url?sa=E&q=https%3A%2F%2Fwww.emergentmind.com%2Fpricing%3Futm_source%3Dchat-button)
Definition Search Book Streamline Icon: https://streamlinehq.com
References (5)
1.
[Large Scale Automated Reading of Frontal and Lateral Chest X-Rays using Dual Convolutional Neural Networks](https://www.google.com/url?sa=E&q=https%3A%2F%2Fwww.emergentmind.com%2Fpapers%2F1804.07839)(2018)
2.
[Towards long-tailed, multi-label disease classification from chest X-ray: Overview of the CXR-LT challenge](https://www.google.com/url?sa=E&q=https%3A%2F%2Fwww.emergentmind.com%2Fpapers%2F2310.16112)(2023)
3.
[CXR-LT 2024: A MICCAI challenge on long-tailed, multi-label, and zero-shot disease classification from chest X-ray](https://www.google.com/url?sa=E&q=https%3A%2F%2Fwww.emergentmind.com%2Fpapers%2F2506.07984)(2025)
4.
[Long-tailed multi-label classification with noisy label of thoracic diseases from chest X-ray](https://www.google.com/url?sa=E&q=https%3A%2F%2Fwww.emergentmind.com%2Fpapers%2F2311.17334)(2023)
5.
[LTCXNet: Advancing Chest X-Ray Analysis with Solutions for Long-Tailed Multi-Label Classification and Fairness Challenges](https://www.google.com/url?sa=E&q=https%3A%2F%2Fwww.emergentmind.com%2Fpapers%2F2411.10746)(2024)
[Tune in to the WWDC26 keynote on June 8 at 10 a.m. PT. Learn more.](https://www.google.com/url?sa=E&q=https%3A%2F%2Fsrv.carbonads.net%2Fads%2Fclick%2Fx%2FGTND427YCTSDT27MCKB4YKQUFTYIT23YCTBDPZ3JCAAD4KQUC67DV2JKC6BI62JIFT7I623UCYYI4KQNCV7ITK37HEYI553ECWSDC2JECTNCYBZ52K)
[ads via Carbon](https://www.google.com/url?sa=E&q=http%3A%2F%2Fcarbonads.net%2F%3Futm_source%3Dwwwemergentmindcom%26utm_medium%3Dad_via_link%26utm_campaign%3Din_unit%26utm_term%3Dcarbon)
### Topic to Video (Beta)
No one has generated a video about this topic yet.
[Sign Up to Generate](https://www.google.com/url?sa=E&q=https%3A%2F%2Fwww.emergentmind.com%2Fusers%2Fsign_up%3Fredirect_to%3Dhttps%253A%252F%252Fwww.emergentmind.com%252Farticles%252Fmimic-cxr-lt-dataset)[All Videos](https://www.google.com/url?sa=E&q=https%3A%2F%2Fwww.emergentmind.com%2Fvideos)[Subscribe on YouTube](https://www.google.com/url?sa=E&q=https%3A%2F%2Fwww.youtube.com%2F%40EmergentMindAI%3Fsub_confirmation%3D1)
### Whiteboard
No one has generated a whiteboard explanation for this topic yet.
[Sign Up to Generate](https://www.google.com/url?sa=E&q=https%3A%2F%2Fwww.emergentmind.com%2Fusers%2Fsign_up%3Fredirect_to%3Dhttps%253A%252F%252Fwww.emergentmind.com%252Farticles%252Fmimic-cxr-lt-dataset)
### Follow Topic
Get notified by email when new papers are published related to**MIMIC-CXR-LT Dataset**.
[Sign Up to Follow Topic by Email](https://www.google.com/url?sa=E&q=https%3A%2F%2Fwww.emergentmind.com%2Fusers%2Fsign_up%3Fredirect_to%3D%252Ftopics%252Fmimic-cxr-lt-dataset)
### Continue Learning
### Related Topics
Content
[Overview](https://www.google.com/url?sa=E&q=https%3A%2F%2Fwww.emergentmind.com%2Ftopics%2Fmimic-cxr-lt-dataset%23topic-content)[References](https://www.google.com/url?sa=E&q=https%3A%2F%2Fwww.emergentmind.com%2Ftopics%2Fmimic-cxr-lt-dataset%23references)[Topic to Video](https://www.google.com/url?sa=E&q=https%3A%2F%2Fwww.emergentmind.com%2Ftopics%2Fmimic-cxr-lt-dataset%23video)[Whiteboard](https://www.google.com/url?sa=E&q=https%3A%2F%2Fwww.emergentmind.com%2Ftopics%2Fmimic-cxr-lt-dataset%23whiteboard)[Follow Topic](https://www.google.com/url?sa=E&q=https%3A%2F%2Fwww.emergentmind.com%2Ftopics%2Fmimic-cxr-lt-dataset%23follow-topic)[Continue Learning](https://www.google.com/url?sa=E&q=https%3A%2F%2Fwww.emergentmind.com%2Ftopics%2Fmimic-cxr-lt-dataset%23continue-learning)[Related Topics](https://www.google.com/url?sa=E&q=https%3A%2F%2Fwww.emergentmind.com%2Ftopics%2Fmimic-cxr-lt-dataset%23related-topics-mimic-cxr-lt-dataset)
Stay informed about trending AI papers:Subscribe
[About](https://www.google.com/url?sa=E&q=https%3A%2F%2Fwww.emergentmind.com%2Fabout)[Updates](https://www.google.com/url?sa=E&q=https%3A%2F%2Fupdates.emergentmind.com%2F)[Chrome Extension](https://www.google.com/url?sa=E&q=https%3A%2F%2Fchromewebstore.google.com%2Fdetail%2Femergent-mind-%25E2%2580%2594-arxiv-int%2Fhgmnadjffdiipehljmhagdgpaoiiklml)[Sponsorship](https://www.google.com/url?sa=E&q=https%3A%2F%2Fwww.emergentmind.com%2Fsponsorship)[RSS](https://www.google.com/url?sa=E&q=https%3A%2F%2Fwww.emergentmind.com%2Ffeeds%2Frss)[Terms](https://www.google.com/url?sa=E&q=https%3A%2F%2Fwww.emergentmind.com%2Fterms)[Privacy](https://www.google.com/url?sa=E&q=https%3A%2F%2Fwww.emergentmind.com%2Fprivacy)[Contact](https://www.google.com/url?sa=E&q=https%3A%2F%2Fwww.emergentmind.com%2Fcontact)[Twitter](https://www.google.com/url?sa=E&q=https%3A%2F%2Ftwitter.com%2FEmergentMind)[Discord](https://www.google.com/url?sa=E&q=https%3A%2F%2Fdiscord.gg%2FBhfTC4mTXq)