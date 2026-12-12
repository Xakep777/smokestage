# Fact-check of the literature report (stage-wise hand-to-mouth analysis, smoking vs look-alikes)

Checked 2026-10-15. Evidence I saved: `/private/tmp/claude-501/-Users-darynka-Desktop-Claude/5df7a124-cf8c-4310-ad62-6561fe7e63b5/scratchpad/verify/`, with subfolders `k400/`, `k700/`, `k700val/`, `hmdbsplits/`, `ava/`, `laptev/`, `epmc/`, `mpwheel/`, plus the PDF text extracts.

## 1. Checked claims

### 1a. Datasets (the claims decisions depend on)

| Claim in report | Verdict | Correct value / source |
|---|---|---|
| K400 smoking 1,105, smoking hookah 857, drinking 599, yawning 398 | CONFIRMED (totals) | Kay 2017 appendix lists them ([arXiv 1705.06950](https://arxiv.org/abs/1705.06950)). In the CVDF CSVs these are train+val+test totals. Train only: smoking 962, hookah 709, drinking 451, yawning 249 ([train.csv](https://s3.amazonaws.com/kinetics/400/annotations/train.csv)). |
| K400 hierarchy puts smoking under "head & mouth" | CONFIRMED | The group is named "head + mouth (17)". It has brushing teeth, gargling, sneezing, yawning, smoking, smoking hookah and others (Kay 2017). |
| K400 has 9 eating classes | CONFIRMED | [mmaction2 K400 map](https://raw.githubusercontent.com/open-mmlab/mmaction2/main/tools/data/kinetics/label_map_k400.txt). K400 has **no** phone-call class and **no** inhaler class. |
| K700 classes: smoking / hookah / pipe, using inhaler, yawning, brushing teeth, gargling, talking on cell phone, drinking shots, eating ×10, tasting food; no vaping; no generic "drinking" | CONFIRMED, but incomplete | [K700 map](https://raw.githubusercontent.com/open-mmlab/mmaction2/main/tools/data/kinetics/label_map_k700.txt). The report **missed "sipping cup"**, which is the real drinking look-alike (868 clips). It also missed chewing gum, licking, putting on lipstick, coughing, blowing nose, looking at phone and whistling. There is no nail-biting class ("cutting nails" and "doing nails" are not nail-biting). |
| HMDB51: smoke vs drink, eat, chew, brush_hair | CONFIRMED, with a nuance | Clips from the official split lists: smoke 109, drink 164, eat 108, chew 109 (70 train / 30 test per class in split 1) ([HF mirror splits](https://huggingface.co/datasets/MichiganNLP/hmdb)). brush_hair is a hand-to-head action, not hand-to-mouth, so it is a weak look-alike. |
| HMDB51 download | CORRECTED (not in report) | The old serre-lab .rar URL now redirects to the lab homepage. The new page is [serre.lab.brown.edu/hmdb51.html](https://serre.lab.brown.edu/hmdb51.html): about 2 GB, **CC BY 4.0**. Its Google Drive links returned **HTTP 404** to curl today, possibly an access restriction. The mirror [MichiganNLP/hmdb](https://huggingface.co/datasets/MichiganNLP/hmdb) is live: `hmdb51_org.zip` is 4.25 GB, CC BY 4.0, whole archive only, with no per-class download. |
| Stanford-40: smoking 241, drinking 256, phoning 259, brushing teeth 200, blowing bubbles 259, applauding 284 | CONFIRMED | Yao 2011 Table 4 ([PDF](https://people.csail.mit.edu/khosla/papers/iccv2011_yao_full.pdf)). The zip is live over **http only**, 305 MB ([link](http://vision.stanford.edu/Datasets/Stanford40_JPEGImages.zip)); the https certificate does not match. These are still images, not video. |
| Mimetics: 713 clips, 50 classes, includes smoking/drinking/brushing teeth/eating cake/ice cream; top-1 8.6% (3D-ResNeXt-101) vs 14.2% SIP-Net vs 12.6% ST-GCN | CONFIRMED | [ar5iv 1912.07249](https://ar5iv.labs.arxiv.org/html/1912.07249). It is test-only and distributed as YouTube URLs, so clips will go missing over time. [Project page](https://europe.naverlabs.com/research/computer-vision/mimetics/) is live. |
| OREBA: 202 recordings, 180 people, 9,069 gestures, 24/30 fps, no sub-phase labels, SlowFast F1 0.853, CNN-LSTM 0.852, gesture 2.32 / 2.36 s, serving 9.92 s | CONFIRMED | [ar5iv 2007.15831](https://ar5iv.labs.arxiv.org/html/2007.15831). The report missed that it is **available only on request to academic groups, under a data-sharing agreement**, so it is not freely downloadable. |
| Mendeley Smoker Detection Dataset (listed as UNVERIFIED) | CONFIRMED | [DataCite 10.17632/j45dj8bgfc.1](https://data.mendeley.com/datasets/j45dj8bgfc/1): Ali Khan 2022, 1,120 images (560/560), CC BY 4.0. This is the Khan 2022 dataset, images only. |

### 1b. Literature numbers

| Claim in report | Verdict | Correct value / source |
|---|---|---|
| RisQ: ascending / stationary / descending stages, 34 features, 95.74% accuracy, precision 0.91, recall 0.81; 326.21 ± 19.65 s sessions; 369 puffs in 17 sessions; Fig. 1 dwell description | CORRECTED (minor) | [PMC4682919](https://pmc.ncbi.nlm.nih.gov/articles/PMC4682919). The 95.74 / 0.91 / 0.81 figures are for the **CRF** model; RF alone reached 93.00%, P 0.72, R 0.81. "34" is the sum of Table 1, not a number stated in the text. Bite-Counter smoking precision is 0.05. |
| puffMarker: R 96.9%, P 87.5%, FPR 1.1%; 14.75 ± 1 and 6.67 ± 2.5 puffs; IPI 28 ± 18.6 s; 3–7 s window (Marian); <0.8 s / >5 s rejection; respiration 3–6 s; eating lacks deep inhalation | CONFIRMED | [PMC4631252](https://pmc.ncbi.nlm.nih.gov/articles/PMC4631252/). The report's saved copy `research/epmc/PMC4631252.xml` is an HTTP 500 error file, so the full text was not saved; I confirmed the values directly on the PMC page. |
| Lopez-Meyer: 3.78 s (5.42) vs 6.82 s (21.08); 81.0% vs 49.3%; 8–16 puffs | CONFIRMED | [PMC3664461](https://pmc.ncbi.nlm.nih.gov/articles/PMC3664461/). Pages are 41–49. The 8–16 figure is from ref. 5 (Zacny & Stitzer 1996). |
| Blank 2009 Table 2: puff 1.9 (0.8) / 2.1 (0.7) s; IPI 18.3 / 17.8 / 18.3 s pooled; 9.2 / 9.9 puffs; CReSS 1.7 / 2.0 s; frame-by-frame video coding | CONFIRMED | [PMC2699933](https://pmc.ncbi.nlm.nih.gov/articles/PMC2699933/) |
| Alt Murphy 2006: 1.21 / 1.15 / 1.71 / 1.77 / 1.00 / 6.84 s; peak velocity 273 vs 551 mm/s; 2% / 5% velocity thresholds; elbow-extension boundaries | CONFIRMED | Europe PMC full text PMC1562432 (Table 1 phase definitions, Table 2). "Back transport" includes putting the glass on the table, so it is not purely "hand lowers". |
| Odhiambo: hand-to-lip and hand-off-lip about 0.8 s (~20 samples); hold longer and variable; grammar 0.5–3 s; "CSCI 2019" | CONFIRMED | [arXiv 2001.02101](https://arxiv.org/abs/2001.02101), PDF text |
| Senyurek 2019: F1 0.81 lab → 0.49 free-living; lighter 0.89 → 0.91; 35 smokers | CORRECTED (wording) | The abstract says "the **accuracy** dropped to 0.49" (free-living, 295 cigarettes). It is published in BSPC 51:106–112 ([DOI](https://doi.org/10.1016/j.bspc.2019.01.026)). |
| Sense2Quit: F1 67.06 → 97.52, 15 confounders | CONFIRMED | Europe PMC PMC12134699. JMIR 27:e67186. |
| Khan 2022: 96.87 / 97.32 / 96.46; 1,120 images; NotSmoking includes drinking water, coughing, inhaler | CONFIRMED | Europe PMC PMC8839928 |
| Yan 2022: 98.59% (day) / 98.6% (night); 117,410 + 60,480 images; "similar posture"; "intersect" | CONFIRMED | Europe PMC PMC8955459 |
| Chien 2020: P 97%, R 98%, 96% day / 85% night, 5,500 images, YOLOv2 | CONFIRMED | [PDF](https://www.ee.nchu.edu.tw/Pic/Writings/4175_20200318051129839.pdf) |
| Jiang 2022: AlphaPose + RetinaFace, distance / angle / time cycle, YOLOv4, "rhythmic and cyclical", no number | CONFIRMED | The abstract is in the page's meta tags ([page](https://jsnu.magtech.com.cn/EN/10.15983/j.cnki.jsnu.2022111)). The DOI is a ChinaDOI DOI, not Crossref; it resolves via chndoi.org. |
| Fernandes 2025: F1 88% (decision fusion), 85% (RTFVNet); eating / smoking / non-gesture | CONFIRMED, with a nuance | [AAAI](https://ojs.aaai.org/index.php/AAAI/article/view/35254). The abstract only says wearable RGB-thermal cameras "are being employed"; it does not explicitly say the authors' own footage came from a wearable camera. |
| Wu 2010: colour ratio histogram, GMM, HMM, no accuracy figure | CONFIRMED | The abstract on the [NTOU record](https://scholars.ntou.edu.tw/handle/123456789/24754?mode=full) writes "HHM" (typo). Crossref gives ICPR 2010, pp. 4344–4347. |
| Rouast & Adam 2020: 102 participants, F1 0.858, appearance > motion | CONFIRMED | [arXiv 1909.10695](https://arxiv.org/abs/1909.10695) |
| Kyritsis 2019: F1 0.913 LOSO, five micromovements | CONFIRMED | Europe PMC abstract. 21 meals, 12 subjects. |
| Dong 2009: ±10°/s, 2 s, 91%, 10 subjects | CONFIRMED | [PDF](https://cecas.clemson.edu/~ahoover/bite-counter/BIBM09.pdf). The 2 s is the value "in our figure", a tunable parameter. |
| Wang 2025 EMBC: eat 86.18%, drink 74.84%; DOI 10.1109/EMBC58623.2025.11252830 | CONFIRMED | [arXiv 2504.10635](https://arxiv.org/abs/2504.10635) and Crossref |
| Huang 2018: motion effect "6% UCF101 / 5% Kinetics" | CONFIRMED, with a nuance | The abstract says the estimate is tightened from 25% → 6% (UCF101) and 15% → 5% (Kinetics) ([mlanthology](https://mlanthology.org/cvpr/2018/huang2018cvpr-makes/)). |
| Schindler 2008: 5–7 frames ≈ full video | CONFIRMED | [mlanthology](https://mlanthology.org/cvpr/2008/schindler2008cvpr-action) |
| Price & Damen ESV: linear in frames, compared with Grad-CAM and IG on TSN/TRN | CONFIRMED | The abstract also says the experiments were on Something-Something. Crossref dates the LNCS volume 2021, pp. 480–497. |
| Pellano 2024: stability more dependable than faithfulness | CONFIRMED | [arXiv 2402.12790](https://arxiv.org/abs/2402.12790) |
| Bibliographic metadata of all other references (Yao, Kuehne, Kay, RisQ, puffMarker, Lopez-Meyer, Das, Blank, Rouast ×2, OREBA DOI 10.1109/ACCESS.2020.3026965, Kyritsis 2019/2021, Dong, Alt Murphy, Bobick, Kita, Wang 2015, MS-TCN, Ding, Stergiou, Mimetics IJCV, Sevilla-Lara, Zeiler, Madeo, Imtiaz, Pundhir CCIS) | CONFIRMED | Crossref API: titles, first authors, years and pages match. All 23 arXiv IDs match title and authors (arXiv API). Satkin & Hebert, ECCV 2010, pp. 536–548, confirmed on the [CMU page](https://publications.ri.cmu.edu/modeling-the-temporal-extent-of-actions). |
| UNVERIFIED items: Zhao 2022, Khan 2025 ESWA, Lin 2016, Fod 2002, Amft 2005 | Metadata CONFIRMED, content not checked | All DOIs resolve. Khan 2025 is [10.1016/j.eswa.2024.126208](https://doi.org/10.1016/j.eswa.2024.126208). The Computer Applications 2021 DOI returns 404 at the doi.org handle API, so it stays UNVERIFIED. |
| Design note: "a 16–32-frame clip (0.5–2 s) can contain at most one stage of one puff" | CORRECTED | A 2 s window can hold the raise (~0.8 s) plus part of the hold (~1.9 s), so up to about two stages. A whole puff (raise + hold + lower) is about 3.5 s. The conclusion that repetitions need a 20–60 s window still holds. |

## 2. Gaps in the report that change the recommendation

1. **K700-2020 can be downloaded one class at a time from CVDF S3, and every link I sampled is live.** The train set is 700 tar.gz files, one per class (`k700_train_NNN.tar.gz`, NNN = line number in the K700 label map). The validation set is also one tar per class.
   - Sizes I measured:

     | Class | Size |
     |---|---|
     | smoking | 483 MB |
     | smoking hookah | 730 MB |
     | smoking pipe | 786 MB |
     | using inhaler | 517 MB |
     | sipping cup | 834 MB |
     | drinking shots | 711 MB |
     | talking on cell phone | 676 MB |
     | yawning | 524 MB |
     | brushing teeth | 894 MB |
     | gargling | 599 MB |
     | chewing gum | 512 MB |
     | putting on lipstick | 713 MB |
     | coughing | 489 MB |
     | eating × | 0.6–1.1 GB each |
     | validation smoking | 44 MB |

   - I downloaded the validation smoking tar: it holds all 48 annotated clips, so the CVDF copy does not suffer YouTube link loss.
   - By contrast, the **K400 mirror is 242 mixed-class parts** (part_0 = 1.63 GB), so you cannot download just the classes you need.
   - Sources: [train path list](https://s3.amazonaws.com/kinetics/700_2020/train/k700_2020_train_path.txt), [K700_2020_readme](http://s3.amazonaws.com/kinetics/700_2020/K700_2020_readme.txt).

2. **Critical leakage risk.** **537 of 581** K700-2020 train "smoking" clips and **38 of 48** validation clips are K400 *train* clips with the same label. Only **54 of 629** K700-2020 smoking clips are outside K400 train (computed from the CVDF CSVs). Other classes overlap less: brushing teeth has only 159/1027 clean clips and eating spaghetti 140/1033, while sipping cup, using inhaler and talking on cell phone are almost entirely clean. CVDF's README itself warns that train/test across Kinetics versions is unsafe. So any backbone with *supervised* K400 pretraining has already seen most of the smoking test clips with their labels:
   - torchvision r3d / r2plus1d
   - X3D / SlowFast K400
   - `MCG-NJU/videomae-*-finetuned-kinetics`
   - `facebook/timesformer-base-finetuned-k400`

   Its "smoking vs X" scores and stage-masking drops will be inflated. The report says nothing about this.

3. **No public video set gives several puffs per sample.**
   - Kinetics clips are exactly 10 s (all 581 smoking clips). With inter-puff intervals of 18–28 s, a clip holds about one puff at most.
   - AVA v2.2 has a "smoke" class (id 54; in the 60-class eval list). It has 2,991 train labels over 102 movies and 707 val labels over 30 movies. But continuous smoke runs for one person have a **median of 2 s, and only 7 train runs are 20 s or longer** (my computation; [ava_v2.2.zip](https://s3.amazonaws.com/ava-dataset/annotations/ava_v2.2.zip)). Movies are about 0.8 GB each.
   - So the "several short puffs vs one sip" repetition feature **cannot be trained or tested on public data**. It needs the student's own long recordings, or it should be dropped from the measured claims.

4. **No public vaping or nail-biting video class.** Neither appears in the Kinetics-400/600/700 or HMDB51 label maps, and my search found none ([search result: Roboflow image sets only](https://universe.roboflow.com/wqr/vape-ajqyq)). These two look-alikes need the student's own clips or should be left out.

5. **Laptev & Pérez 2007 "Coffee and Cigarettes" (drinking vs smoking, ICCV, DOI 10.1109/ICCV.2007.4409105) was missed.** It is the classic video benchmark for exactly this confusion. However, only space-time annotations are distributed ([download page](https://www.di.ens.fr/~laptev/download.html), zip live). The videos are commercial DVDs, so it is only usable as related work.

6. **Model and tooling facts the report does not cover.**

   **Weight licences**
   - VideoMAE and TimeSformer weights on Hugging Face are **CC BY-NC 4.0**: free for a thesis, not for commercial use ([HF API](https://huggingface.co/MCG-NJU/videomae-base)).
   - The ultralytics package is **AGPL-3.0**.

   **Installation on macOS arm64 / Python 3.12** (from the [PyPI JSON](https://pypi.org/pypi/mediapipe/json))
   - **mediapipe 1.1.1** (2026-10-14) has a py3 macOS arm64 wheel, but contains **no legacy `mp.solutions` API**. I listed the wheel: it only has the Tasks API (HandLandmarker, PoseLandmarker, HolisticLandmarker, FaceLandmarker), and the `.task` model files must be downloaded once.
   - Code written for `mp.solutions.holistic` needs the older 0.10.21 (cp312 universal2 wheel exists). That 0.10.21 still contains `solutions` is UNVERIFIED.
   - **pytorchvideo 0.1.5 (2022) is sdist-only.** mmcv 2.2.0 is sdist-only, so expect build trouble on M4.
   - torch 2.14.1, torchvision 0.29.1, onnxruntime 1.31.0 and av 19.0.1 have cp312 macOS arm64 wheels.
   - rtmlib, captum, transformers and ultralytics are pure-Python.

   **Weight URLs** (all live)
   - `yolo11n-pose.pt` (6.3 MB)
   - torchvision `r2plus1d_18` (126 MB) and `r3d_18` (134 MB)
   - pytorchvideo `X3D_XS` / `X3D_S` (31 MB)

   **MPS**
   - I could not run an MPS Conv3d test: torch is not installed on this Mac. That claim is UNVERIFIED.

7. **Kinetics licence.** The CC BY 4.0 licence for the annotations is stated only by a secondary source ([UW Hyak page](https://hyak.uw.edu/docs/data-commons/kinetics)); I could not find it on a primary page. The videos remain YouTube uploaders' content. Treat the licence as UNVERIFIED-primary and use the clips for research only.

## 3. Corrected final recommendation

- **Main data: K700-2020 from the CVDF per-class tars.** Use smoking (plus hookah and pipe as auxiliary) against sipping cup, drinking shots, using inhaler, talking on cell phone, yawning, eating (pick 2–3 eating classes), brushing teeth, gargling and chewing gum. Download about 10–12 class tars, roughly 6–9 GB; each tar has at most about 980 clips.
- **Fix the leakage before anything else.** Either use backbones with **no supervised K400 pretraining** (ImageNet-initialised 2D+temporal models, or skeleton models trained from scratch), or, if K400-pretrained X3D or R(2+1)D is used, build test splits only from clips whose `youtube_id` is not in K400 `train.csv`. Only 54 clean smoking clips exist, so report this limitation and also evaluate cross-dataset on **HMDB51 smoke (109) vs drink (164) / eat (108) / chew (109)**, which does not overlap with Kinetics. HMDB51 comes from the HF mirror, 4.25 GB, CC BY 4.0.
- **Pose-first pipeline.** Use YOLO11-pose or RTMPose (rtmlib/ONNX) for the body, plus MediaPipe Tasks HandLandmarker/FaceLandmarker for fingertips and lips. Compute the hand–mouth distance curve d(t), segment it into raise / hold / lower with Alt-Murphy-style velocity-percentage thresholds or ZVC, and validate on about 100–200 manually stage-annotated clips. MS-TCN is optional.
- **Restate the stage features** to what 10-s clips support: raise duration and speed, hold duration (Blank: about 1.9–2.1 s for a puff vs Alt Murphy: about 1.7 s for drinking from a glass, so hold *duration alone* will separate poorly), lower speed, peak closeness, wrist orientation during the hold, and post-hold visible exhale (a binary or appearance cue). Count repetitions only on the student's own long recordings, and present them as a separate small experiment, not a public-dataset result.
- **Networks to train.** (a) A light skeleton network (ST-GCN or a GRU on keypoints) trained from scratch. (b) One 3D CNN, X3D-XS or R(2+1)D-18, fine-tuned per pair or as a multi-class model. Both are feasible within about 10 h on an M4. VideoMAE/TimeSformer are fine for a thesis but CC BY-NC, and the K400-finetuned versions carry the same leakage problem.
- **Stage significance.** Mask one stage at a time in d(t), the skeleton and the RGB frames, using three replacement strategies (hold last pose, interpolate, cut and resample). Measure the drop in pairwise AUC/F1 for smoking vs each look-alike, and report how stable the ranking is across strategies (Pellano 2024). Add ESV (Price & Damen) as a reference attribution method.
- **Scope honestly.** Drop vaping and nail-biting from the quantitative claims, or add the student's own clips for them, since no public video class exists. Keep Mimetics (smoking/drinking/brushing teeth, 713 clips) as an optional out-of-context test, noting that its YouTube links decay.
- **Novelty wording stays as in the report:** wearable precedents RisQ (CRF 95.74%), Odhiambo and puffMarker. The new part is automatic video-pose stage segmentation plus per-look-alike stage-masking significance, "in the reviewed literature".
- **Environment.** Python 3.12 with torch 2.14.1 MPS. Avoid mmcv/mmaction2 and pytorchvideo installs; load X3D weights directly from the fbaipublicfiles `.pyth` files. Pin MediaPipe to the Tasks API (1.1.x), and download all `.task`, `.pt` and `.pth` weights once for offline use. Check MPS Conv3d support at runtime with a CPU fallback, because it is unverified.