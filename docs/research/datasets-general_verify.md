# Fact-check of the "datasets-general" report

I opened every source below myself on 2026-10-15. Files are in `/private/tmp/claude-501/-Users-darynka-Desktop-Claude/5df7a124-cf8c-4310-ad62-6561fe7e63b5/scratchpad/verify/`, and the scripts that produced the numbers are in `scripts/` there (`kcount.py`, `avacount.py`, `misc_count.py`, `probe.py`, `mps_test.py`). I re-downloaded the annotations and counted them independently. I did not reuse the other agent's files. The MPS tests ran in the existing `~/Desktop/Claude/magisterska-program/.venv` (Python 3.12.15, torch 2.14.1, torchvision 0.29.1, arm64 M4). Nothing was installed.

## 1. Checked claims

| # | Claim in the report | Verdict | Correct value and source |
|---|---|---|---|
| 1 | K400, K600 and K700-2020 annotation CSVs exist at `s3.amazonaws.com/kinetics/{400,600,700_2020}/annotations/{train,val,test}.csv`, plus K600 `train.txt` and `val.txt` | CONFIRMED | All return HTTP 200, anonymous access (https://github.com/cvdfoundation/kinetics-dataset) |
| 2 | K400 test CSV has labels; K600 and K700 test CSVs do not | CONFIRMED | Checked the CSV headers |
| 3 | K400 has 242 / 20 / 39 part tars, not grouped by class; 370.3 / 30.4 / 56.1 GB | CONFIRMED | Path lists `k400_{train,val,test}_path.txt`; HEAD sums 370.3 / 30.4 / 56.1 GB; http://s3.amazonaws.com/kinetics/400/readme.md |
| 4 | K600 has one tar per class; `smoking.tar.gz` is 896,241,437 bytes | CONFIRMED | http://s3.amazonaws.com/kinetics/600/readme.md; HEAD 200, exactly 896,241,437 |
| 5 | The GitHub README marks K600 `train.csv` as incomplete | CONFIRMED, with a note | The README marks both `train.csv` **and `val.csv`** "(incomplete)". The S3 readme does not say this (https://github.com/cvdfoundation/kinetics-dataset) |
| 6 | K700 tar `NNN` is the 1-based index of the class in alphabetical order (001 abseiling, 541 sipping cup, 559 smoking, 561 smoking pipe, 609 talking on cell phone, 657 using inhaler, 698 yawning) | CONFIRMED | Read the first tar header of each archive through an HTTP range request; also checked val 559 = smoking |
| 7 | K700-2020: 603 GB train / 48 GB val / 59 GB test; downloaded Sept 2020 | CONFIRMED as quoted, with a note | The readme says this (http://s3.amazonaws.com/kinetics/700_2020/K700_2020_readme.txt), but HEAD over the 700 train tars sums to **733.1 GB** |
| 8 | K700-2020 has "≥705 clips per class" | CONFIRMED | Table 1 of arXiv:2010.10864 gives a minimum of 705. The abstract says "at least 700" (https://ar5iv.labs.arxiv.org/html/2010.10864) |
| 9 | K600 removed overlapping classes such as "drinking" | CONFIRMED | Section 3 of arXiv:1808.01340 (https://ar5iv.labs.arxiv.org/html/1808.01340) |
| 10 | Every per-class count in table 1.2: K400 tr/val/test, K600 csv, K700 tr/val, and the K600 `.txt` footnote (smoking 990/49, smoking pipe 684/50, sipping cup 739/49) | CONFIRMED (all 37 rows) | Recounted from the CSVs and `.txt` files with `kcount.py` |
| 11 | No vaping, e-cigarette, nail-biting or "biting" class; no "drinking" after K400 | CONFIRMED | Keyword search over all Kinetics labels. Only `cutting nails` and `doing nails` exist |
| 12 | K400 train ∩ K700 val = 349 clips (340 with the same segment). By class: filling eyebrows 45, cooking chicken 41, smoking 38, pushing cart 26 | CONFIRMED | Counted by YouTube ID. Golf putting also has 26 |
| 13 | 38 of 48 K700-val smoking clips are K400-train smoking clips with the identical segment; 30 are also in K600 train | CONFIRMED | `kcount.py` |
| 14 | 0 overlap for the other 9 look-alike K700-val classes; K400 val ∩ K700 train = 13,908 / 19,906; K400 test ∩ K700 train = 23,806, ∩ K700 val = 4,275 | CONFIRMED | `kcount.py` |
| 15 | "Unseen pool" table (smoking 1144 / 386 / 64 / 341, and the other 14 rows) | CONFIRMED (every cell) | `kcount.py` |
| 16 | Only 11 of 962 K400-train smoking clips have `is_cc=1` | CONFIRMED | |
| 17 | Core 12 classes total 18.5 GB (K600 + K700, train + val) | CONFIRMED | HEAD sum 18.53 GB, 48 URLs, all 200 |
| 18 | The 9 optional classes total 13.6 GB | **CORRECTED** | **11.99 GB** (HEAD sum of 34 URLs) |
| 19 | K600 `chewing gum` train tar is 0.05 GB although 629 files are listed, so probably broken | CONFIRMED (strengthened) | 54.2 MB. Clips at the start of the tar are 0.16–1.8 MB each, so it holds roughly 60 clips. It is the **only** suspicious tar among all 1,300 K600 and K700 train tars (size ÷ listed clips < 25% of the median 1.3–1.4 MB per clip) |
| 20 | Clips are 10 s, variable resolution and frame rate; 360p typical; 6–30 fps; one clip 5.8 s; full fps distribution UNVERIFIED | CONFIRMED and **extended** | My sample: 66 decodable clips from the first 10 MB of 5 tars (K600 smoking; K700 smoking, sipping cup and using inhaler train; K700 smoking val). 4 of 66 (6%) are below 15 fps (6–11 fps). 10 of 66 (15%) are shorter than 9 s, as short as 1.4 s. Heights range from 240 to 1080, mostly 360 |
| 21 | HF mirrors `kiyoonkim/kinetics-400-targz` (a copy of the part tars) and `mteb/kinetics-400` (3,973 / 3,995 clips, 14.4 GB) | CONFIRMED | HF API: 467.3 GB / 307 files, and 14.4 GB respectively |
| 22 | Kinetics annotations are CC BY 4.0 by Google | CONFIRMED, secondary source only | https://hyak.uw.edu/docs/resources/data-commons/kinetics. I found no primary licence text |
| 23 | CVDF hosting terms unknown; cvdfoundation.org fails TLS | CONFIRMED | Certificate name mismatch. The page has no terms of use |
| 24 | AVA class IDs: answer phone 15, drink 27, eat 29, smoke 54, text/look at cellphone 57; all in the 60-class subset | CONFIRMED | `ava_action_list_v2.2_for_activitynet_2019.pbtxt` in https://s3.amazonaws.com/ava-dataset/annotations/ava_v2.2.zip |
| 25 | AVA has 430 videos (235 / 64 / 131), 15 minutes annotated at 1 s intervals, CC BY 4.0 | CONFIRMED | https://sites.research.google/gr/ava/download/ |
| 26 | AVA box / keyframe / movie counts (all 10 cells) | CONFIRMED | `avacount.py` |
| 27 | 132 movies with "smoke" boxes = 75.5 GB; top-12 movies = 6.1 GB, holding 1,492 smoke / 181 drink / 241 eat / 313 phone boxes | CONFIRMED | HEAD 75.50 GB and 6.07 GB, all 200. The 313 phone boxes are all "answer phone"; there are also 8 "text" boxes |
| 28 | AVA-Kinetics: "smoke" in 263 train / 115 val videos (hookah 93 / pipe 62 / smoking 40; pipe 36 / hookah 30 / smoking 25); drink 1,064 / 209; eat 1,531 / 600; test labels not public | CONFIRMED | `avacount.py`; README inside `ava_kinetics_v1_0.tar.gz` |
| 29 | HMDB51 is CC BY 4.0 with 6,849 clips; the Google Drive links return 404; the old `.rar` URL redirects to the lab home page | CONFIRMED | https://serre.lab.brown.edu/hmdb51.html. All 3 Drive IDs return 404 on both `uc` and `/view` |
| 30 | HMDB51 class counts: smoke 109 (43.8 MB), drink 164, eat 108, chew 109, talk 120, laugh 128, smile 102, kiss 102. `jili5044/hmdb51.zip` is 2.12 GB | CONFIRMED | HF API (https://huggingface.co/datasets/CVML-TueAI/HMDB51). Note that the `jili5044` mirror has licence tag "other" |
| 31 | HMDB51 split 1: only some values verified, the rest UNVERIFIED | **Now CONFIRMED** | All 8 classes are exactly **70 train / 30 test**. Unused clips: smoke 9, drink 64. Parsed from `data/split1-*.parquet`, 6,766 rows |
| 32 | NTU 60/120: no smoking class; A-numbers listed; 56,880 / 114,480 samples; skeletons 5.8 (+4.5) GB; RGB 136 (+124) GB; 302 / 535 missing skeletons; registration, Release Agreement, academic use only | CONFIRMED | https://github.com/shahroudy/NTURGB-D; https://rose1.ntu.edu.sg/dataset/actionRecognition/ |
| 33 | Charades: 3 of 7,985 train videos mention smoking; segment counts for c106 / c156 / c065 / c129 / c153 / c019; `Charades_v1_480.zip` is 16.3 GB; non-commercial licence | CONFIRMED | `misc_count.py`; HEAD 16,339,546,533 bytes |
| 34 | UCF101 split 1: ApplyLipstick 82/32, BrushingTeeth 95/36, ShavingBeard 118/43, PlayingFlute 107/48; `.rar` is 6.93 GB | CONFIRMED | |
| 35 | ActivityNet 1.3 video counts (7 classes); smoking 128 segments, median 14.3 s; coffee median 5.3 s; request form for videos | CONFIRMED | My smoking median is 14.2 s, a rounding difference. Form: "fill in this request form to have a 7-day-access" (http://activity-net.org/download.html) |
| 36 | HACS smoking clips: 2,898 positive / 77 val / 4,636 negative; segments 1,052 / 144; drinking beer, drinking coffee and brushing teeth counts | CONFIRMED | `HACS_v1.1.1.zip`; videos only via YouTube script or form (https://github.com/hangzhaomit/HACS-dataset) |
| 37 | Moments in Time v2 has 305 classes including smoking, drinking, etc.; v1 has 802,264 train clips, 500–5,000 per class, 100 val per class, 3 s; access by form | CONFIRMED | https://raw.githubusercontent.com/zhoubolei/moments_models/master/category_momentsv2.txt; arXiv:1801.03150 (Monfort et al. 2018); https://mmaction2.readthedocs.io/en/latest/dataset_zoo/mit.html |
| 38 | SSv2 has 174 templates and none about the mouth; EPIC-Kitchens-100 "eat" 143/19 and "drink" 53/6; no smoking | CONFIRMED | EPIC counts are by **verb_class**, which groups bite, chew, lick, taste, etc. The literal verb "eat" is only 78/4 |
| 39 | UAV-Human has a "smoking" class among 155; 67,428 sequences | CONFIRMED, with a note | The class is **A125 "smoke"** (https://github.com/SUTDCV/UAV-Human). Access terms are still UNVERIFIED because the site is rendered by JavaScript |
| 40 | Paper references: arXiv 2010.10864 (Smaira et al. 2020), 1808.01340 (Carreira et al. 2018), 1801.03150 (Monfort et al. 2018), 1801.04264 (Sultani et al. 2018), 2104.00946 (Li et al. 2021) | CONFIRMED | Titles and authors checked through the arXiv API |
| 41 | PyTorchVideo K400 models X3D-XS/S/M/L, SlowFast-R50, R(2+1)D-R50 and MViT-B | CONFIRMED | Listed in model_zoo.md; all weight URLs at `dl.fbaipublicfiles.com/pytorchvideo/model_zoo/kinetics/*.pyth` return 200 (X3D-S 30.8 MB, SlowFast-R50 277 MB). Code licence is Apache-2.0 |
| 42 | `MCG-NJU/videomae-base-finetuned-kinetics` and `facebook/timesformer-base-finetuned-k400` are CC-BY-NC-4.0; the TimeSformer K600 variant exists | CONFIRMED | HF API tags. None of them are gated |

## 2. Gaps in the report that change the recommendation

1. **A 10-second clip rarely contains a second puff, so "several short puffs" mostly cannot be counted in Kinetics.**
   - Video observation of 38 smokers measured a puff duration of 2.75 ± 1.86 s and an inter-puff interval of **12.16 ± 8.24 s** (Belsare et al., IEEE TBME 2020, doi:10.1109/TBME.2019.2958843, https://pmc.ncbi.nlm.nih.gov/articles/PMC7392171/).
   - A Kinetics clip is 10 s, and 15% of my sample was shorter than 9 s. Most smoking clips therefore show at most one hand-to-mouth cycle, and the exhale is often cut off.
   - The **repetition and rhythm** feature can only be measured on long continuous footage. Among the reviewed datasets that means AVA's 15-minute windows.
   - Within Kinetics, the method should rely on the **within-cycle** stage features: raise, hold, lower and exhale durations.
2. **No dataset has stage-level ground truth.** Validating automatic stage segmentation requires hand-labelling stage boundaries on a subset. A realistic size is about 150–300 clips across smoking, sipping, eating and inhaler. This must go into the time budget.
3. **The "first time" novelty claim conflicts with prior art.**
   - Wrist-IMU work already segments hand-to-mouth gestures and separates smoking from eating and drinking (Parate et al., "RisQ", MobiSys 2014, doi:10.1145/2594368.2594379).
   - Respiration-sensor work already splits a puff into puff, smoke-hold and inhale-exhale phases (Belsare et al. 2020).
   - Video work already separated drinking from smoking in films (Laptev & Pérez, "Retrieving actions in movies", ICCV 2007, doi:10.1109/ICCV.2007.4409105). Its annotations are at https://www.di.ens.fr/~laptev/download.html; the films themselves are not distributed.
   - So the claim must be narrowed: first for **video, pose-based neural** differentiation, with stage significance measured by **temporal masking**.
4. **The PyTorchVideo PyPI package is partly broken with the current torchvision.**
   - `pytorchvideo` 0.1.5 is the last PyPI release (sdist only, 2022-01-20, https://pypi.org/project/pytorchvideo/).
   - Its `transforms/augmentations.py` imports `torchvision.transforms.functional_tensor`. That module does not exist in torchvision 0.29.1; I got `ModuleNotFoundError` locally.
   - `pytorchvideo.models` itself does not import it, but it does need `fvcore`, which is a 2022 sdist.
   - The report missed **torchvision's built-in K400 video models**. These are R(2+1)D-18 (67.5% top-1), R3D-18, MC3-18, S3D (68.4%), MViT-V1-B (78.5%), MViT-V2-S (80.8%) and Swin3D-T/S/B, with weights at `download.pytorch.org/models/...`. They need no extra dependencies.
5. **MPS status, tested on torch 2.14.1 on this M4:**
   - Forward and backward passes work for Conv3d (including grouped), MaxPool3d, AvgPool3d, AdaptiveAvgPool3d(1) and BatchNorm3d.
   - Forward and backward passes also work for torchvision r2plus1d_18, r3d_18, s3d, mvit_v2_s and swin3d_t.
   - **`aten::_adaptive_avg_pool3d` with output ≠ 1 raises NotImplementedError.** Avoid it, or set `PYTORCH_ENABLE_MPS_FALLBACK=1`.
   - Swin3D warns that padding over more than 3 dimensions falls back to a slower path.
   - I did not run a full PyTorchVideo X3D, because that would have required installing fvcore.
6. **Video decoding on this Mac:**
   - `decord` has no macOS arm64 wheel (sdist only, 2021), and `eva-decord` has no cp312 arm64 wheel. Many VideoMAE examples use decord.
   - Use **PyAV 19.0.1** (cp312 macOS arm64 wheel), **torchcodec 0.17.0** (cp312 arm64 wheel) or OpenCV, which is already in the venv.
7. **Quality filtering is needed.** In my sample, about 6% of Kinetics clips are below 15 fps and about 15% are shorter than 9 s. Filter by both fps and duration before extracting poses.
8. **Vaping:** I found no public video action dataset for it. Only Roboflow single-image detection sets exist (for example https://universe.roboflow.com/telai/cigarette-vape-detection-xvtxe). Drop vaping from the class list, or state it as a limitation.

## 3. Corrected recommendation

- **Main data:** use the per-class Kinetics tars from CVDF, K600 (train+val) plus K700-2020 (train+val), and remove duplicates by YouTube ID.
  - The 12 core classes are 11,347 distinct clips and **18.53 GB**. The optional 9 classes add **about 12.0 GB**, not 13.6 GB.
  - For chewing gum, take the K700 tar only; the K600 one is truncated.
- **Splits:** build test and val **only** from clips not in K400 train (smoking has 386 such clips; brushing teeth is the smallest pool at 273), split by YouTube ID.
  - Never report results on the official K700-val "smoking" set: 38 of its 48 clips are K400-train clips.
  - Do not use K600-pretrained backbones, which leave only 64 unseen smoking clips.
- **Clip filtering:** before pose extraction, drop clips under 15 fps or under about 8 s, then audit about 50 smoking clips by eye for e-cigarettes and for the smoker being off-screen.
- **Video backbones:** prefer **torchvision.models.video** (R(2+1)D-18 or MViT-V2-S, both with K400 weights, BSD code), which I verified works with backward passes on MPS.
  - As a second, transformer-based option use HF `MCG-NJU/videomae-base-finetuned-kinetics` (CC-BY-NC-4.0, acceptable for an academic thesis).
  - For X3D, use `pytorchvideo.models` from the GitHub main branch or torch.hub, not the PyPI transforms module.
  - Decode with PyAV or torchcodec, not decord.
- **Stage annotation:** hand-label stage boundaries (raise, hold, lower, exhale) on about 150–300 clips to validate the automatic segmentation. Report segmentation agreement separately from classification accuracy.
- **Feature scope:** in Kinetics, measure the within-cycle stage durations. Measure the **repetition and rhythm** feature (number of puffs, inter-puff interval of about 12 s) on **AVA v2.2**: use the top 12 smoke movies (6.07 GB, 1,492 smoke boxes, plus drink, eat and phone boxes in the same films), cut to their annotated 15-minute window. Cutting that window by HTTP range is still UNVERIFIED.
- **HMDB51:** use it as an out-of-domain test (download about 2.1 GB, or about 0.3 GB for only the 8 face classes). It has the standard 70/30 split per class. Smoke clips are about 2.7 s, so test only within-cycle stages on it.
- **Scope cuts:** vaping and nail biting have no public video source, so drop them or list them as limitations. Keep "using inhaler" as the hardest negative, because it also has inhale and hold stages. Treat smoking pipe and hookah as "other smoking", not as negatives.
- **Novelty wording:** cite RisQ (2014), Belsare et al. (2020) and Laptev & Pérez (2007), and claim novelty only for video, pose-based stage segmentation with masking-based significance of each stage for neural discrimination of smoking from each look-alike action.

Still UNVERIFIED: CVDF hosting terms, the copyright and terms of the AVA and HMDB video files, UAV-Human access terms, whether Kinetics "smoking" contains e-cigarette clips, and full X3D or VideoMAE training throughput on the M4.