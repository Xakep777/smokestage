# Niche public datasets for smoking vs. look-alike hand-to-mouth actions: survey for the stage-significance thesis method

Checked on 2026-10-15. I opened every source listed. I wrote "UNVERIFIED" wherever I could not confirm something. Counts that I computed myself from downloaded annotation files are marked **[counted]**.

## 0. Key findings

1. **The best video set for the driver scenario is 3MDAD, the only driver video dataset found with a real smoking class.** Its 16 classes include A16 Smoking, A13/A14 Drinking, A7/A8 phone call, A2 hair and makeup, and A12 fatigue. It is on Kaggle under CC BY-NC-ND 4.0, and the API download returned a signed link without login. ([Kaggle API view](https://www.kaggle.com/api/v1/datasets/view/anouarbenkhalifa/3mdad-multimodal-driver-action-distraction))
2. **EatSense is the only public video dataset found with per-frame hand-to-mouth phase labels.** Its 3D-pose CSVs contain an `Action` column. A real sequence I read at 15 fps: `pick up a cup/glass` (22 frames) → `move hand towards mouth` (23) → `drink` (43) → `move hand away from mouth` (16) → `put the cup/glass back` (33) **[counted]**.
   - This works as ground truth for automatic stage segmentation (raise / hold / lower) on eating and drinking.
   - The poses with labels are in `True2D3D.zip`, about 132 MB ([DataShare](https://datashare.ed.ac.uk/handle/10283/8759)).
3. **SED (wrist IMU, CC BY 4.0, 30.7 MB) gives real puff timing.** It has 276 annotated puff cycles across 20 sessions and 11 subjects **[counted]**.
   - Mean puff cycle is 4.84 s (median 4.73; 10th–90th percentile 3.28–6.50 s).
   - The gap between puffs has a median of 23.8 s (10th–90th percentile 10.0–51.3 s).
   - There are 13.8 puffs per session on average (range 6–25).
   - For comparison, Clemson Cafeteria gestures (from either hand) average 2.28 s per bite (n=19,214) and 5.34 s per drink (n=3,443) **[counted]**.
   - This supports the "repetition and rhythm" idea: a single puff is about as long as a single sip, but puffs repeat about 14 times with roughly 24 s gaps.
4. **Novelty warning (prior art).** Stage decomposition of the smoking gesture is not new as a description:
   - Pyataeva & Eliseeva (2021) describe smoking as "the hand rises to the level of the lips, pause, falls down, pause, rises again" ([CEUR Vol-3006 p.343](https://ceur-ws.org/Vol-3006/40_regular_paper.pdf)).
   - The same paper cites Odhiambo et al. (CSCI 2019), a smartwatch LSTM state-transition model with hand-to-lip / hand-on-lip / hand-off-lip stages.
   - The defensible novelty is a **video/pose-based, quantitative per-stage significance measurement (temporal masking) for pairwise smoking-vs-X discrimination**, not the idea of stages itself.

---

## (a) Driver-monitoring datasets

| Dataset | Smoking? | Look-alike classes | Size / samples | Modality | Licence | Access | Usable in 1 week? |
|---|---|---|---|---|---|---|---|
| **3MDAD** | **Yes (A16)** | Drinking R/L (A13/A14), phone R/L (A7/A8), hair and makeup (A2), fatigue (A12), talking, singing ([Kaggle](https://www.kaggle.com/api/v1/datasets/view/anouarbenkhalifa/3mdad-multimodal-driver-action-distraction)) | Day: 50 drivers; night: 19. Day annotations: 50 subjects × 16 actions = 800 clips per view, i.e. **50 smoking clips per view** **[counted]**. Sample clips are 78–148 frames **[counted, partial listing]**. | Day RGB+depth, night IR+depth; 2 Kinect views (front, side) | **CC BY-NC-ND 4.0** (Kaggle), "publicly available for non-commercial use" ([author site](https://sites.google.com/site/benkhalifaanouar1/6-datasets)) | Kaggle download without login (observed 302 to a signed URL); files are individual frames, so they can be fetched per class. Author also takes requests by e-mail. | **Yes.** Day RGB: RGB1 4.02 GB + RGB2 3.61 GB; total of the listed parts ≈ 34 GB ([Kaggle desc.](https://www.kaggle.com/api/v1/datasets/view/anouarbenkhalifa/3mdad-multimodal-driver-action-distraction)). The Kaggle "totalBytes" field says 85.8 GB. |
| **100-Driver** | **Yes: Smoke Left, Smoke Right, Smoke Mouth** | Drinking/Eating L/R, Yawning, Hair/makeup, phone, 22 classes total ([TITS paper Table II](https://100-driver.github.io/img/TITS_100_Driver.pdf)) | 470,208 images, 100 drivers, 79 h, 4 cameras, 5 cars ([site](https://100-driver.github.io/)). Cam1 day split: Smoke L/R/Mouth 3,034 / 2,803 / 3,064, Eat L/R 2,567 / 2,776, Yawn 2,166, Make-up 3,372; 60 drivers **[counted from split files](https://github.com/Shenqishaonv/100-Driver-Source)** | RGB (day) + NIR (night) **frames downsampled from video** (paper) | Research only; no redistribution ([licensing PDF](https://100-driver.github.io/img/100_Driver_Licensing.pdf)) | **Signed form** e-mailed to wjli007@mail.ustc.edu.cn, then a link is sent | Risky: turnaround unknown. Downsampled stills cannot be used for stage timing; only for a per-frame classifier. |
| **DMD** (Vicomtech) | **No** ([annotation criteria](https://github.com/Vicomtech/DMD-Driver-Monitoring-Dataset/wiki/DMD-distraction-related-action-annotation-criteria)) | Drinking, phone call R/L, hair and makeup, radio, reach side; **"Yawning with hand"**, defined as starting when the hand "is moving towards the driver's mouth" ([drowsiness criteria](https://github.com/Vicomtech/DMD-Driver-Monitoring-Dataset/wiki/DMD-drowsiness-related-action-annotation-criteria)) | Originally 41 h, 37 drivers ([arXiv 2008.12085](https://arxiv.org/abs/2008.12085)). Now only subjects 1, 5, 6, 7, 9, 10, 13, 14, 23, 28, 29, 33, 36, 37 are unrestricted ([GitHub](https://github.com/Vicomtech/DMD-Driver-Monitoring-Dataset)). | Only RGB is currently available (IR, depth and simulator removed) ([site](https://dmd.vicomtech.org/)) | **CC BY-NC-ND 4.0**, academic, 18+ ([site](https://dmd.vicomtech.org/)) | Download links via opendatasets.vicomtech.org; no form described on the site | Yes, as a hard-negative test set (drinking, yawning with hand). Public part size UNVERIFIED. |
| **Drive&Act** | **No** | eating, drinking, opening_bottle, closing_bottle, preparing_food, talking_on_phone, putting on / taking off sunglasses | 15 participants, 29 files. 3-s chunks: eating 877, drinking 159, talking_on_phone 359; segments: eating 110, drinking 62 **[counted from iccv_activities_3s.zip](https://www.driveandact.com/dataset/iccv_activities_3s.zip)**. Atomic triplets include reaching_for / interacting / retracting_from with bottle or food **[counted]**. | NIR (5 views), Kinect RGB/depth/IR, 3D OpenPose; 12 h ([site](https://www.driveandact.com/)) | "Copyright Fraunhofer IOSB. Usage for research only." ([site](https://www.driveandact.com/)) | **Direct download, login removed.** kinect_color 5.26 GB, inner_mirror 2.22 GB, openpose_3d 449 MB **[HTTP HEAD]** | Yes, as eating/drinking negatives with 3D pose. |
| **AUC Distracted Driver** | No | Drinking 1,076, Hair/Makeup 1,044, Phone R/L 1,256 / 1,320; 14,478 frames, 10 classes ([page](https://heshameraqi.github.io/distraction_detection)) | 44 drivers (V2) | RGB images | No commercial use, no redistribution | **Signed licence agreement** e-mailed to the authors ([page](https://heshameraqi.github.io/distraction_detection)) | Skip: no smoking, images only. |
| **StateFarm** (Kaggle) | No | c6 drinking, c8 hair and makeup, c2/c4 phone ([data tab](https://www.kaggle.com/competitions/state-farm-distracted-driver-detection/data)) | About 22,424 training images (third-party figure, UNVERIFIED) | RGB images | **Competition rules: data may be used "solely for the purpose and duration of the Competition"** and not redistributed ([rules](https://www.kaggle.com/competitions/state-farm-distracted-driver-detection/rules)). Abouelnaga et al. note it is limited to the competition ([arXiv 1706.09498](https://arxiv.org/abs/1706.09498)). | Kaggle login plus accepting the rules | **Skip: licence.** |
| **DAD** (TUM) | No | Drinking, eating (test), touching face/hair, wiping nose, coughing, sneezing ([arXiv 2009.14660 Table 1](https://arxiv.org/abs/2009.14660)) | 31 subjects; train 550 min normal + 100 min anomalous; test 88 + 45 min | **Depth + IR only**, 224×171, 45 fps | "Freely available for research"; agreeing to DAD_License.pdf by downloading ([page](https://ce.cit.tum.de/mmk/dad/)) | 10 direct RAR parts; about 95 GB | Skip: no RGB, no smoking, huge. |
| **SynDD1** | No | Drinking, eating, yawning, hair/makeup, phone; 18 classes ([PMC9730022](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC9730022/)) | 15 drivers, 3 views, 1080p, 30 fps | RGB video | — | Files not public; **contact author** ([Mendeley](https://data.mendeley.com/datasets/ptcp7rp3wb)) | Skip |
| **DAOS** (2026) | UNVERIFIED (36 classes, not listed) | — | 9,787 clips | RGB/IR/depth | not stated | No download URL ([arXiv 2601.11990](https://arxiv.org/abs/2601.11990)) | Skip |
| SAM-DD | UNVERIFIED (class list not found) | — | — | — | — | — | Skip |
| Small Kaggle DMS image sets | ADMS: 570 smoking images, licence "Unknown" ([Kaggle](https://www.kaggle.com/api/v1/datasets/view/smartcity12/adms-dataset)). moh3we5 DMS: 891 YOLO images, 11 classes incl. Smoking/Drinking/yawns, CC BY-SA 4.0, 54 MB **[counted](https://www.kaggle.com/api/v1/datasets/view/moh3we5/driver-monitoring)**. liaoben: 100-image paid-teaser sample. | | | | | | Only moh3we5 is worth considering, as a detector supplement. |

Other driver-smoking work: Chien et al. report 28 sequences / 5,500 NIR+visible images with a YOLOv2 cigarette detector. I found no public release (UNVERIFIED; [search summary](https://www.ee.nchu.edu.tw/Pic/Writings/4175_20200318051129839.pdf)).

## (b) Smoking- and vaping-specific datasets

**Video**
- **No public video dataset with smoking vs. vaping action labels was found.**
- **PHAD**: 5,730 TikTok/YouTube videos, 4.3 M frames, 12.3 GB, CC BY-NC-SA. Labels are per-video tobacco product type, not hand-to-mouth actions. Videos come via third-party URLs ([arXiv 2411.13572](https://arxiv.org/html/2411.13572v1), [project](https://uark-cviu.github.io/projects/PHAD/)). Skip: legally messy, wrong labels.
- **Tobacco-1M**: images only; release not stated ([arXiv 2501.13950](https://arxiv.org/abs/2501.13950)).
- **Pyataeva & Eliseeva (2021)**: 70 smoking videos (unreleased) plus 6,766 HMDB51 "no smoking" videos ([CEUR](https://ceur-ws.org/Vol-3006/40_regular_paper.pdf)).
- **Habits Lab RGB-thermal**: eating / smoking / non-gesture classes; no data release stated ([page](https://www.thehabitslab.com/publications/multimodal-hand-to-mouth/)).

**Images for fine-tuning YOLO11.** All Roboflow entries below are CC BY 4.0. Counts are from the project pages, opened in a browser.

| Dataset | Images | Classes | Note |
|---|---|---|---|
| [case1-dmyty/final-eating-drinking-mobile-smoking](https://universe.roboflow.com/case1-dmyty/final-eating-drinking-mobile-smoking) | **11,333** | cigarette, mobile, drinking, eating | **Best match to the look-alike set.** 3 versions; YOLOv11 mAP@50 77.1% reported on the page. |
| [richie-lab/smoking-tasfx](https://universe.roboflow.com/richie-lab/smoking-tasfx) | 5,786 | Smoke, Person, Cigarette, smoking, Vape | 4 versions, 42 stars |
| [telai/cigarette-vape-detection-xvtxe](https://universe.roboflow.com/telai/cigarette-vape-detection-xvtxe) / [hugefissure/…-lagrc](https://universe.roboflow.com/hugefissure/cigarette-vape-detection-lagrc) | 5,774 each (likely the same data) | cigarette, vape | telai shows **0 versions**; hugefissure has 1 |
| [phonedt/cigarette-bkjaq](https://universe.roboflow.com/phonedt/cigarette-bkjaq) | 5,670 | cigarette | 1 version |
| [cigarette-c6554/cigarette-ghnlk](https://universe.roboflow.com/cigarette-c6554/cigarette-ghnlk) | 4,941 | face, cigarette | 5 versions |
| [kyunghee-university-ada5d/smoking-detection-3gefl](https://universe.roboflow.com/kyunghee-university-ada5d/smoking-detection-3gefl) | 7,071 | smoke, person, cigarette, smoking, adult, cige | |
| [xinyusama/cigarette-1fsgv](https://universe.roboflow.com/xinyusama/cigarette-1fsgv) | 24,613 | smoking, smokeing | No description; quality unknown |
| [ultralytics-test-kqf61/vape-detector](https://universe.roboflow.com/ultralytics-test-kqf61/vape-detector) | 10,650 | vape-focused | |
| [bondii-sdj0k/vape-person](https://universe.roboflow.com/bondii-sdj0k/vape-person) | 9,889 | vape, vape-pod, person | |
| [stelar/vape-cigarette-detection-2](https://universe.roboflow.com/stelar/vape-cigarette-detection-2) | 1,149 | cigarette, vape | |
| [ivisionbeta/cigarette-detection-5g76q](https://universe.roboflow.com/ivisionbeta/cigarette-detection-5g76q) | 616 | cigarette_near_mouth, cigarette_in_hand, normal_mouth, normal_hand, pen, … | Useful hard negatives |
| [dms-vewel/drinking-iude4](https://universe.roboflow.com/dms-vewel/drinking-iude4) | 1,518 | smoking, drinking, cell phone, mask, … | In-cabin |
| [yolo-dataset-rtznj/smoking-and-drinking-detection](https://universe.roboflow.com/yolo-dataset-rtznj/smoking-and-drinking-detection) | 1,030 | smoking, drinking | |
| [itmo-dl/cig-ue4ls](https://universe.roboflow.com/itmo-dl/cig-ue4ls) | 448 | face, phone, cigarette, belt, driver | Driver view |

- **Caveat (Roboflow)**: the licence is declared by the uploader. Projects with 0 versions are not directly exportable. Whether export needs a free account is UNVERIFIED.
- **CigDet** (Mendeley): 557 images (446 train / 111 test), YOLO format, **CC BY 4.0**, 34.7 MB zip ([API](https://data.mendeley.com/public-api/datasets/6hyrr8typ7)).
- **Smoker Detection** (Mendeley / Kaggle [sujaykapadnis/smoking](https://www.kaggle.com/api/v1/datasets/view/sujaykapadnis/smoking)): 1,120 images (560/560), **CC BY 4.0**. The NotSmoking class is deliberately hard: drinking water, inhaler, phone, coughing ([Mendeley](https://data.mendeley.com/datasets/j45dj8bgfc/1)).
- **vitaminc/cigarette-smoker-detection** (Kaggle): smoking 1,996 / not_smoking 1,279 images **[counted]**, CC BY-NC-SA 4.0, 1.36 GB ([Kaggle](https://www.kaggle.com/api/v1/datasets/view/vitaminc/cigarette-smoker-detection)).
- **HF ccclllwww/smoking_classification**: 2,920 rows, Apache-2.0 ([HF](https://huggingface.co/datasets/ccclllwww/smoking_classification)).
- **HF QoDe-5G/qode-smoker-detection**: 6,508 images, 2.6 GB, no labels column, no licence ([HF](https://huggingface.co/datasets/QoDe-5G/qode-smoker-detection)).

## (c) Hand-to-mouth / intake datasets with stage or boundary labels

| Dataset | Labels | Size | Modality | Licence / access | Verdict |
|---|---|---|---|---|---|
| **EatSense** | **Per-frame**, 16 sub-actions, incl. move hand towards mouth (2,851 instances, mean 0.844 s), eat it (2,630, 0.717 s), move hand away from mouth (2,792, 0.625 s), drink (247, 2.723 s), pick up / put back cup ([project](https://groups.inf.ed.ac.uk/vision/DATASETS/EATSENSE/)) | 135 videos, ~11 min each, 15 fps, 27 subjects. RGB (deepfaked faces) 10.90 GB, depth 14.68 GB, poses+labels 132 MB, all files 29.5 GB **[DSpace API]** | RGB-D + 2D/3D upper-body pose (8 joints) | Academic use only; cite the paper ([README](https://datashare.ed.ac.uk/handle/10283/8759)). **Direct download.** | **Must use**: ground truth for stage segmentation. Labels verified in `True3D.csv` **[counted]**. |
| **Clemson Cafeteria** | Gesture start/end (bite / drink); "enhanced" file covers either hand, made for video ([page](https://cecas.clemson.edu/ahoover/cafeteria/)) | 276 participants (site). Enhanced GT: 486 files, 264 participants, 19,214 bites, 3,443 drinks **[counted]**. Videos 480×640, 30 Hz, **18.0 GB** single zip **[HTTP HEAD]** | Ceiling RGB video + wrist IMU (15 Hz) + scale | No licence stated; **direct download** | Good second source of eating/drinking gesture boundaries. No phase labels. |
| **OREBA** | Intake start = "beginning of the final uninterrupted movement", end = hand returned; sub-labels Eat/Drink, hand, utensil ([paper](https://ar5iv.labs.arxiv.org/html/2007.15831)) | 100 + 102 participants, 9,069 gestures ([arXiv](https://arxiv.org/abs/2007.15831)) | 360° camera cropped to 140²/250² + IMU | Data-sharing agreement for academic groups. **Access page now returns 404** ([newcastle.edu.au/oreba](https://www.newcastle.edu.au/oreba), checked in a browser) | Skip: unreachable. |
| **FIC / FreeFIC** | Start/end of intake cycles and micromovements ([MUG](https://mug.ee.auth.gr/?p=1673)) | FIC: 21 meals, 12 subjects; FIC.pkl 227 MB; FreeFIC 4.8 GB | **Wrist IMU only** | CC BY 4.0, Zenodo ([4421861](https://zenodo.org/record/4421861)) | Sensor only; optional. |
| **SED / SED-FL** | **Puff-cycle start/end** (ground truth taken from video, video not released) | SED: 20 sessions, 11 subjects, 161 min; SED.pkl 30.7 MB; SED-FL 902 MB | **Wrist IMU only**, 50 Hz | CC BY 4.0, Zenodo ([4507451](https://zenodo.org/records/4507451)) | **Use for puff-rhythm priors** (stats in section 0). |
| puffMarker / RisQ / mPuff | Puffs from respiration + wrist IMU | — | Sensor only | No public release found ([MD2K](https://archive.md2k.org/about/news/50-md2k-research-detects-smoking-via-mobile-sensor-data.html), [mPuff](https://digitalcommons.memphis.edu/facpubs/20006)) | Skip |
| Sazonov "In-smoking respiration and hand gesture IMU" | Binary puff label | 40 subjects, ~1.3 GB | RIP + IMU, 100 Hz | **IEEE DataPort subscription** ([page](https://ieee-dataport.org/documents/smoking-respiration-and-hand-gesture-imu-signals)) | Skip |
| Kaggle CMI BFRB (Helios) | Phases: move to target, pause, perform gesture; includes drinking ([arXiv 2608.09830 via search](https://arxiv.org/pdf/2608.09830)) | — | IMU / ToF / thermopile only | Exact labels UNVERIFIED | Skip (sensor) |

## (d) Nail biting, inhaler, yawning

- **Nail biting, video**: HabitAction / HHB30 has classes "Eat fingers", "Touch mouth", "Cover mouth", "Touch chin", "Rest chin" ([arXiv 2408.13463](https://arxiv.org/abs/2408.13463)).
  - Size: 1,947 clips, about 300k frames, 6,899 instances, per-frame labels.
  - Access: research only, **Baidu Pan** link with code hb30 ([site](https://sites.google.com/view/hhb30)).
  - Verdict: optional; access from outside China may be hard.
- **Nail biting, image**: HF alecsharpie/nailbiting_classification has 7,365 grayscale 128×64 mouth crops, MIT. Its "no_biting" class includes drinking and phone ([HF card](https://huggingface.co/datasets/alecsharpie/nailbiting_classification)).
- **Inhaler, video**: no public dataset found. Kaggle has an audio-only set, "pMDI Inhaler Use Audio" (CC BY-NC-ND) ([Kaggle](https://www.kaggle.com/api/v1/datasets/view/stanou/pmdi-inhaler-use-audio-dataset)). The only image source with inhaler hard negatives is the Smoker Detection NotSmoking class.
- **Yawning**:
  - **YawDD**: 351 videos, 640×480, 30 fps, 4.94 GB, research use, free IEEE account; the page also says "requires subscription", so access is inconsistent ([IEEE DataPort](https://ieee-dataport.org/open-access/yawdd-yawning-detection-dataset)).
  - **NITYMED**: 107 yawning + 21 microsleep night-driving videos, 720p, ~700 MB, CC BY-ND 4.0 on Kaggle ([Kaggle](https://www.kaggle.com/api/v1/datasets/view/nikospetrellis/nitymed)).
  - **DMD** "yawning with hand" and **100-Driver** "Yawning" (above).

## Recommendation

**Add these:**
1. **EatSense (labels + poses, 132 MB; videos 10.9 GB).** Use it to train and validate the automatic stage segmenter. Its labels map directly onto the stages: move hand towards mouth = raise, eat it / drink = hold, move hand away = lower. Report the segmenter's frame accuracy against it before applying the segmenter to smoking.
2. **3MDAD Day RGB, classes A16, A13/A14, A7/A8, A2 only (estimated ~0.5 GB per class for both views).** Use it as the **"driver-monitoring" extra test set**: smoking vs. drinking vs. phone vs. hair/makeup, 50 subjects, with a split by subject. CC BY-NC-ND means the derived data must not be redistributed in the Flask app.
3. **SED (30.7 MB).** Use only to report real puff-cycle duration and inter-puff interval statistics as priors for the "repetitions/rhythm" stage features (no video).
4. **Roboflow case1 "final-eating-drinking-mobile-smoking" (11,333 images; cigarette / drinking / eating / mobile) + CigDet + ivisionbeta.** Use these to fine-tune YOLO11 as a "what is at the mouth" detector. Add Mendeley Smoker Detection (CC BY 4.0) as a small hard-negative image test.
5. **Optional**: DMD drinking and yawning-with-hand clips, and Drive&Act eating/drinking (both direct download), as extra in-cabin look-alike negatives.

**Skip:**
- StateFarm: licence limited to the competition.
- AUC and 100-Driver: signed forms with uncertain turnaround; still images. 100-Driver is the only big alternative with smoking; send the form only if there is spare time.
- DAD: depth/IR only, no smoking, about 95 GB.
- SynDD1: available only by request.
- OREBA: access page 404.
- PHAD: per-video product labels, scraped social media.
- Sensor-only puff datasets beyond SED.
- HabitAction: Baidu Pan; optional.

Downloaded and derived files are in `/private/tmp/claude-501/-Users-darynka-Desktop-Claude/5df7a124-cf8c-4310-ad62-6561fe7e63b5/scratchpad/`:
- `research/eatsense/`: `README.txt`, `20210804_145925_True3D.csv` (per-frame labels)
- `research/clemson/gt/gestures/` (486 gesture files)
- `research/driveandact/x/activities_3s/`
- `research/sed/SED.pkl`
- `scripts/sed_stats.py` (loads the pickle through an allow-list)
- `research/100driver/` (split files)
- `research/niche/3mdad_files_head.tsv`