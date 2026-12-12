# Far-view smoking and look-alike datasets: CCTV, drones, cabins and Chinese competitions (checked 2026-10-15)

## 0. Recommendation (ranked)

1. **UAV-Human (CVPR 2021) is the clear first choice and the only verified, obtainable far-view video set with a `smoke` class.** It also has 16 look-alike classes in the same far domain. I read the zip's central directory and counted the clips per class myself. The 17 classes listed below come to **5.32 GB**, and the skeletons for all classes are another 0.63 GB. You can have it in a day.
2. **3MDAD (in-cabin, side and front view, `A16 Smoking`)** is medium/close range, not CCTV. It is worth having because each frame has head and hand boxes, which directly support stage-wise hand-to-mouth analysis. Get the side-view RGB day set (4.02 GB) from Kaggle or by e-mailing the author.
3. **100-Driver** has 3 smoking classes ("Smoking (left/right/mouth)") over 4 cameras. It is **images only** and needs an e-mailed licence form, so it fits the frame and cigarette branch of the thesis.
4. **Pretrained far-view teachers and baselines, no new data needed:**
   - Alibaba DAMO's ModelScope action detector. It covers smoking, eat/drink, phone call and phone use, and its stated target is a fixed camera 2–10 m from the person.
   - The PP-Human cigarette-on-person-crop detector (PaddleDetection).
5. **Far CCTV negatives without smoking:** MEVA (`person_talks_on_phone`, `person_texts_on_phone`, CC BY 4.0, S3 with no sign-in) and SPHAR's neutral/walking clips.
6. **Not obtainable within a week, or don't use:**
   - ICVL (real CCTV with a `smoking` sub-action; the host's DNS no longer resolves).
   - ECV-2022 / 极市 (CVMart) (31k 4K surveillance images, usable only inside the platform).
   - STAIR Actions (its download server has been down since 2025-05-21).
   - PHAD (no download link).
   - The iFLYTEK smoking/calling challenge was **NOT FOUND**, so don't cite it.

**Key gap:** I found no public, downloadable real-CCTV smoking video set. Plan to test real CCTV on UAV-Human, especially its 640×480 night-vision modality as a CCTV-like proxy, plus your own consented recordings.

---

## 1. Video or frame datasets that contain smoking

| # | Dataset | Smoking class (exact) | Look-alikes (verified) | Person size | Res/fps | Licence | Access | Size | Within 1 week? |
|---|---|---|---|---|---|---|---|---|---|
| 1 | **UAV-Human** (Li et al., SUTD, CVPR'21) | `A125: smoke`, **150 clips, 109 subjects** | see table 1a | **FAR/medium.** Drone hovers 2–8 m (paper). In the official sample figure the person is ≈10–35% of frame height (my visual estimate). A "<5% of frame on average" claim from a later paper is UNVERIFIED (not in current arXiv versions) | RGB 1920×1080; AVI header says 60 fps (real capture rate UNVERIFIED); sampled smoke clips 3.3–6.0 s. Night-vision and fisheye 640×480; depth/IR 640×576; skeleton = 17 COCO keypoints (AlphaPose/RMPE) | Non-commercial research; no redistribution; no derived dataset without written consent | Official Google Drive after accepting the T&C on the page | RGB 10 split parts ≈ 41 GB (9×4.4 G + 1.4 G); Skeleton.zip 626 MB; PoseEstimation 1.4 GB. **17 relevant classes = 5.32 GB** | **Yes (same day)** |
| 2 | **3MDAD** (Jegham, Ben Khalifa et al., LATIS/ENISO Sousse, SPIC 2020) | `A16: Smoking` | A7/A8 Talking phone R/L, A13/A14 Drinking R/L, A12 Fatigue & somnolence, A2 Hair & makeup, A10 Talking to passenger, A11 Singing/dancing | **Close/medium.** Kinect on the passenger-window handle (side) and on the dashboard (front). The driver's upper body fills most of the frame (Kaggle sample figure) | 640×480 (per 100-Driver Table I); 287,048 frames; 6.12 h. Day = RGB+depth, night = IR+depth. 50 day / 19 night drivers on the site (100-Driver table says 40/19) | Kaggle: CC BY-NC-ND 4.0; site: "publicly available for non-commercial use" | Kaggle (account; per-file API) or e-mail anouar.benkhalifa@eniso.u-sousse.tn | Side RGB day **4.02 GB**, side depth 3.28, front RGB 3.61, night IR 8.23/9.77. Kaggle total 38.34 GB (list API) vs 85.8 GB (view API; probably uncompressed) | Yes (Kaggle); e-mail depends on reply |
| 3 | **100-Driver** (Wang, Li et al., CAS/USTC + Trento, IEEE T-ITS 2023) | `Smoking (left)`, `Smoking (right)`, `Smoking (mouth)` | Drinking/Eating L/R, Talk with cellphone L/R, Texting L/R, Yawning, Hair/makeup, Sleeping | Medium (in-cabin; cameras front-left, front, front-right, side-right) | 1920×1080; **images only**, down-sampled from 79.34 h of video. 470,208 images (245,266 RGB day / 224,942 NIR night); 65 day / 52 night drivers; ≈34 images per behaviour instance. Per-class counts only shown as bar charts (UNVERIFIED) | Research only; PIC Lab licence | Fill in the PDF form and e-mail wjli007@mail.ustc.edu.cn | UNVERIFIED | Uncertain (e-mail) |
| 4 | **ICVL** (Jin, Li, Kim, Inha Univ., arXiv 1710.03383) | sub-action `smoking` (also `texting`) | texting, others | **FAR, real CCTV** on rooftops/poles, 12 scenes (5 indoor, 7 outdoor) | 1280×640 @ 15 Hz; ~7 h; 387 train / 50 val / 60 test videos; person boxes plus per-frame sub-actions | UNVERIFIED | Was at vision.inha.ac.kr, which **does not resolve** (checked today). Only option is e-mailing Prof. Hakil Kim | UNVERIFIED | **Unlikely** |
| 5 | **AVA v2.2** (Google) — I computed these stats from the official CSVs | `smoke` (id 54): train 2,991 boxes / 102 movies / 808 person-tracks; val 707 / 30 / 223 | drink (2,335 train boxes), eat (3,025), answer phone (3,279), text/look at cellphone (415) | **Medium/close.** Smoke box height median 0.77 of frame (p10 0.46); only 3.3% of boxes are < ⅓ frame height. Drink/eat are similar (median 0.71–0.74) | Movies, 1 Hz box labels | Annotations CC BY 4.0; videos are YouTube movies | annotation zip 7.7 MB | — | Yes, but **not far** |
| 6 | **STAIR Actions v1.1** (STAIR Lab, CIT) | `a041 smoking` (~1000 videos/class, 10% withheld) | drinking, eating_meal, eating_snack, brushing_teeth, using_smartphone | Mostly close/medium (UNVERIFIED) | 3–10 s clips | Research use; no redistribution; per-clip CC0/CC BY/YouTube | README: "Dataset downloads are currently unavailable" since 2025-05-21 | >1 TB recommended for the full set | **No** |
| 7 | **Kaggle `oussemahidouri/dataset-videos-vaping`** ("data_stage_video") | `smoking` 100 clips | **`vaping` 100**, other 200 (man_eating 50, man_talking 50, man_walking 50, person_drinking_water 50) | UNVERIFIED (looks like stock footage, so probably close) | mp4 | CC0 label (provenance of the source footage UNVERIFIED) | Kaggle | 3.52 GB | Yes |
| 8 | **PHAD** (Univ. Arkansas, arXiv 2411.13572) | product labels: Cigarettes, E-cigarettes, Vaping devices, Smokeless tobacco, Vape with smoke, Menthol cigarettes | — | Close (TikTok/YouTube) | 5,730 videos, 4.3 M frames, 12.3 GB | Paper says CC BY-NC-SA 4.0 | Project page has a placeholder, **no download** | 12.3 GB | No |

### 1a. UAV-Human look-alike classes (my count from the 43.76 GB `all_rgb.zip` central directory, deflate-compressed AVIs)

| ID | class | clips | subjects | GB |
|---|---|---|---|---|
| A125 | **smoke** | 150 | 109 | 0.33 |
| A000 | drink | 175 | 117 | 0.33 |
| A001 | eat snacks | 174 | 118 | 0.37 |
| A024 | make a phone call | 171 | 118 | 0.34 |
| A025 | play with cell phones | 169 | 118 | 0.34 |
| A062 | cough | 168 | 117 | 0.31 |
| A063 | sneeze | 168 | 117 | 0.30 |
| A064 | yawn | 167 | 117 | 0.31 |
| A065 | blow nose | 166 | 117 | 0.31 |
| A045 | smell | 165 | 116 | 0.30 |
| A047 | apply cream to face | 166 | 116 | 0.31 |
| A144 | wear a mask | 137 | 106 | 0.31 |
| A145 | take off a mask | 135 | 104 | 0.28 |
| A036 | make a shh sign | 166 | 115 | 0.30 |
| A037 | touch the hair | 165 | 115 | 0.31 |
| A091 | drink a toast | 112 | 89 | 0.24 |
| A044 | open the bottle | 165 | 116 | 0.33 |

- Whole dataset: 22,476 clips; 155 classes with 41–175 clips each (median 152).
- File names encode the label, e.g. `P082S10...A125R0_09181009.avi`.
- Splits: Cross-Subject v1/v2 subject lists are in the official README.
- It is hard: the I3D RGB baseline gets 23.86% (CSv1).
- Precedent: PP-Human trained its surveillance phone-call classifier on UAV-Human A024 half-body crops.
- Brushing teeth, nail biting, inhaler, lollipop and vaping are **absent**.
- **Partial download:**
  - A third-party HF mirror, `hibana2077/UAV-Human`, holds the same RGB as one 43,763,666,000-byte zip and supports HTTP Range (I tested it). A remote-zip reader can pull only the 17 classes (5.32 GB).
  - The mirror labels itself "MIT", which **conflicts with the official no-redistribution terms**. Accept the official T&C first; for a thesis the clean route is the official Drive.
  - The official Drive parts look like a byte-split of the same zip (sizes match), so range-extraction there is plausible. Drive range support is UNVERIFIED.
  - Otherwise, download all 41 GB temporarily (≈45 GB free disk), extract with `7zz x all_rgb.zip.001`, keep ~5 GB and delete the rest.
  - Google Drive "quota exceeded" errors are a possible risk (UNVERIFIED).

## 2. Far or wide video without smoking (use as hard negatives or as the domain)

- **MEVA** (Kitware/IARPA). Verified absent: no smoking (37 activities). Has `person_talks_on_phone` and `person_texts_on_phone`. Real multi-camera CCTV with far persons. 328 h / 516 GB across 29 cameras; per-clip AVIs at `s3://mevadata-public-01/` (no sign-in needed). **CC BY 4.0.** Fetch only clips that have phone annotations. https://registry.opendata.aws/mevadata/
- **SPHAR**. No smoking. 7,759 clips in 14 classes from surveillance-like views (neutral 2,166, walking 2,800, sitting 621); 6.2 GB; licences mixed per source. Good as far "normal" negatives. https://github.com/AlexanderMelde/SPHAR-Dataset
- **Drive&Act** (Fraunhofer IOSB). No smoking; I checked the annotations. Has drinking, eating, talking_on_phone, interacting_with_phone, opening_bottle (split-2 train 3-s chunks: 116 / 703 / 247 / 280 / 85). Kinect colour zip is 5.26 GB; no login; research only. https://www.driveandact.com/
- **DMD** (Vicomtech). No smoking. Phone L/R, texting, drinking, hair & makeup. CC BY-NC-ND 4.0; only RGB is still public.
- **SynDD1/SynDD2** (AI City Track 3). No smoking. Drinking, phone call L/R, eating, yawning, hand on head; 3 in-cabin cameras. The access process is UNVERIFIED.
- **DAD** (TUM). **Exclude**: depth and IR only, 224×171, no smoking.

## 3. Pretrained far-view models (verified alive)

- **ModelScope `damo/cv_ResNetC3D_action-detection_detection2d`** (Apache-2.0).
  - Classes: 举手 raise hand, **吃喝 eat/drink, 吸烟 smoke, 打电话 phone call, 玩手机 phone use**, 趴桌睡觉 sleeping on desk, 跌倒 fall, 洗手 hand washing, 拍照 taking photos.
  - Stated target: "camera fixed, 2–10 m from the subject".
  - Smoking P 0.79 / R 0.83 on crowdsourced data.
  - Files: ONNX 100 MB, PyTorch 496 MB.
  - Its training data is not public; `lllcho/ivi_action` is only a "mini" format demo.
  - Use it as a baseline, teacher or pseudo-labeller.
- **PP-Human smoking** `ppyoloe_crn_s_80e_smoking_visdrone` (27.8 MB).
  - Detects cigarettes in person crops (class 0 = smoking); mAP 39.7, which VisDrone pretraining raised from 38.1.
  - Trained on non-public "business data".
- **PP-Human calling** `PPHGNet_tiny_calling_halfbody` (47 MB), trained on UAV-Human A024.

## 4. Chinese competitions and platforms

- **2020 华录杯 (Hualu Cup) smoking/calling.** Tianchi dataset 89271: 5,373 images (smoking 2,168 / calling 1,227 / normal 1,978), 116.36 MB, CC BY-NC-SA 4.0. Tianchi says the images are "collected from the web"; the 2nd-place write-up describes high-res phone photos. Images only, mixed person scale. Needs a Tianchi/Aliyun login. Also mirrored on AI Studio as "华录杯吸烟打电话检测".
- **ECV-2022 (极市 CVMart) smoking.** 31,065 surveillance images from factories, kitchens, offices and parks: 14,189 at 3840×2160, 8,558 at 1920×1080. Labels: head (front/side/back), 5 face keypoints, hand, smoking box, cigarette box and line. Faces are mosaicked, and the data is **usable only in the platform's online environment**, so it is not downloadable. The write-up notes that smoking vs phone/ear-touching is the main confusion.
- **iFLYTEK smoking/phone-call challenge: NOT FOUND** after several searches. The challenge.xfyun.cn search returns 404.
- **AI Studio:** 194 hits for 吸烟, all image sets (VOC/YOLO cigarette boxes, e.g. 106470 `psmoke.zip` 31.64 MB of web images). **No smoking video set.** Needs a Baidu account.
- **arXiv 2508.11696** (BRAC Univ., CCTV fire exits, 8,124 images) was **withdrawn** for data leakage. Don't use it.

## 5. Image-only sets (for a cigarette or ROI detector on small far crops)

- **Mendeley "Smoker Detection Dataset"** (Khan et al., Sensors 2022), j45dj8bgfc. 1,120 images (560/560) at 250×250, CC BY 4.0, 65.6 MB. **The negatives were deliberately collected as look-alikes:** drinking water, inhaler, phone, coughing.
  - Raw version 7b52hhzs3r: 2,400 images, 651 MB; negatives also include nail biting.
  - **CigDet** 6hyrr8typ7: 557 images with YOLO cigarette boxes, 34.7 MB, CC BY 4.0.
- **Roboflow** (free account needed to export; all CC BY 4.0):
  - `smokingcigarettecctv/smoking-cctv-detection`: 207 images, classes smoke/smoking/cigar. The only one explicitly labelled CCTV.
  - `saleh-tarawneh/smoking-nwfgd`: 9.67k images.
  - `richie-lab/smoking-tasfx`: 5.79k images; classes Smoke/Person/Cigarette/smoking/Vape.
  - `takoyati/smoking-violation`: 5.6k images; cigarette/vape.
  - `bohdan-sydorenko-3vjdt/smoking-xussh`: 7.36k images; smoking/drinking/seatbelt/driver/passenger/sleepy.
  - The 9,712-image "SmokingDetectionCCTV" set is reported private.
- **Kaggle:**
  - `alihassanml/yolo-dataset-smoking-eating-sleeping-phone`: ~25k images, MIT, 1.57 GB.
  - `muhammetzahitaydn/cigarette-smoker-dataset`: 9,004 images, CC0, 1.66 GB.
  - `vitaminc/cigarette-smoker-detection`: CC BY-NC-SA, 1.36 GB.
  - `habbas11/dms-driver-monitoring-system`: YOLOv8 labels incl. Cigarette and Phone; Apache-2.0; 0.26 GB.

## 6. Download plan (about 15 GB, within 1 week, MacBook Air M4)

| Day | What | Size |
|---|---|---|
| D1 | Accept the UAV-Human T&C. Get Skeleton.zip and the 17-class RGB subset (regex `A(125\|000\|001\|024\|025\|045\|047\|062\|063\|064\|065\|144\|145\|036\|037\|091\|044)R`) | 0.63 + 5.32 GB |
| D1 | DAMO ONNX model, PP-Human smoking + calling models | ≈0.18 GB |
| D1 | E-mail requests: 3MDAD (or Kaggle per-file download of `Day-RGB1` AC16/AC7/AC8/AC13/AC14 plus annotations, 4.08 MB) and the 100-Driver licence form | side RGB day 4.02 GB |
| D2 | MEVA clips with `person_talks_on_phone` / `texts_on_phone` (choose via annotations) | ≈2–3 GB |
| D2 | Images: Mendeley ×3, Tianchi Hualu, Roboflow CCTV-207 | ≈0.9 GB |

**Test protocol idea:** train on the UAV-Human Cross-Subject-v1 train subjects. Test on its test subjects plus MEVA phone clips (far negatives) plus the 3MDAD/100-Driver smoking classes (medium in-cabin).

## 7. UNVERIFIED or caveats
- UAV-Human: whether the AVI-header 60 fps is the real capture rate; the "<5% of frame" figure; whether the official Drive allows range downloads; the official/mirror byte identity is only inferred from matching sizes.
- 3MDAD frames per sequence; the 38.3 vs 85.8 GB size discrepancy; driver count (50 on the site vs 40 in the 100-Driver table).
- 100-Driver per-class counts, archive size and reply time.
- Whether ICVL is still obtainable from the authors.
- Provenance of the Kaggle vaping clips.
- PHAD release status.

## Local files (scratchpad)
- `/private/tmp/claude-501/-Users-darynka-Desktop-Claude/5df7a124-cf8c-4310-ad62-6561fe7e63b5/scratchpad/far_research/uav_rgb_cd.json` — all 22,477 zip entries with offsets.
- `.../far_research/uav_classes_map.csv`, `uav_split.json`, `uavhuman_readme.md`, `ava/` (AVA v2.2 CSVs), `driveact/` (Drive&Act annotations).
- Scripts: `.../scratchpad/scripts/remote_zip_cd.py` (reads a zip's central directory over HTTP Range), `avi_header.py`, `ava_stats.py`, `kaggle_files.py`, `gdlist.py`.

## Sources
- UAV-Human: https://github.com/SUTDCV/UAV-Human · https://sutdcv.github.io/uav-human-web/ · https://drive.google.com/drive/folders/1QeYXeM_pbWBSSmpRr_rKHurMpI2TxAKs · https://arxiv.org/abs/2104.00946 · https://huggingface.co/datasets/hibana2077/UAV-Human
- 3MDAD: https://sites.google.com/site/benkhalifaanouar1/6-datasets · https://www.kaggle.com/datasets/anouarbenkhalifa/3mdad-multimodal-driver-action-distraction · https://github.com/kevinsu628/3MDAD
- 100-Driver: https://100-driver.github.io/ (paper `/img/TITS_100_Driver.pdf`, licence `/img/100_Driver_Licensing.pdf`)
- ICVL: https://arxiv.org/abs/1710.03383
- AVA: https://s3.amazonaws.com/ava-dataset/annotations/ava_v2.2.zip
- STAIR Actions: https://github.com/STAIR-Lab-CIT/STAIR-actions
- PHAD: https://arxiv.org/abs/2411.13572 · https://uark-cviu.github.io/projects/PHAD/
- Kaggle vaping video set: https://www.kaggle.com/datasets/oussemahidouri/dataset-videos-vaping
- MEVA: https://registry.opendata.aws/mevadata/ · http://mevadata.org/resources/MEVA-data-license.txt · https://gitlab.kitware.com/meva/meva-data-repo
- SPHAR: https://github.com/AlexanderMelde/SPHAR-Dataset
- Drive&Act: https://www.driveandact.com/
- DMD: https://dmd.vicomtech.org/
- DAD: https://arxiv.org/abs/2009.14660
- SynDD: https://arxiv.org/abs/2404.12258 · https://data.mendeley.com/datasets/ptcp7rp3wb
- DAMO model: https://modelscope.cn/models/damo/cv_ResNetC3D_action-detection_detection2d
- PP-Human: https://github.com/PaddlePaddle/PaddleDetection/blob/release/2.8/deploy/pipeline/docs/tutorials/pphuman_action_en.md
- Hualu Cup: https://tianchi.aliyun.com/dataset/89271 · https://github.com/fire717/hualubei2020-callingsmoking
- ECV-2022 write-up: https://blog.csdn.net/qq_29788741/article/details/127036110
- AI Studio: https://aistudio.baidu.com/datasetoverview
- Withdrawn fire-exit paper: https://arxiv.org/abs/2508.11696
- Mendeley sets: https://data.mendeley.com/datasets/j45dj8bgfc/1 · https://data.mendeley.com/datasets/7b52hhzs3r/1 · https://data.mendeley.com/datasets/6hyrr8typ7/1
- Roboflow: https://universe.roboflow.com/smokingcigarettecctv/smoking-cctv-detection · https://discuss.roboflow.com/t/request-access-to-smoking-cctv-dataset-for-yolov8-based-smoking-detection/10661
- Coffee & Cigarettes (annotations only; the movies must be bought): https://www.di.ens.fr/~laptev/download.html