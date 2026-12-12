# Fact-check: far-view smoking and look-alike datasets (re-verified 2026-10-15)

**Bottom line:** UAV-Human is still the top pick, and two corrections make it easier to use. The official Google Drive supports partial (byte-range) downloads, so the "MIT" mirror is not needed. The person-size estimate is now measured rather than eyeballed. The report missed one dataset that matters: **KIST SynADL / ElderSim**, a synthetic set with a smoking class, 8+ look-alike classes and surveillance-style camera angles. Three report claims were wrong:
- ICVL's host does resolve.
- PHAD annotations can be downloaded.
- UAV-Human depth/IR files are not in the public Drive.

No public real-CCTV smoking video set turned up, so that gap is confirmed.

## 1. Checked claims

| # | Claim in the report | Verdict | Evidence / correction |
|---|---|---|---|
| 1 | UAV-Human has class `A125 smoke` with 150 clips from 109 subjects; 155 classes; 22,476 clips | **CONFIRMED** | Recounted from the zip's file list (`uav_rgb_cd.json`), which lists 22,476 clips in 155 classes, 41–175 clips per class, median 152. The GitHub README also lists A125 = smoke. |
| 2 | The 17 chosen classes come to 5.32 GB; all RGB is 43.76 GB | **CONFIRMED** | Recomputed: 5.316 GB for the 17 classes, 43.758 GB in total. |
| 3 | The drone hovers at 2–8 m | **CONFIRMED** | Paper text: "hovering height (varying from 2 to 8 meters)" (arXiv 2104.00946). |
| 4 | Person is about 10–35% of frame height (visual guess); "<5% of frame" UNVERIFIED | **CORRECTED (now measured)** | Measured from 22 smoking skeleton files (coordinates are in the 1920×1080 frame; max x 1869, max y 1082): |
| | | | • person height: median **27% of frame height** (range 13–42%), median 287 px, minimum 141 px |
| | | | • ear-to-ear distance: median **1.6% of frame width** (about 31 px), versus a head at about 26% of frame width in Kinetics |
| | | | • box around the keypoints: median **1.4% of frame area** |
| | | | So "<5% of frame" holds if it means area. Overall this is medium-far range, about the scale of an indoor CCTV camera. It is not 20 m+ outdoor scale. |
| 5 | RGB is 1920×1080; AVI header says 60 fps | **CONFIRMED (header only)** | OpenCV on 3 sample smoking clips: 60.0 fps, 1920×1080, 180–301 frames (3.0–5.0 s). One skeleton file has 145 frames for a 289-frame clip, so skeletons run at about half the video frame rate. The true capture rate is still UNVERIFIED. |
| 6 | Licence: non-commercial, no redistribution, no derived dataset without consent | **CONFIRMED** | Text on the site (inside the page's JS bundle): research use only; "must not be shared or redistributed in part or full"; "must not be altered to produce a new dataset without written consent". Showing frames is allowed only in academic publications and presentations, which covers a thesis. |
| 7 | Whether the official Drive supports range downloads is UNVERIFIED; the mirror's bytes "probably" match | **CORRECTED → CONFIRMED** | `drive.usercontent.google.com` answers HTTP 206 (partial content). `all_rgb.zip.001` is 4,697,620,480 B; `Skeleton.zip` is 656,613,827 B. I computed the positions of 3 smoking clips that land in parts 1, 5 and 10. At each position the official part has a zip file header (`PK\x03\x04`) carrying the right file name. So the official parts are a byte-split of the same zip, and **only the 17 classes can be pulled from the official Drive**. The "MIT" mirror is not needed. |
| 8 | Depth/IR 640×576 is part of what you can get | **CORRECTED** | Depth/IR is described in the paper, but the public Drive `ActionRecognition` folder only has FisheyeVideos (9 parts), NightvisionVideos (9 parts), RGBVideos (10 parts) and Skeleton. **No depth/IR.** |
| 9 | The HF mirror `hibana2077/UAV-Human` is tagged MIT | **CONFIRMED** | The HF API shows `license:mit`. That conflicts with the official terms, so don't use it. |
| 10 | RGB baseline 23.86% on CSv1; PP-Human calling model trained on UAV-Human | **CONFIRMED** | Paper text gives "RGB model (23.86%)". The PaddleDetection doc says the calling model is "trained and tested on UAV-Human … frames of calling". |
| 11 | 3MDAD class `A16: Smoking`, CC BY-NC-ND 4.0, side RGB day set 4.02 GB, 50 day / 19 night drivers, 85.8 GB in total | **CONFIRMED** | From the Kaggle API: description, licence, `totalBytes` 85,826,610,402, last updated 2026-04-01. |
| 12 | 3MDAD counts and format (missing from the report) | **ADDED** | Smoking = **50 side-view day sequences** (800 annotation `.mat` files = 50 drivers × 16 actions), about 80–130 frames each. The data is **stored as one image file per frame, not as video**. Fetching that file by file from Kaggle is impractical, so e-mail the author for the RGB1 archive. Only the side-view day set has head/hand boxes. |
| 13 | 100-Driver has `Smoking (left/right/mouth)`, images only, licence form sent by e-mail | **CONFIRMED** | Site and licence PDF checked. The form goes to wjli007@mail.ustc.edu.cn; research use only; no redistribution. |
| 14 | ICVL: "the host does not resolve" | **CORRECTED** | `vision.inha.ac.kr` resolves to 165.246.10.15 and accepts a connection on port 80, but no page loads (timeout). The dataset still can't be reached. Sub-actions (nothing / texting / smoking / others), 1280×640 at 15 Hz and the 387 training videos are CONFIRMED from the paper. |
| 15 | AVA `smoke` = id 54: train 2,991 boxes / 102 movies / 808 tracks; val 707 / 30 / 223; median box height 0.77 | **CONFIRMED** | Train median 0.765 (val 0.812). Boxes under ⅓ of frame height: 3.5% of train, 3.3% of val. Across both splits that is **260 boxes in 54 movies**, which could make a tiny medium-far test set. |
| 16 | STAIR Actions: downloads unavailable since 2025-05-21 | **CONFIRMED, with nuance** | The smoking class has 1,019 training entries: 402 "C" (CC0) files, whose redirect host `data-dapc-riuo-aist.s3.abci.ai` does not resolve, plus 617 YouTube-sourced entries (types Y/X/Z) fetched with a crawler. So part of it can still be had from YouTube, but it is close-up footage. Skip. |
| 17 | Kaggle `dataset-videos-vaping`: smoking 100 / vaping 100 / other 200, CC0, 3.52 GB | **CONFIRMED** | File listing: train 70/70/140, val 15/15/30, test 15/15/30. Person scale UNVERIFIED. |
| 18 | PHAD has "no download" | **CORRECTED** | `annotations/train_annotations.zip` (2.41 MB) and `val_annotations.zip` (0.65 MB) return 200. They hold scraped YouTube/TikTok metadata JSON, so the videos would have to come from those platforms. The page says CC BY-NC-SA 3.0 but links the 4.0 licence. It is social-media close-up footage, so skip it. |
| 19 | MEVA: 37 activities, no smoking, has `person_talks_on_phone` / `person_texts_on_phone`, CC BY 4.0, S3 with no sign-in | **CONFIRMED** | `activity-names.txt` (Kitware GitLab), the licence file, and an anonymous S3 listing. |
| 20 | SPHAR: 7,759 clips, 14 classes, 6.2 GB, licences mixed per source, no smoking | **CONFIRMED** | GitHub README. |
| 21 | DAMO ModelScope detector: covers 吸烟 / 吃喝 / 打电话 / 玩手机 (smoking, eat/drink, phone call, phone use); "2–10 m"; smoking P 0.79 / R 0.83; Apache-2.0 | **CONFIRMED** | README fetched through the ModelScope API. |
| 22 | PP-Human smoking model: 27.8 MB, mAP 38.1 → 39.7 with VisDrone pretraining, trained on business data; calling model 47 MB | **CONFIRMED** | Doc text, plus Content-Length 27,846,181 and 47,271,257 bytes. |
| 23 | Drive&Act has no smoking | **CONFIRMED** | Searching the annotations for "smok" finds nothing. |
| 24 | Tianchi 89271 (Hualu Cup): 5,373 images, CC BY-NC-SA | **Partly UNVERIFIABLE** | The page exists ("吸烟打电话行为图片数据集", smoking/phone-call image dataset). Counts and licence need a login or JavaScript to see. |
| 25 | Roboflow `smoking-cctv-detection` | **UNVERIFIABLE** | Returns HTTP 403 to non-browser requests. |

## 2. Important candidates the report missed

- **KIST SynADL / ElderSim (KIST, Korea).** https://ai4robot.github.io/ElderSim/
  - Synthetic RGB videos plus 2D/3D skeletons; 55 classes; 462,200 samples; 28 viewpoints. The paper says 8 of them are cameras in the room's corners, i.e. surveillance-like.
  - Class **`38 smoking`**, plus look-alikes: 1 eating food with a fork, 3 taking medicine (an inhaler-like proxy), 4 drinking water, 10 brushing teeth, 14 putting on cosmetics, 15 putting on lipstick, 35 talking on the phone, 36 playing with a mobile phone, 40 rubbing face with hands.
  - RGB AVIs are 640×360. RGB is 433 GB in total; 2D OpenPose skeletons are 18.4 GB.
  - Access: print and sign the EULA (on Drive), scan it and send it to jhcho@kist.re.kr. Research use only, no third-party transfer.
  - **The licence expires 31 Dec 2026, after which the data must be deleted.** Whether you can download one class at a time and how fast they reply are both UNVERIFIED.
  - This is the only other smoking set I found with far-ish fixed cameras. It is synthetic, though.
- **Okutama-Action.** http://okutama-action.org/
  - Drones at 10–45 m altitude; 4K at 30 fps; 12 classes. Drinking is confirmed in the paper text. A phone "Calling" class is UNVERIFIED because the class list is a figure I could not parse. No smoking.
  - Licence CC BY-NC-SA 3.0. Direct downloads: 1280×720 frames for train (5.3 GB) and test (1.5 GB).
  - Use: very-far negatives for testing.
- **TinyVIRAT-v2 (UCF CRCV).** Low-resolution clips cut from security footage; 26 classes.
  - `specialized_talking_phone` has 678 training clips and `specialized_texting_phone` 3,722. Crops are about 72–116 px. No smoking.
  - The current download link and licence are UNVERIFIED: https://www.crcv.ucf.edu/research/projects/tinyvirat-low-resolution-video-action-recognition/
- **MMAct.** 37 classes, filmed by 4 cameras in the room's top corners plus an egocentric camera. Has talking on phone and using phone; no smoking. Access procedure UNVERIFIED.
- **HAA500.** Has `smoking_inhale` and `smoking_exhale` (20 YouTube clips each). Close-up, but useful for stage-wise labels. Licence UNVERIFIED.
- **Leads for real far-view smoking footage, e-mail only:**
  - GTU VisLab (Türkiye) has a "smokers vs non-smokers" surveillance-video database. It is not on their public datasets page; contact vislab[at]bilmuh.gtu.edu.tr. https://bilmuh.gtu.edu.tr/vislab/pages/detection-of-smokers-from-surveillance-videos.html
  - Khmelnytskyi National University, Ukraine: Kok, Kadynska, Zalutska, Mazurets (2025), a ViT for smoking detection in surveillance video. Whether their data is available is UNVERIFIED. They are Ukrainian colleagues, so it is worth an e-mail. https://elar.khmnu.edu.ua/handle/123456789/18984
- **Checked, no smoking class:**
  - Korea AI-Hub abnormal-behaviour CCTV (12 classes).
  - Charades.
  - Toyota Smarthome.

## 3. Corrected shortlist

1. **UAV-Human → TRAIN + TEST.**
   - Accept the terms on the site.
   - Pull the 17 classes (5.32 GB) from the **official** Drive with range requests, plus `Skeleton.zip` (0.66 GB).
   - Train and test on the Cross-Subject-v1 split.
   - Optionally range-pull the same classes from NightvisionVideos as a CCTV-like infrared proxy (size UNVERIFIED).
2. **MEVA phone clips → TEST (far, real CCTV, hard negatives).**
   - Use the annotations to pick clips with `person_talks_on_phone` or `person_texts_on_phone` (about 2–3 GB), CC BY 4.0.
   - They can also serve as extra negatives in training.
3. **KIST SynADL → TRAIN (synthetic surveillance views; smoking plus 8 look-alikes).**
   - Send the signed EULA today.
   - If access comes through, take skeletons and RGB for the smoking and look-alike classes only, and finish before the licence ends on 31 Dec 2026.
   - If there is no reply within a week, skip it.
4. **ModelScope DAMO detector → baseline / pseudo-labeller** on UAV-Human and on your own consented CCTV-style recordings (about 0.1–0.5 GB).
5. **Okutama-Action → TEST (very-far drone negatives: drinking, possibly phone).**
   - Download the 720p frames (6.8 GB).
   - Report how the keypoint and gesture pipeline degrades as the person gets smaller.
6. **3MDAD side RGB day → optional cross-domain TEST (in-cabin, medium range).**
   - 50 smoking sequences with head and hand boxes, useful for checking the stage-wise analysis.
   - Ask the author for the RGB1 archive (4.02 GB); per-frame Kaggle download is impractical.
   - Skip it if there is no reply.

**Skip:**
- 100-Driver (images only).
- ICVL (the server doesn't respond).
- STAIR (close-up; the main server is down).
- PHAD (social-media metadata).
- Kaggle vaping set (close-up stock footage).
- ECV-2022 (usable only inside its platform).
- AVA (close; at most its 260 small smoking boxes as a tiny test).
- The HF "MIT" mirror.

**Budget:** items 1, 2, 4 and 5 come to about 16 GB, and about 20 GB with 3MDAD, so under the 30 GB limit. KIST SynADL could exceed the budget unless only some classes can be downloaded.

**Remaining gap:** there is still no public, downloadable real-CCTV smoking video set. The real-CCTV test needs your own consented recordings, or an e-mail to GTU / KhNU.

Local evidence (scratchpad):
- `/private/tmp/claude-501/-Users-darynka-Desktop-Claude/5df7a124-cf8c-4310-ad62-6561fe7e63b5/scratchpad/far_research/uav_rgb_cd.json`
- `/private/tmp/claude-501/-Users-darynka-Desktop-Claude/5df7a124-cf8c-4310-ad62-6561fe7e63b5/scratchpad/far_research/cctv/uav_skel/`
- `/private/tmp/claude-501/-Users-darynka-Desktop-Claude/5df7a124-cf8c-4310-ad62-6561fe7e63b5/scratchpad/far_research/3mdad_files.json`
- `/private/tmp/claude-501/-Users-darynka-Desktop-Claude/5df7a124-cf8c-4310-ad62-6561fe7e63b5/scratchpad/far_research/ava_smoke_far_boxes.csv`
- `/private/tmp/claude-501/-Users-darynka-Desktop-Claude/5df7a124-cf8c-4310-ad62-6561fe7e63b5/scratchpad/fc/dl_eula/eula.pdf`
- `/private/tmp/claude-501/-Users-darynka-Desktop-Claude/5df7a124-cf8c-4310-ad62-6561fe7e63b5/scratchpad/fc/dl_phad/val_annotations.zip`

Sources:
- [UAV-Human GitHub](https://github.com/SUTDCV/UAV-Human), [UAV-Human site](https://sutdcv.github.io/uav-human-web/), [UAV-Human official Drive](https://drive.google.com/drive/folders/1QeYXeM_pbWBSSmpRr_rKHurMpI2TxAKs), [UAV-Human HF mirror](https://huggingface.co/datasets/hibana2077/UAV-Human)
- [3MDAD on Kaggle](https://www.kaggle.com/datasets/anouarbenkhalifa/3mdad-multimodal-driver-action-distraction), [100-Driver](https://100-driver.github.io/), [ICVL paper](https://arxiv.org/pdf/1710.03383)
- [AVA v2.2 annotations](https://s3.amazonaws.com/ava-dataset/annotations/ava_v2.2.zip), [STAIR Actions](https://github.com/STAIR-Lab-CIT/STAIR-actions), [PHAD](https://uark-cviu.github.io/projects/PHAD/), [Kaggle vaping video set](https://www.kaggle.com/datasets/oussemahidouri/dataset-videos-vaping)
- [MEVA licence](http://mevadata.org/resources/MEVA-data-license.txt), [MEVA data repo](https://gitlab.kitware.com/meva/meva-data-repo), [SPHAR](https://github.com/AlexanderMelde/SPHAR-Dataset)
- [DAMO ModelScope model](https://modelscope.cn/models/damo/cv_ResNetC3D_action-detection_detection2d), [PP-Human action docs](https://github.com/PaddlePaddle/PaddleDetection/blob/release/2.8/deploy/pipeline/docs/tutorials/pphuman_action_en.md), [Tianchi 89271](https://tianchi.aliyun.com/dataset/89271)
- [ElderSim / KIST SynADL](https://ai4robot.github.io/ElderSim/), [Okutama-Action](http://okutama-action.org/), [TinyVIRAT](https://www.crcv.ucf.edu/research/projects/tinyvirat-low-resolution-video-action-recognition/)
- [GTU VisLab smoker detection](https://bilmuh.gtu.edu.tr/vislab/pages/detection-of-smokers-from-surveillance-videos.html), [KhNU 2025 paper](https://elar.khmnu.edu.ua/handle/123456789/18984), [Roboflow forum thread](https://discuss.roboflow.com/t/request-access-to-smoking-cctv-dataset-for-yolov8-based-smoking-detection/10661)