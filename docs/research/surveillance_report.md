# Surveillance/CCTV datasets for far-distance smoking vs look-alikes: what exists, what can be obtained, and a ranked plan

**Bottom line**
- **UAV-Human** is the only public video dataset I found that has a real smoking class, many look-alike classes, people far from an elevated camera, and can be downloaded today with no form.
- You can fetch only the needed classes, about 4.4 GB, by reading parts of the archive over HTTP range requests.
- **ETRI-Activity3D** also has smoking (ID 38), but at medium distance, and access needs approval.
- **ICVL** (Inha University) is real rooftop CCTV with a smoking label, but its availability is UNVERIFIED.
- **UCF-Crime plus the UCA captions** give a small set of timestamped smoking events in real CCTV, which is good for testing.

All numbers marked (measured) come from the files themselves: zip file listings read with range requests, plus the annotation files and skeleton samples. Scratch files are in `/private/tmp/claude-501/-Users-darynka-Desktop-Claude/5df7a124-cf8c-4310-ad62-6561fe7e63b5/scratchpad/far_research/cctv/`. This is a separate subfolder because parallel agents were writing to `far_research/`.

---

## 1. Datasets with a SMOKING class

### 1.1 UAV-Human (CVPR 2021) — rank 1, usable now
- **Who made it:** Shandong University with SUTD (Singapore). Repo: https://github.com/sutdcv/UAV-Human. Site: https://sutdcv.github.io/uav-human-web/. Paper: https://arxiv.org/abs/2104.00946
- **Modality:** RGB (Azure Kinect, 1920×1080), depth and IR (640×576), fisheye (640×480, 180°), night-vision (640×480, colour by day and grey at night), and 2D skeleton with 17 COCO keypoints from a pose estimator.
  - The drone hovers at 2–8 m. There are 45 sites: streets, squares, campus, gyms and building interiors.
  - FPS: UNVERIFIED.
- **Smoking class:** `A125: smoke`, 150 clips per sensor (measured in the RGB, fisheye and night-vision zips).
- **Look-alike classes, with RGB clip counts (measured):**
  - A000 drink 175, A001 eat snacks 174, A091 drink a toast 112
  - A024 make a phone call 171, A025 play with cell phones 169
  - A062 cough 168, A063 sneeze 168, A064 yawn 167, A065 blow nose 166, A071 vomit 164
  - A045 smell 165, A047 apply cream to face 166, A036 make a shh sign 166
  - A144 wear a mask 137, A145 take off a mask 135
- **Size:** 155 classes, 22,476 clips per sensor.
- **Person size (measured, 22 smoke skeleton files):**
  - Body height from nose to ankle: median 287 px (range 141–459) in a 1080p frame, about 27% of frame height.
  - Ear-to-ear distance: median 31 px, about 1.6% of frame width. For comparison, the head in your current data is about 26% of frame width.
  - Clip length: median about 143 frames (range 106–300).
  - Verdict: far / medium-far, elevated viewpoint.
- **Licence:** SUTD terms. Non-commercial scientific research only. No sharing or redistribution. No new derived dataset without written consent. Images and video may be shown only in academic publications.
- **How to get it:** Google Drive folder https://drive.google.com/drive/folders/1QeYXeM_pbWBSSmpRr_rKHurMpI2TxAKs. Downloading means agreeing to the terms above; there is no form.
- **Sizes (measured):**

| Part | Full size | 14 needed classes only |
|---|---|---|
| RGB (`all_rgb.zip.001–.010`; 9 × 4,697,620,480 B + 1,485,081,680 B) | 43.76 GB | 4.38 GB |
| Fisheye | 40.25 GB | 4.09 GB |
| Night-vision | 38.63 GB | 3.94 GB |
| `Skeleton.zip` (all 155 classes) | 0.66 GB | — |

- **Fetching only the needed classes:** the RGB, fisheye and night zips are one zip64 archive split by bytes, and Google Drive serves ranges (HTTP 206).
  - I read the file listing from the end of the last part, so per-file offsets are known.
  - A small script can then pull only the A125 and look-alike `.avi` files (about 2 MB each).
  - The 14 classes in the table are A000, 001, 024, 025, 045, 047, 062, 063, 064, 065, 091, 125, 144, 145.
- **Obtainable in a week from Ukraine:** yes, today. Drive can show "download quota exceeded"; if so, retry later.
- **Unofficial mirror:** Hugging Face `hibana2077/UAV-Human` has `all_rgb.zip` (43.8 GB) and is tagged "MIT". That conflicts with the no-redistribution terms, so use the official Drive.
- **Caveats:**
  - Drone, not a fixed CCTV mount; actions are performed on request.
  - Usually one smoking gesture per short clip.
  - The skeleton has only wrists for the hands, no hand landmarks. That is still enough for a wrist–nose stage analysis.
  - Official splits: cross-subject v1 and v2 in the README.

### 1.2 ETRI-Activity3D (IROS 2020) and ETRI-Activity3D-LivingLab — rank 2, medium distance, access uncertain
- **Who made it:** ETRI, Korea. Pages: https://ai4robot.github.io/etri-activity3d/ and https://ai4robot.github.io/etri-activity3d-livinglab/. Paper: https://arxiv.org/abs/2003.01920
- **Smoking class:** ID 38 "담배 피기" (smoking). Confirmed from the official class table `/resources/activities_55.png`, saved as `activities_55.png`.
- **Look-alike classes:** 1 eating with spoon or fork, 3 taking medicine, 4 drinking water or a beverage, 10 brushing teeth, 13 wiping face or head with a towel, 14 applying cosmetics, 15 applying lipstick, 35 making or answering a phone call, 36 using a smartphone, 40 rubbing face with both hands.
- **Size:** 112,620 samples, 55 classes, 100 subjects (50 aged 64–88), 8 Kinect v2 views. That is roughly 2,000 per class on average; the exact count per class is UNVERIFIED.
- **Distance:** 1.5–3.5 m, cameras 0.7 m and 1.2 m high (robot height). Verdict: **medium, not CCTV-far**.
- **Format and size:** RGB 1920×1080 MP4 totals 2.33 TB (about 42 GB per class on average). Skeleton CSV (25 Kinect joints) totals 20.83 GB.
- **LivingLab:** real homes of elderly people living alone. 8,622 samples, the same 55 classes. RGB 42.4 GB, skeleton 5.49 GB, same 1.5–3.5 m distance.
- **How to get it:** the official guideline PDF says sign up at https://nanum.etri.re.kr, submit a signed agreement, and wait for approval. ETRI can also copy the data to an HDD you post to them in Korea.
  - nanum.etri.re.kr refused connections from here on both port 80 and 443.
  - Contact: dhkim008@etri.re.kr.
  - Whether you can download only class 38 is UNVERIFIED.
- **Licence:** agreement terms UNVERIFIED. The data was built under IRB approval.
- **Obtainable in a week:** UNCERTAIN. It depends on the portal being reachable from Ukraine and on the approval time.

### 1.3 ICVL surveillance dataset (Inha University) — rank 3, the best scene match, availability UNVERIFIED
- **Who made it:** Jin, Li and Kim, "Real-Time Action Detection in Video Surveillance using Sub-Action Descriptor with Multi-CNN", https://arxiv.org/abs/1710.03383
- **What it is:** real, unscripted CCTV from cameras on rooftops and high poles. 12 scenes (7 outdoor, 5 indoor), 1280×640 at 15 Hz, about 7 hours. 497 videos (387 train / 50 val / 60 test), 1,793 subjects. Person boxes and sub-action labels on every frame.
- **Smoking class:** sub-action `smoking`.
- **Look-alike classes:** `texting`. A later paper describes 13 categories and names phoning, smoking, texting and dumping.
- **Subset used elsewhere:** "ICVL-4" (phoning, smoking, texting, dumping) has 805 train and 86 val clips. It was used by Seoul National University and ETRI in 2019 (https://arxiv.org/abs/1901.06882), so the data has been shared before.
- **Person size:** far (elevated cameras looking down at the ground). No pixel numbers are published.
- **Licence:** UNVERIFIED.
- **How to get it:** the paper says it is "publicly available" at http://vision.inha.ac.kr. That site redirects to hikim60.cafe24.com/wp, which sits behind a JavaScript bot check that I did not bypass. Open it in a browser, or email Prof. Hakil Kim's lab at Inha.
- **Size:** UNVERIFIED.
- **Obtainable in a week:** UNCERTAIN; it depends on the authors replying.

### 1.4 Real CCTV smoking events: UCF-Crime videos + UCA captions — rank 4, test use only
- **Who made it:** UCF-Crime is from UCF CRCV, https://www.crcv.ucf.edu/research/real-world-anomaly-detection-in-surveillance-videos/. UCA captions (CVPR 2024): https://github.com/Xuange923/Surveillance-Video-Understanding
- **What it is:** UCF-Crime has no smoking class. Its 13 classes are Abuse, Arrest, Arson, Assault, Burglary, Explosion, Fighting, RoadAccidents, Robbery, Shooting, Shoplifting, Stealing, Vandalism, plus Normal. Resolution 320×240 per the MEVA paper's comparison table.
- **What I found in the UCA captions** (downloaded to `uca/`): about 12 videos with people smoking, with timestamps to 0.1 s. For example:
  - `Normal_Videos397`: a man at the steps raises his hand and takes a puff about 8 times between 01:47 and 04:15, plus three lighting events.
  - `Normal_Videos396`: lighting at 19:05; four people smoking at 25:20–25:40.
  - `Normal_Videos171`: several smoking segments between 00:49 and 19:35.
  - Also `Normal_Videos097`, `123`, `172`, `388`, `565`, `Vandalism008`, `Stealing043`, `RoadAccidents042`, `Explosion009`.
- **Look-alikes:** a rough keyword search of the captions found about 50 drinking lines, about 91 eating lines and about 140 phone-call lines. These need manual checking.
- **Person size:** far, real CCTV at low resolution.
- **How to get it:** `http://www.crcv.ucf.edu/data1/chenchen/UCF_Crimes.zip` is 102.96 GB but supports range requests. The 12 smoking videos total **2.09 GB (measured)** and can be pulled individually.
- **Licence:** UNVERIFIED.
- **Obtainable in a week:** yes. It is too small for training (about 35 events), but good as a real-CCTV test set.

### 1.5 Has smoking, but not obtainable or not real
- **AI Hub "공원 주요시설 및 불법행위 감시 CCTV" (park surveillance CCTV), dataSetSn=477:** smoking (흡연) 720 clips, 1–3 min each, **3 FPS**, bounding-box JSON, staged with CCTV framing. The page says "내국인만 데이터 신청이 가능합니다", i.e. Korean nationals only. **Not obtainable.** https://aihub.or.kr/aihubdata/data/view.do?dataSetSn=477
- **KIST SynADL (ElderSim):** synthetic, the same 55 ETRI classes including "smoke". 462k RGB videos at 640×360, 20 fps. 28 viewpoints, 8 of them surveillance views from room corners. The project page https://ai4robot.github.io/ElderSim now returns 404, so availability is UNVERIFIED. Paper: https://arxiv.org/abs/2010.14742
- **Fire-exit CCTV smoking paper** (https://arxiv.org/abs/2508.11696): images only, and the paper is **withdrawn**.
- **CEUR 2019** (Pyataeva): no data released; it used HMDB51.
- **Image-only sets:** Roboflow "Smoking-CCTV-Detection" (207 images, CC BY 4.0, reported as private now), Mendeley Smoker Detection, Chinese CSDN sets. Not video.

## 2. Far or CCTV datasets without smoking — negatives (look-alikes)

| Dataset | Look-alike classes (counts) | Person size | Access, size, licence |
|---|---|---|---|
| **TinyVIRAT-v2** (UCF CRCV, from VIRAT + MEVA security cameras) | `specialized_talking_phone` train 678 / val 124; `specialized_texting_phone` 3,722 / 452. 26 classes, 26,355 clips. No eating, drinking or smoking. (measured from `tiny_*_v2.json`) | **Far:** crops ≤128 px, median max side about 112 px | Direct zip `https://www.crcv.ucf.edu/tiny-actions-challenge-cvpr2021/data/TinyVIRAT-v2.zip`, 1.57 GB. Licence UNVERIFIED. Obtainable today |
| **MEVA** (Kitware for IARPA) | person_talks_on_phone, person_texts_on_phone, person_reads_document, person_interacts_with_laptop, person_purchases. 37 activities, no smoking, drinking or eating | **Far:** 1080p; the paper's example actor is 89–301 px tall depending on camera | CC BY 4.0. Public S3 bucket `mevadata-public-01`, anonymous access checked. 5-min clips of 70–200 MB; 542 GB total, so fetch selected clips. https://mevadata.org |
| **MMAct** (Hitachi, ICCV 2019) | talking on phone, using phone (37 classes; drinking not found, UNVERIFIED) | Medium-far: 4 commercial surveillance cameras in the top corners of a 6×8 m room, 1080p30 | Google form, link sent by email. Academic use only. Size UNVERIFIED. https://mmact19.github.io/2019/ |
| **Toyota Smarthome (trimmed)** (INRIA/Toyota) | Drink.Fromcup 2,241, Frombottle 341, Fromcan 325, Fromglass 65; Eat.Attable 617, Eat.Snack 216; Usetelephone 451; Takepills 344 (counts from the official cross-subject split lists) | Medium-far: 7 fixed cameras; the paper notes large camera-to-subject distance and occlusion. 640×480; fps UNVERIFIED | Request form; a work or university email is required (Gmail requests are ignored); reply in about 3 days. Academic licence. Size UNVERIFIED. https://project.inria.fr/toyotasmarthome/ |
| **Okutama-Action** (drone, 10–45 m altitude, 4K at 30 fps) | Drinking, Reading (confirmed); "Calling" UNVERIFIED | Very far | okutama-action.org; licence CC-BY-NC-3.0 according to the SPHAR README |
| **NTU RGB+D 120** | A1 drink water, A2 eat meal/snack, A3 brushing teeth, A28 phone call, A29 play with phone/tablet, A37 wipe face, A41 sneeze/cough, A103 yawn, A105 blow nose | Medium: cameras 0.5–2.3+ m high, 2.0–4.5 m away (paper Table 3) | Form plus release agreement. Skeleton 5.8 + 4.5 GB; RGB 136 + 124 GB. https://rose1.ntu.edu.sg/dataset/actionRecognition/ |
| **Charades** | c019 talking on phone 259, c106 drinking 1,434, c156 eating 1,209, c065 eating sandwich 570, c129 taking medicine 199, c153 sneezing 818 (measured) | Medium (home videos) | Direct download; 480p zip 16.3 GB |

## 3. Checked and ruled out (no smoking)
- **No smoking class:** XD-Violence (6 violence classes), NWPU Campus (28 anomaly classes, no "smok" in the paper), SPHAR (14 classes), PKU-MMD (51 classes, no smoking), VIRAT.
- **"Smoke" means fire smoke:** UBnormal.
- **Korean nationals only:** AI Hub subway-station CCTV and AI Hub "지능형 관제" (intelligent-monitoring) CCTV.

## 4. Covered elsewhere (for other agents)
- **AVA v2.2:** `smoke` (id 54), `drink` 27, `eat` 29, `answer phone` 15, `text on/look at a cellphone` 57. It has person boxes, so you can pick only small, far people.
- **HabitAction** (TV clips): Eat fingers (nail biting), Cover mouth, Touch nose and similar.
- **Public Health Advocacy Dataset:** 5,730 TikTok and YouTube videos about tobacco. No download link found; the CC BY 4.0 licence on arXiv applies to the paper.

## 5. Recommended plan (within 30 GB)
1. **Today, about 5–13 GB:**
   - UAV-Human `Skeleton.zip` (0.66 GB).
   - RGB for the 14 classes by range requests (4.38 GB). Optionally also night-vision (3.94 GB) or fisheye (4.09 GB) for the same classes.
   - Train and test the far model on this with the cross-subject-v1 split.
2. **Today, about 1.6 GB:** TinyVIRAT-v2, as far phone-call and texting negatives and for testing on low-resolution crops.
3. **Today, about 2.1 GB:** the 12 UCF-Crime videos with the UCA timestamps, as a real-CCTV test set for smoking (report it separately as a small test).
4. **Optional, a few GB:** selected MEVA clips (CC BY 4.0) with phone, texting and reading activities.
5. **Send requests today:**
   - ICVL: Inha University (Prof. Hakil Kim's lab).
   - ETRI-Activity3D or LivingLab: dhkim008@etri.re.kr; ask for class 38 plus the look-alike classes, or skeleton only.
   - Toyota Smarthome: request form, using your university email.

The total for items 1–4 is about 9–18 GB.

**Method risk:** with ears about 31 px apart, MediaPipe Hands and FaceMesh probably won't work. Use person detection, then crop and upscale before MediaPipe Pose, and build the stage analysis on wrist–nose and wrist–ear distances. UAV-Human's 17-point skeleton already provides these.

## 6. Local files (annotations and class lists only)
All in `/private/tmp/claude-501/-Users-darynka-Desktop-Claude/5df7a124-cf8c-4310-ad62-6561fe7e63b5/scratchpad/far_research/cctv/`:
- `uavhuman_README.md` — UAV-Human class list and splits
- `uav_skel/` — 22 smoke skeleton files used for the size measurements
- `activities_55.png` — ETRI class table
- `etri_guide.pdf`, `ll_guide.pdf` — ETRI download guidelines
- `tv2_class_map.json`, `tv2_train.json`, `tv2_val.json` — TinyVIRAT-v2 classes and annotations
- `uca/UCFCrime_{Train,Val,Test}.txt` — UCA captions
- `charades_ann/` — Charades annotations
- `tsh/` — Toyota Smarthome split lists

Scripts are in `/private/tmp/claude-501/-Users-darynka-Desktop-Claude/5df7a124-cf8c-4310-ad62-6561fe7e63b5/scratchpad/cctv_scripts/`. `zipget.py` fetches one file from a remote zip by range request.