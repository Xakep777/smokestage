# Fact-check: far-distance smoking datasets (re-verified 2026-10-15)

## Bottom line
- **UAV-Human is still the only dataset you can download today** that has a smoking class, look-alike classes and people at a distance. All of its decision-relevant numbers held up when I re-measured them from the source.
- **The report wrongly listed KIST SynADL as unavailable.** Its project page works today, and the data is released after you sign a licence form and email it. But that licence ends on 31 Dec 2026.
- **AVA is not a usable source of far-away people.** Only about 3% of its smoking person boxes are smaller than a third of the frame height.
- **UCF-Crime + UCA:** one smoking video was missed (`Arrest011`). The UCA captions carry an Apache-2.0 licence, which the report had as unknown.

My re-check files (zip listings, AVA annotations, SynADL licence PDF, fresh UCA captions) are in `/private/tmp/claude-501/-Users-darynka-Desktop-Claude/5df7a124-cf8c-4310-ad62-6561fe7e63b5/scratchpad/factcheck/` (`dl/` and `scripts/`).

## 1. Checked claims

| # | Claim in the report | Verdict | Evidence I checked |
|---|---|---|---|
| 1 | UAV-Human site, repo and Drive folder `1QeYXeM_…` are live, with no form | CONFIRMED | The live site links the folder. It contains `ActionRecognition/{RGBVideos, FisheyeVideos, NightvisionVideos, Skeleton}` and other tasks. |
| 2 | Smoking class is `A125: smoke`, 150 RGB clips | CONFIRMED | I read the file listing from the end of `all_rgb.zip.010` myself: 22,476 clips, 155 classes, A125 = 150. Under cross-subject-v1, smoking splits **110 train / 40 test** across 109 subjects (new number). |
| 3 | Look-alike class names and counts (A000 175 … A145 135, 16 classes) | CONFIRMED | All 16 names (GitHub README) and counts (zip listing) match exactly. |
| 4 | RGB 43.76 GB; 14 classes = 4.38 GB; Drive allows partial (range) downloads | CONFIRMED | Part sizes 9 × 4,697,620,480 B + 1,485,081,680 B; server answers range requests (HTTP 206). The 14 classes are **2,223 clips, 4.38 GB**. Fisheye 40.26 GB and Skeleton.zip 656,613,827 B also confirmed. Night-vision size not re-checked. |
| 5 | Resolutions, drone height 2–8 m, 45 sites | CONFIRMED | Paper: RGB 1920×1080, depth/IR 640×576, fisheye and night-vision 640×480, 17 keypoints. |
| 5b | FPS UNVERIFIED | PARTLY RESOLVED | The video file header of the first RGB clip says 60 fps, 1920×1080, 256 frames, MPEG-4 codec, about 0.9 MB. The real capture rate is still unverified. |
| 6 | Person size: nose-to-ankle median 287 px, about 27% of frame height | CONFIRMED | Re-ran the measurement on the same 22 skeleton files: 287 px (range 141–459). |
| 6b | "Ear-to-ear 1.6% of width vs head 26% in your current data" | CORRECTED | This is not a like-for-like comparison. Ear-to-ear drops to 4.7 px when the face is in profile, so it understates head size. Use body height (27% of frame height) as the scale measure. For comparison, the MEVA paper's CCTV example actor is 89–301 px tall in 1080p, i.e. 8–28%. So UAV-Human is **medium-far from an elevated view**, at the near end of the CCTV range. |
| 7 | Licence terms | CONFIRMED, wording refined | Live site text: non-commercial scientific research only; showing videos or images allowed "only in academic publications **or presentations**" (so defence slides are fine); no sharing or redistribution; no altered new dataset without written consent; downloading means agreeing. |
| 8 | Hugging Face mirror `hibana2077/UAV-Human` is tagged MIT | CONFIRMED | Hugging Face API shows the MIT tag plus `all_rgb.zip`, `classes_map.csv`, `split.json`. Don't use it; it conflicts with the no-redistribution terms. |
| 9 | ETRI class 38 "담배 피기" (smoking) | CONFIRMED | Official class table image. Look-alike IDs 1, 3, 4, 10, 13, 14, 15, 35, 36, 40 also confirmed. |
| 10 | ETRI: 112,620 samples, 55 classes, 100 subjects, RGB 2.33 TB, skeleton 20.83 GB, 1.5–3.5 m distance, cameras at 0.7 / 1.2 m | CONFIRMED | Official page. |
| 11 | ETRI access: sign up on nanum.etri.re.kr, signed agreement, approval; or send an HDD by post | CONFIRMED | Guideline PDF. Downloads come as 3 separate parts (RGB, Depth, Skeleton+BodyIndex); the full set is 4.44 TB; a posted HDD is returned within 5 days of arrival. The portal still timed out from here today. Downloading per class: UNVERIFIED. |
| 12 | ETRI LivingLab: 8,622 samples, real homes, 1.5–3.5 m | CONFIRMED | Official page; the page also gives the total size as 567.13 GB. |
| 13 | ICVL: 1280×640 at 15 Hz, about 7 h, 12 scenes, rooftop / high-pole cameras, 387/50/60 videos, 1,793 subjects, `smoking` and `texting` labels, "publicly available" | CONFIRMED | arXiv 1710.03383, full text and Table 1. |
| 13b | ICVL-4 (phoning, smoking, texting, dumping; 805/86 clips; 13 categories; 497 videos) | CONFIRMED | arXiv 1901.06882. |
| 13c | ICVL can actually be obtained | UNVERIFIABLE | vision.inha.ac.kr timed out. The redirect target `hikim60.cafe24.com/wp` serves a JavaScript bot check, which I did not bypass. No mirror exists: the Hugging Face "PA-ICVL" set is unrelated cartoon images. |
| 14 | UCA repo is live; licence UNVERIFIED | CORRECTED | The README states the **UCA annotations are Apache-2.0**. The UCF-Crime videos themselves still have no stated licence (UNVERIFIED). |
| 14b | `UCF_Crimes.zip` is 102.96 GB and supports range requests | CONFIRMED | 102,957,372,377 B, HTTP 206. |
| 14c | The 12 smoking videos total 2.09 GB | CONFIRMED | 2.095 GB from the zip listing. `Normal_Videos397` has 13 smoking or lighting lines (00:43–04:15 and 18:00–19:59). |
| 14d | The list of smoking videos is complete | CORRECTED | **Missed `Arrest011`**: "A man in a red shirt smokes at the door", 00:00–00:24.5, 15.3 MB. Also, `Normal_Videos123` is partly a shop selling cigarette packs, not smoking, and `RoadAccidents042` is a bus driver (in-cabin view). |
| 15 | AI Hub 477: smoking (흡연) 720 clips, 3 FPS, 1–3 min, Korean nationals only ("내국인만 데이터 신청이 가능합니다") | CONFIRMED | Live AI Hub page. |
| 16 | KIST SynADL page returns 404, availability unverified | **CORRECTED** | https://ai4robot.github.io/ElderSim/ returns 200 today. 55 classes including 38 "smoking"; 462,200 videos; RGB 640×360 AVI, 433 GB; 2D/3D skeleton JSON 18–24 GB each. The Drive folder holds only `EULA_SynADL.pdf`. Process: print, sign, scan, email; contact jhcho@kist.re.kr. Research use only, no transfer. **Licence valid until 31 Dec 2026, after which the data must be deleted.** 8 of the 28 viewpoints are CCTV-style room corners at 1.5 m and 2.2 m (arXiv 2010.14742). |
| 17 | arXiv 2508.11696 is withdrawn and image-only | CONFIRMED | Withdrawn for "critical inconsistencies"; 8,124 images. |
| 18 | TinyVIRAT-v2: 1.57 GB direct download; phone 678/124, texting 3,722/452; median clip size about 112 px | CONFIRMED | Size is 1,572,260,764 B; counts re-counted from the annotation files. Licence: UNVERIFIED. |
| 19 | MEVA: CC BY 4.0, anonymous S3 bucket, actor 89–301 px | CONFIRMED | mevadata.org and an S3 listing (example clip about 130 MB). |
| 20 | Toyota Smarthome: request form with a work email, Gmail ignored, about 3-day reply, 640×480, 7 cameras; class counts | CONFIRMED | Live project page and the split lists. Extra detail: the cameras are Kinect v1; if your work email runs on Gmail, add your supervisor's name and email to the request. |
| 21 | Charades counts and 480p zip size | CONFIRMED | c019's real name is "Talking on a phone/camera". Zip is 16,339,546,533 B. |
| 22 | AVA v2.2 class IDs: smoke 54, drink 27, eat 29, answer phone 15, text 57 | CONFIRMED | All five are in the 60-class evaluation list. |
| 22b | AVA: "pick only small, far people" | **CORRECTED** | Smoking boxes have a median height of 0.77 of the frame. Only 100 of 2,991 (train) and 22 of 707 (val) smoking boxes are under 1/3 of frame height. Drink, eat and phone look the same. AVA is effectively close-up. |
| 23 | MMAct: 4 corner surveillance cameras, 1080p30, phone classes | CONFIRMED | Paper and site. Whether it has a "drinking" class is still UNVERIFIED. |
| 24 | Okutama: drone at 10–45 m, 4K 30 fps, Drinking and Reading | CONFIRMED | "Calling" class: UNVERIFIED. Licence: UNVERIFIED (not stated in the official README). Data is on Dropbox, including 1280×720 frames. |

## 2. Candidates the report missed
- **KIST SynADL** (correction of row 16): it can be obtained by emailing the signed licence form. It is the only option with smoking plus the same look-alikes from CCTV-style corner views, but it is synthetic and indoors.
- **UCA `Arrest011`**: an extra real-CCTV smoking clip (see row 14d).
- **Moments in Time** has `smoking`, `drinking`, `eating`, `coughing`, `sneezing`, `yawning`, `chewing`, `licking` and `telephoning` (official category list, 305 classes). These are 3-second web clips, mostly close-up, and need a request form. Low priority for distance.
- **GTU VisLab (Ar & Akgul), "Detection of Smokers from Surveillance Videos"**: smoker and non-smoker surveillance videos exist, but they are not on the lab's released-datasets page. Contact vislab@bilmuh.gtu.edu.tr. Availability UNVERIFIED.
- **Related Ukrainian work, not a dataset:** Kok, Kadynska, Zalutska, Mazurets (Khmelnytskyi National University, 2025), "Object-Oriented Intelligent System for Automated Control of Smoking by Video Data", a ViT approach (https://elar.khmnu.edu.ua/handle/123456789/18984). Useful to cite; no data released that I could find.
- **Still no public real-CCTV video dataset with smoking** turned up in fresh searches; the ones that exist are image-only.

## 3. Corrected shortlist

| Rank | Dataset | Plan |
|---|---|---|
| 1 | **UAV-Human** | **Train + in-domain test.** Download today: `Skeleton.zip` (0.66 GB) plus the 14-class RGB by range requests (4.38 GB, 2,223 clips). Use cross-subject-v1 (smoking 110 train / 40 test). |
| 2 | **UCF-Crime + UCA captions** | **Test only, real CCTV.** Pull 13 videos (12 plus `Arrest011`, 2.11 GB). Re-check and trim the smoking segments by hand and report them as a separate small test set; 320×240. |
| 3 | **TinyVIRAT-v2** | **Train negatives + robustness test.** 1.57 GB today; far phone-call (678/124) and texting (3,722/452) crops. No smoking. |
| 4 | **ICVL (Inha)** | **Test, best real-CCTV match** (smoking, texting, phoning from rooftop cameras). Email Prof. Hakil Kim's lab today; skip if no reply within a week. |
| 5 | **ETRI-Activity3D / LivingLab** | **Train supplement at medium distance** (about 2,000 smoking samples, 1.5–3.5 m). Email dhkim008@etri.re.kr asking for class 38 plus look-alikes, or skeleton only. The portal is unreachable from here. |
| 6 | **KIST SynADL** | **Optional synthetic training augmentation** (CCTV-corner views, class 38). Email the licence form to jhcho@kist.re.kr, but only if the thesis is done before **31 Dec 2026**, when the licence ends. Otherwise skip. |

Skip for this goal:
- AVA: close-up.
- AI Hub: Korean nationals only.
- Charades: medium distance, no smoking.
- MEVA and Toyota Smarthome: no smoking. Use them only as extra negatives.

Download budget: ranks 1–3 come to about 8 GB in total.