# Large action-recognition datasets for "smoking vs look-alike" actions: survey and recommendation

**Main finding:** use Kinetics, through the CVDF S3 mirror. For Kinetics-600 and Kinetics-700-2020, the mirror has **one tar file per class**. Twelve core classes come to about 11.3k distinct clips and about 18.5 GB.

**Main risk:** in the Kinetics-700-2020 validation set, **38 of the 48 "smoking" clips are the same clips as in Kinetics-400 train**. That is the same YouTube ID and the same time segment. So K700 validation "smoking" cannot be used to test a model pretrained on Kinetics-400.

All counts below come from annotation files I downloaded and counted myself. The files are under `/private/tmp/claude-501/-Users-darynka-Desktop-Claude/5df7a124-cf8c-4310-ad62-6561fe7e63b5/scratchpad/research/` (subfolders `kinetics/`, `ava/`, `hmdb/`, `charades/`, `ucf101/`, `anet/`, `hacs/`, `epic/`, `mit/`, `ssv2/`). The scripts that produced the numbers are in `.../research/scripts/`.

---

## 1. Kinetics-400 / 600 / 700-2020

### 1.1 Sources and how to download today without YouTube
- **Annotation files** (counted locally):
  - K400: `https://s3.amazonaws.com/kinetics/400/annotations/{train,val,test}.csv`
  - K600: `https://s3.amazonaws.com/kinetics/600/annotations/{train,val,test}.csv`, plus `train.txt` and `val.txt`
  - K700-2020: `https://s3.amazonaws.com/kinetics/700_2020/annotations/{train,val,test}.csv`
  - All are listed at https://github.com/cvdfoundation/kinetics-dataset.
  - The K400 test CSV has labels. The K600 and K700-2020 test CSVs have no `label` column (checked locally).
- **How the video archives are organised:**
  - **K400:** 242 train / 20 val / 39 test archives named `part_N.tar.gz`, about 1000 videos each, **not grouped by class** (http://s3.amazonaws.com/kinetics/400/readme.md). Total sizes from HEAD requests: train 370.3 GB, val 30.4 GB, test 56.1 GB. To get the K400 "drinking" or "drinking beer" clips you would have to download everything.
  - **K600:** "Train and Val folders contain one tar file for each class… name of each tar is the same as the class name" (http://s3.amazonaws.com/kinetics/600/readme.md).
    - URL pattern: `https://s3.amazonaws.com/kinetics/600/{train,val}/<class name URL-encoded>.tar.gz`. Example: `smoking.tar.gz` is 896,241,437 bytes (HEAD returned 200).
    - The CVDF README introduction says it hosts only K400 and K700-2020, yet the K600 per-class tars exist and respond to HEAD.
    - The files actually inside each archive are listed in `.../600/annotations/train.txt` and `val.txt`. The README marks `train.csv` as incomplete.
  - **K700-2020:** "700 tar files, each for one action class". Original sizes are 603 GB train, 48 GB val and 59 GB test. The videos were downloaded in Sept 2020 (http://s3.amazonaws.com/kinetics/700_2020/K700_2020_readme.txt).
    - URL pattern: `https://s3.amazonaws.com/kinetics/700_2020/{train,val}/k700_{split}_NNN.tar.gz`, where **NNN is the 1-based index of the class in alphabetically sorted order**.
    - I checked this mapping by reading the first tar header of each archive through an HTTP range request: 001 = abseiling, 559 = smoking, 561 = smoking pipe, 541 = sipping cup, 609 = talking on cell phone, 657 = using inhaler, 698 = yawning.
- **Clip format:** clips are 10 s from YouTube, with variable resolution and frame rate (https://arxiv.org/abs/2010.10864).
  - I decoded 8 clips taken from the start of the K700 smoking/sipping-cup tars and the K600 smoking tar. They were 360 px high (270–640 px wide), plus one at 1280×720. Frame rates were 6, 15, 20, 25 and 30 fps, and one clip lasted only 5.8 s.
  - **The full fps distribution is UNVERIFIED.** I recommend dropping clips under 15 fps, because short puffs need temporal resolution.
- **Hugging Face mirrors:**
  - `kiyoonkim/kinetics-400-targz` is a copy of the CVDF K400 part tars (https://huggingface.co/datasets/kiyoonkim/kinetics-400-targz).
  - `mteb/kinetics-400` is only a small subset: 3,973 train and 3,995 test clips, about 14.4 GB (https://huggingface.co/datasets/mteb/kinetics-400).
  - Neither is better than CVDF for picking out individual classes.
- **No registration is needed** on CVDF S3 (all requests above were anonymous).
- **Licence:**
  - Annotations: "licensed by Google Inc. under a Creative Commons Attribution 4.0 International License". This is a secondary source (https://hyak.uw.edu/docs/resources/data-commons/kinetics); the DeepMind Kinetics page no longer shows dataset content.
  - Videos: YouTube uploads whose copyright stays with the uploaders. K400 CSVs have an `is_cc` column; only 11 of 962 K400-train smoking clips have `is_cc=1` (counted).
  - **CVDF hosting terms: UNVERIFIED** (cvdfoundation.org failed a TLS check, and the GitHub repo has no LICENSE file).
- **Class history:**
  - K600 removed classes "too strongly overlapping with other classes, such as 'drinking'" and added "sipping cup", "smoking pipe", "sucking lolly", "talking on cell phone" and "tasting wine" (https://arxiv.org/abs/1808.01340).
  - K700-2020 guarantees at least 705 clips per class (https://arxiv.org/abs/2010.10864). The CVDF copy has fewer because some videos could not be downloaded; for example K700 smoking train has 581.
- **Classes that are absent:** no "vaping" / "e-cigarette", no "biting nails", no "drinking" / "drinking beer" after K400 (checked against all class lists).

### 1.2 Relevant classes and clip counts per split (counted from the CSVs)

| class | K400 tr | K400 val | K400 test | K600 tr* | K600 val | K700-2020 tr | K700-2020 val |
|---|---|---|---|---|---|---|---|
| smoking | 962 | 49 | 94 | 903 | 47 | 581 | 48 |
| smoking hookah | 709 | 49 | 99 | 462 | 47 | 939 | 49 |
| smoking pipe | – | – | – | 514 | 46 | 709 | 49 |
| using inhaler | – | – | – | 506 | 46 | 563 | 49 |
| drinking / drinking beer | 451 / 427 | 49 / 50 | 99 / 98 | – | – | – | – |
| drinking shots | 255 | 49 | 99 | 651 | 46 | 787 | 49 |
| sipping cup | – | – | – | 630 | 50 | 819 | 49 |
| tasting beer / tasting wine | 438 / – | 50 / – | 100 / – | 542 / 476 | 47 / 47 | 759 / 577 | 48 / 49 |
| tasting food | 463 | 50 | 100 | 508 | 45 | 906 | 47 |
| eating burger / eating chips | 716 / 600 | 49 / 50 | 99 / 99 | 645 / 526 | 46 / 46 | 936 / 842 | 46 / 48 |
| eating doughnuts / eating ice cream / eating hotdog | 379 / 777 / 420 | 49 / 50 / 50 | 100 / 100 / 100 | 644 / 566 / 699 | 47 / 50 / 44 | 812 / 971 / 773 | 48 / 48 / 50 |
| yawning | 249 | 50 | 99 | 572 | 50 | 723 | 48 |
| coughing | – | – | – | – | – | 551 | 47 |
| sneezing / blowing nose | 355 / 447 | 50 / 50 | 100 / 100 | 589 / 534 | 49 / 50 | 794 / 741 | 46 / 48 |
| brushing teeth / gargling | 999 / 281 | 50 / 50 | 100 / 99 | 976 / – | 47 / – | 979 / 579 | 48 / 50 |
| chewing gum / blowing bubble gum | – | – | – | 448 / 614 | 42 / 42 | 647 / 843 | 47 / 49 |
| sucking lolly / licking | – | – | – | 447 / 509 | 41 / 46 | 551 / 679 | 47 / 49 |
| talking on cell phone / texting / looking at phone | – / 556 / – | – / 49 / – | – / 99 / – | 578 / 472 / 412 | 47 / 50 / 47 | 724 / 589 / 551 | 48 / 49 / 50 |
| putting on lipstick / applying cream / scrubbing face | – / 328 / – | – / 50 / – | – / 100 / – | 536 / 443 / 443 | 44 / 44 / 45 | 695 / 559 / 633 | 45 / 46 / 49 |
| whistling / playing harmonica | 266 / 856 | 50 / 50 | 100 / 100 | 588 / 692 | 47 / 50 | 755 / 833 | 49 / 48 |
| adjusting glasses / cutting nails / doing nails | – / 413 / 800 | – / 49 / 49 | – / 98 / 100 | 489 / 661 / 531 | 47 / 47 / 43 | 590 / 840 / 960 | 48 / 49 / 45 |

\*The K600 `train.csv` is marked incomplete. The files actually hosted (from `train.txt`) are, for example: smoking 990/49, smoking pipe 684/50, sipping cup 739/49 (train/val).

### 1.3 Overlap between Kinetics versions (checked by YouTube ID)
- **K400 train vs K700-2020 val:** 349 clips are shared, and 340 of those have exactly the same time segment.
  - By class, the largest are: filling eyebrows 45, cooking chicken 41, **smoking 38**, pushing cart 26, and so on.
  - **38 of the 48 K700 val "smoking" clips are K400 train clips with the identical segment.** K600 train vs K700 val also shares 30 smoking clips.
  - The K700 val clips of all the other look-alike classes I checked share **0** clips with K400 train: sipping cup, drinking shots, tasting beer, eating burger, yawning, brushing teeth, texting, talking on cell phone, using inhaler.
- **K400 val vs K700 train:** 13,908 of 19,906 shared. This matches the README warning that "the k400 validation set is largely part of the k700 training set" (https://github.com/cvdfoundation/kinetics-dataset).
- **K400 test** vs K700 train: 23,806 shared; vs K700 val: 4,275 shared.
- **Clips not seen during pretraining**, after pooling the hosted K600 (train+val) and K700-2020 (train+val) clips:

| class | distinct pooled | not in K400-train | not in K400∪K600-train | not in K400∪K700-train |
|---|---|---|---|---|
| smoking | 1144 | **386** | 64 | 341 |
| smoking pipe | 857 | 856 | 171 | 148 |
| smoking hookah | 1166 | 601 | 466 | 93 |
| using inhaler | 805 | 805 | 131 | 242 |
| sipping cup | 925 | 922 | 183 | 106 |
| drinking shots | 945 | 715 | 195 | 129 |
| tasting beer | 913 | 532 | 202 | 131 |
| eating burger | 1093 | 470 | 202 | 111 |
| eating chips | 991 | 466 | 292 | 101 |
| yawning | 861 | 630 | 152 | 112 |
| talking on cell phone | 861 | 860 | 151 | 137 |
| brushing teeth | 1212 | 273 | 163 | 162 |
| sucking lolly | 754 | 754 | 108 | 203 |
| blowing nose | 843 | 455 | 178 | 86 |
| coughing (K700 only) | 598 | 598 | 598 | 47 |

- **What this means:**
  - With **Kinetics-400-pretrained** backbones there are enough unseen smoking clips (386) for an honest test set. These include PyTorchVideo X3D-XS/S/M/L, SlowFast-R50, R(2+1)D-R50 and MViT-B, all listed as K400 models (https://github.com/facebookresearch/pytorchvideo/blob/main/docs/source/model_zoo.md). They also include `MCG-NJU/videomae-base-finetuned-kinetics` and `facebook/timesformer-base-finetuned-k400`, both CC-BY-NC-4.0 according to the HF API.
  - With **K600-pretrained** backbones (for example `facebook/timesformer-base-finetuned-k600`) only 64 unseen smoking clips remain, which is too few.
  - Splits must be made by YouTube ID. **Never** report "smoking" on the official K700 val set.
  - The K600 `chewing gum` train tar is only 0.05 GB although 629 files are listed. It is probably broken (**UNVERIFIED**; prefer the K700 tar, 0.51 GB).

---

## 2. AVA v2.2 and AVA-Kinetics v1.0 (person boxes in space and time)
- **Relevant classes:** `answer phone` (15), `drink` (27), `eat` (29), `smoke` (54), `text on/look at a cellphone` (57). All five are in the 60-class ActivityNet evaluation subset (`ava_action_list_v2.2_for_activitynet_2019.pbtxt` in https://s3.amazonaws.com/ava-dataset/annotations/ava_v2.2.zip).
- **AVA format:** 430 movies (235 train / 64 val / 131 test), with "15 minutes annotated in 1 second intervals" (https://sites.research.google/gr/ava/download/).
- **Counts (boxes / keyframes / movies):**

| | smoke | drink | eat | answer phone | text/look at phone |
|---|---|---|---|---|---|
| AVA2.2 train | 2,991 / 2,775 / 102 | 2,335 / 2,008 / 154 | 3,025 / 2,453 / 138 | 3,279 / 3,256 / 97 | 415 / 402 / 42 |
| AVA2.2 val | 707 / 690 / 30 | 521 / 457 / 43 | 1,075 / 815 / 38 | 1,113 / 1,074 / 24 | 127 / 123 / 18 |

- **AVA-Kinetics:** one annotated keyframe per Kinetics clip (https://sites.research.google/gr/ava/download/). Annotation file: https://s3.amazonaws.com/kinetics/700_2020/annotations/ava_kinetics_v1_0.tar.gz.
  - "smoke" appears in 263 train / 115 val Kinetics videos. By K700 label, train is hookah 93, pipe 62, smoking 40; val is pipe 36, hookah 30, smoking 25.
  - "drink" appears in 1,064 / 209 videos; "eat" in 1,531 / 600.
  - Its main use here is a person box for choosing the smoker in clips with several people.
  - The AVA-Kinetics test labels are not public (README in the tarball).
- **Videos:** full movies on the CVDF mirror at `https://s3.amazonaws.com/ava-dataset/trainval/<file>`, with the file list in `ava_file_names_trainval_v2.1.txt` (https://github.com/cvdfoundation/ava-dataset).
  - The 132 movies with "smoke" boxes total **75.5 GB** (HEAD sum).
  - The 12 movies with the most smoke boxes total **6.1 GB** and hold 1,492 smoke, 181 drink, 241 eat and 313 phone boxes.
  - Cutting only the annotated 15-minute window with ffmpeg HTTP range requests is **UNVERIFIED**.
- **Licence:** "All datasets listed here are made available by Google Inc. under a … CC BY 4.0 license" (https://sites.research.google/gr/ava/download/). The videos are copyrighted films; **the terms for the video files are UNVERIFIED**.

---

## 3. HMDB51
- **Relevant classes:** `smoke`, `eat`, `drink`, `chew`, `talk`, `laugh`, `smile`, `kiss` (https://serre.lab.brown.edu/hmdb51.html).
- **Clips per class** (Hugging Face mirror https://huggingface.co/datasets/CVML-TueAI/HMDB51): smoke 109 (43.8 MB), drink 164, eat 108, chew 109, talk 120, laugh 128, smile 102, kiss 102.
- **Split 1** (HF datasets-server query): smoke 70 train / 30 test, drink 70 train, chew 30 test. The other values timed out and are **UNVERIFIED**; the standard protocol is believed to be 70/30.
- **Totals:** 6,849 clips (official page) vs 6,766 rows in the mirror's split metadata.
- **Format:** one sampled smoke clip was 320×240, 30 fps, 81 frames (about 2.7 s). Clips are short and taken from movies, so a full puff cycle may not fit.
- **Download:**
  - Official Google-Drive links (~2 GB) returned **404** for me.
  - The old URL `serre-lab.clps.brown.edu/.../hmdb51_org.rar` now redirects to the lab home page.
  - Working mirror: the per-class folders on CVML-TueAI above; `jili5044/hmdb51` has `hmdb51.zip`, 2.12 GB (https://huggingface.co/datasets/jili5044/hmdb51).
- **Licence:** "License: CC BY 4.0" (official page). The copyright of the movie excerpts is **UNVERIFIED**.
- **Recommended role:** an external, out-of-domain test set (smoke vs drink/eat/chew/talk).

## 4. NTU RGB+D 60/120
- **No smoking class** (https://rose1.ntu.edu.sg/dataset/actionRecognition/).
- **Look-alikes:** A1 drink water, A2 eat meal/snack, A3 brush teeth, A28 phone call, A29 play with phone/tablet, A37 wipe face, A41 sneeze/cough, A67 hush, A79 sniff/smell, A85 apply cream on face, A103 yawn, A105 blow nose, A113 cheers and drink (same page).
- **Size:** 56,880 / 114,480 samples, so about 948–954 per class (derived from the totals).
- **Data:** 1920×1080 RGB, 25-joint 3D skeletons. Skeleton download is 5.8 GB (+4.5 GB for the 120 extension); RGB is 136 + 124 GB.
- **Access:** registration and a Release Agreement are required; academic, non-commercial use only. 302 / 535 samples have missing skeletons (https://github.com/shahroudy/NTURGB-D).
- **Role:** skeleton look-alikes only (for example ST-GCN pretraining). It cannot provide smoking positives.

## 5. Charades
- **No smoking class.** Only 3 of 7,985 train scripts or descriptions mention "smok/cigar" (counted from https://ai2-public-datasets.s3-us-west-2.amazonaws.com/charades/Charades.zip).
- **Look-alikes** (train/test segments):

| class | train | test |
|---|---|---|
| c106 Drinking from a cup/glass/bottle | 1,134 | 300 |
| c156 Someone is eating something | 936 | 273 |
| c065 Eating a sandwich | 459 | 111 |
| c129 Taking/consuming some medicine | 162 | 37 |
| c153 Someone is sneezing | 643 | 175 |
| c019 Talking on a phone/camera | 217 | 42 |

- **Download:** `Charades_v1_480.zip` is 16.3 GB; there is no per-class download.
- **Licence:** non-commercial (`license.txt` in the zip).

## 6. UCF101
- **No smoking, drinking or eating classes.** Weak look-alikes only, split 1 train/test: ApplyLipstick 82/32, BrushingTeeth 95/36, ShavingBeard 118/43, PlayingFlute 107/48 (https://www.crcv.ucf.edu/data/UCF101/UCF101TrainTestSplits-RecognitionTask.zip).
- **Download:** `UCF101.rar` is 6.93 GB. **Licence: UNVERIFIED.**

## 7. ActivityNet v1.3 and HACS
- **ActivityNet** (counted from https://raw.githubusercontent.com/activitynet/ActivityNet/master/Evaluation/data/activity_net.v1-3.min.json), videos train/val:

| class | videos (train / val) | segments | median segment |
|---|---|---|---|
| Smoking a cigarette | 47 / 23 | 128 | 14.3 s |
| Smoking hookah | 41 / 20 | – | – |
| Drinking beer | 38 / 19 | – | – |
| Drinking coffee | 47 / 23 | – | 5.3 s |
| Brushing teeth | 36 / 18 | – | – |
| Gargling mouthwash | 34 / 11 | – | – |
| Putting on makeup | 53 / 26 | – | – |

  - The full videos require a request form ("7-day-access … Google and Baidu drives", http://activity-net.org/download.html).
- **HACS** (`HACS_v1.1.1.zip` from https://github.com/hangzhaomit/HACS-dataset), 2-s clips:
  - Smoking a cigarette: 2,898 positive train / 77 val clips, 4,636 negative; 1,052 / 144 segments.
  - Drinking beer 517 / 35; Drinking coffee 594 / 33; Brushing teeth 4,727 / 75.
  - Videos come only through a YouTube download script or a request form. **Not usable offline without YouTube.**

## 8. Moments in Time
- **v2 has `smoking`, `drinking`, `eating`, `chewing`, `yawning`, `coughing`, `sneezing`, `telephoning`, `licking`, `biting`, `spitting`, `sniffing`, `blowing`** (305-class list: https://raw.githubusercontent.com/zhoubolei/moments_models/master/category_momentsv2.txt).
- **v1 statistics:** 3-s clips; train 802,264 (500–5,000 per class), val 100 per class (https://arxiv.org/abs/1801.03150).
- **Access:** application form (https://mmaction2.readthedocs.io/en/latest/dataset_zoo/mit.html). The site moments.csail.mit.edu refused the connection. **Per-class counts, size and licence are UNVERIFIED.**

## 9. Datasets checked and found not useful
- **Something-Something v2:** 174 templates, none about the mouth or smoking (https://raw.githubusercontent.com/open-mmlab/mmaction2/main/tools/data/sthv2/label_map.txt).
- **EPIC-Kitchens-100:** egocentric; verb "eat" has 143 train / 19 val segments and "drink" 53 / 6; no smoking narrations (https://github.com/epic-kitchens/epic-kitchens-100-annotations).
- **UCF-Crime:** 13 anomaly classes, for example fighting and burglary; no smoking in the abstract (https://arxiv.org/abs/1801.04264). The full class list was not opened.
- **Toyota Smarthome:** 31 classes including Drink (from can/bottle/glass/cup) and Eat.snack; no smoking mentioned in the paper. Access needs a request form and an institutional email; academic use only (https://project.inria.fr/toyotasmarthome/).
- **UAV-Human:** has a "smoking" class among 155. It is filmed from drones, has 17-keypoint skeletons and 67,428 sequences (https://arxiv.org/abs/2104.00946). **Access terms UNVERIFIED.**

---

## 10. Ranked recommendation for an M4 laptop

1. **MAIN dataset: Kinetics, using the per-class CVDF tars of K600 (train+val) and K700-2020 (train+val).** Remove duplicates by YouTube ID.
   - **Core 12 classes:** smoking (1144), sipping cup (925), drinking shots (945), tasting beer (913), eating burger (1093), eating chips (991), using inhaler (805), yawning (861), talking on cell phone (861), brushing teeth (1212), sucking lolly (754), blowing nose (843).
   - That is **11,347 distinct clips** in **18.5 GB**, counting duplicate clips across the K600 and K700 tars (HEAD sums).
   - **Optional extra classes (13.6 GB):** smoking pipe, smoking hookah (both have the exhale stage, so they are hard negatives or "other smoking"), coughing, sneezing, chewing gum, putting on lipstick, whistling, eating ice cream, adjusting glasses.
   - **Split rule:** take test and val **only** from clips not in K400 train. The pool is smoking 386, sipping cup 922, drinking shots 715, tasting beer 532, eating burger 470, eating chips 466, using inhaler 805, yawning 630, phone 860, brushing teeth 273, sucking lolly 754, blowing nose 455.
   - **Suggested size:** about 100 test + 50 val + up to 300–400 train per class, so about 5.4k–6.6k clips in total. Using a K400-pretrained X3D, SlowFast, VideoMAE or R(2+1)D backbone keeps evaluation honest.
   - The training-time estimate on an M4 is my planning arithmetic, not measured: about 5.4k × 10 s ≈ 15 h of video, or about 0.54 M frames at 10 fps for pose extraction. Check pose throughput on the M4 first.
2. **AVA v2.2 subset as a second test set and source of person boxes.** Use the top 12 smoke movies (6.1 GB; 1,492 smoke boxes plus drink/eat/phone in the same films). AVA-Kinetics boxes help pick out the smoker in multi-person Kinetics clips.
3. **HMDB51 (about 2 GB from the HF mirror) as an out-of-domain test:** smoke 109 vs drink 164, eat 108, chew 109, talk 120.
4. **Optional:** NTU-120 skeletons (registration needed) as skeleton look-alikes; Charades (16.3 GB, non-commercial) for indoor drink/eat/medicine look-alikes.
5. **Avoid:** ActivityNet/HACS (YouTube or form), MiT (form, unverified), UCF101, SSv2, EPIC, UCF-Crime, Toyota Smarthome (no smoking positives).

**Gaps:** none of these large datasets has **vaping** or **nail biting**. They must come from another source, or be dropped from the class list. Kinetics "smoking" may also contain e-cigarette clips (**UNVERIFIED**); audit a sample by eye.