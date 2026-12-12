# Literature review: stage-wise analysis of hand-to-mouth gestures for telling smoking apart from look-alike actions

Scope: sections 1–5 of the task. Every factual claim has the source URL I opened next to it. Where only metadata could be checked, the item is marked. Anything I could not open is in the UNVERIFIED list at the end and is not in the main reference list.

Local evidence (extracted PDFs/text, Europe PMC full texts, Kinetics/HMDB label maps) is under `/private/tmp/claude-501/-Users-darynka-Desktop-Claude/5df7a124-cf8c-4310-ad62-6561fe7e63b5/scratchpad/research/` (subfolders `pdfs/`, `epmc/`, `classlists/`).

---

## 1. Vision-based smoking detection

### 1.1 Approaches and reported results

| Work | Input / method | Data | Reported result | What it confuses / weak points |
|---|---|---|---|---|
| Wu et al. 2010, ICPR | RGB video. Colour ratio histogram for the lit cigarette, GMM tracking, HMM over the irregular smoking motion | own videos | Real-time; the abstract gives no accuracy figure ([NTOU record](https://scholars.ntou.edu.tw/handle/123456789/24754?mode=full)) | Depends on the cigarette's colour/appearance |
| Chien, Lin, Fan 2020, JOIG 8(1) | Driver cabin, dual visible+NIR camera, YOLOv2 cigarette detector | 5,500 labelled frames | Precision 97%, recall 98%. Cigarette accuracy 96% by day vs 85% at night ([PDF](https://www.ee.nchu.edu.tw/Pic/Writings/4175_20200318051129839.pdf)) | Night and illumination. Works only if the cigarette object is visible |
| Khan et al. 2022, Sensors 22(3):892 | Still images, InceptionResNetV2 transfer learning | 1,120 images (560/560). The "NotSmoking" class deliberately holds drinking water, coughing and inhaler use | Accuracy 96.87%, precision 97.32%, recall 96.46% ([Europe PMC full text PMC8839928](https://pmc.ncbi.nlm.nih.gov/articles/PMC8839928/)) | Errors are images with a similar hand gesture plus a cigarette-coloured background and no smoke (same source) |
| Jiang et al. 2022, J. Shaanxi Normal Univ. 50(3):96–103 | AlphaPose + RetinaFace keypoints. Rules on hand–mouth distance, hand–elbow–shoulder angle and the smoking "time cycle", then a YOLOv4 cigarette-end check | self-collected | "Timely and effective"; no number in the abstract ([abstract](https://jsnu.magtech.com.cn/EN/10.15983/j.cnki.jsnu.2022111)) | Motivation: cigarette ends are too small for detection-only methods. Authors note smoking is "rhythmic and cyclical" (same source) |
| Yan et al. 2022, Sensors 22(6):2373 | Commercial-vehicle drivers, cascaded multi-CNN with a separate smoking sub-model | 117,410 day + 60,480 night images | Smoking sub-model test accuracy 98.59% (day) / 98.6% (night) ([Europe PMC PMC8955459](https://pmc.ncbi.nlm.nih.gov/articles/PMC8955459/)) | Authors state "smoking and eating can sometimes be regarded as a similar posture". Eating/drinking, smoking and taking things "intersect" (same source) |
| Fernandes et al. 2025, AAAI-25 student abstract | Wearable RGB + thermal video, fusion networks (RTFVNet) | eating vs smoking hand-to-mouth vs non-gesture | F1 88% (decision fusion), 85% (RTFVNet) ([AAAI](https://ojs.aaai.org/index.php/AAAI/article/view/35254)) | Single-modality models struggle with confounding eating/smoking gestures (same source) |

Other results from the hand-to-mouth literature (wearables, section 2) that show the same confusions:
- **Sense2Quit (smartwatch).** A baseline CNN trained without confounder data reached F1 67.06. With 15 hand-to-mouth confounders added (eating, drinking, yawning, chapstick, face scratching, adjusting glasses, phone calls, …) it reached F1 97.52 ([Europe PMC PMC12134699](https://pmc.ncbi.nlm.nih.gov/articles/PMC12134699/)).
- **puffMarker.** The orientation filter is meant to reject touching hair, fixing glasses and yawning. Eating reaches the mouth but lacks the deep inhalation of a puff ([PMC4631252](https://pmc.ncbi.nlm.nih.gov/articles/PMC4631252)).
- **RF proximity sensor (Lopez-Meyer 2013).** Most non-smoking hand-to-mouth gestures occurred during food intake. The second-largest group was during rest: nose/ear scratching, drinking ([PMC3664461](https://pmc.ncbi.nlm.nih.gov/articles/PMC3664461/)).

### 1.2 Public datasets that contain a smoking class next to look-alikes

| Dataset | Smoking class(es) | Look-alike classes | Source |
|---|---|---|---|
| Stanford-40 (images) | smoking (241 images) | drinking 256, phoning 259, brushing teeth 200, blowing bubbles 259, applauding 284 | [Yao et al. 2011 PDF, Table 4](https://people.csail.mit.edu/khosla/papers/iccv2011_yao_full.pdf). Authors note no cigarette boxes were available for their part detectors (same PDF) |
| HMDB51 | smoke | drink, eat, chew, brush_hair | [mmaction2 label map](https://raw.githubusercontent.com/open-mmlab/mmaction2/main/tools/data/hmdb51/label_map.txt); paper: [mlanthology](https://mlanthology.org/iccv/2011/kuehne2011iccv-hmdb) |
| Kinetics-400 | smoking (1,105 clips in the original release), smoking hookah (857) | drinking (599), yawning (398), brushing teeth, gargling, eating ×9 | [Kay et al. 2017](https://arxiv.org/abs/1705.06950). The class hierarchy places smoking under "head & mouth" with brushing teeth, gargling, sneezing, yawning (same PDF) |
| Kinetics-700 | smoking, smoking hookah, smoking pipe | using inhaler, yawning, brushing teeth, gargling, talking on cell phone, drinking shots, eating ×10, tasting food | [mmaction2 K700 label map](https://raw.githubusercontent.com/open-mmlab/mmaction2/main/tools/data/kinetics/label_map_k700.txt). No "vaping" class; no generic "drinking" in this map |
| Mimetics (eval only) | smoking | drinking, brushing teeth, eating cake/ice cream (713 clips, 50 classes) | [ar5iv 1912.07249](https://ar5iv.labs.arxiv.org/html/1912.07249) |

**Takeaway for the chapter.** Reported vision accuracies (85–99%) come almost entirely from small self-collected sets, binary smoking/not-smoking setups and single images. Confusions are consistently with drinking, eating, inhaler use, coughing, phone use and face touching. Night or low light, and the tiny cigarette object, are the stated failure modes. None of the vision works above reports a per-stage or per-confounder analysis.

---

## 2. Hand-to-mouth (intake/puff) gesture detection and phase structure

### 2.1 Key works

- **RisQ (Parate et al. 2014).** 9-axis wristband. Each hand-to-mouth gesture is split explicitly into **ascending → stationary (at mouth) → descending**. It uses 34 features, including stage durations and the speed, displacement, roll and pitch of each stage, to separate smoking from eating and drinking. CRF+RF: accuracy 95.74%, precision 0.91, recall 0.81 ([PMC4682919](https://pmc.ncbi.nlm.nih.gov/articles/PMC4682919)). Fig. 1 notes smoking has a quick orientation change and a long dwell at the mouth, while eating has a slow change and a very short dwell (same).
- **puffMarker (Saleheen et al. 2015).** Wrist IMU plus a respiration band. Phases: toward mouth, stationary at mouth during the puff, away. Respiration features (inhalation/exhalation duration, IE ratio) confirm the puff. Recall 96.9%, precision 87.5%, FPR 1.1% ([PMC4631252](https://pmc.ncbi.nlm.nih.gov/articles/PMC4631252)).
- **Odhiambo et al. 2020 (arXiv; comment "CSCI 2019").** Smartwatch. A puff is modelled as **hand-to-lip → hand-on-lip → hand-off-lip** mini-gestures with an LSTM, plus a "smoking grammar" ([arXiv 2001.02101](https://arxiv.org/abs/2001.02101)).
- **Senyurek et al. 2019.** Regularity (autocorrelation) of hand-to-mouth gesture timing detects smoking: F1 0.81 in the lab, falling to 0.49 free-living (35 smokers). Adding it to a smart lighter raised F1 from 0.89 to 0.91 ([DOI 10.1016/j.bspc.2019.01.026](https://doi.org/10.1016/j.bspc.2019.01.026); abstract read via Europe PMC).
- **Lopez-Meyer et al. 2013.** RF proximity sensor measuring how close the hand comes to the mouth ([PMC3664461](https://pmc.ncbi.nlm.nih.gov/articles/PMC3664461/)).
- **Sense2Quit (Das et al. 2025).** Confounder-resilient smartwatch CNN, smoking vs 15 confounders, F1 97.52 ([PMC12134699](https://pmc.ncbi.nlm.nih.gov/articles/PMC12134699/)).
- **Rouast & Adam 2020.** Video intake gesture detection, 102 participants. Best F1 0.858. Appearance features contribute more than motion features ([arXiv 1909.10695](https://arxiv.org/abs/1909.10695)).
- **OREBA (Rouast et al. 2020).**
  - Size: 202 meal recordings, 180 individuals, 9,069 intake gestures. Frontal video at 24/30 fps plus IMUs on both hands ([ar5iv 2007.15831](https://ar5iv.labs.arxiv.org/html/2007.15831)).
  - Gesture definition: from the start of the final uninterrupted movement toward the mouth until the hand has returned. Sub-phases are **not** annotated; the labels are Intake-Eat/Intake-Drink, hand and utensil (same).
  - Baselines: video ResNet-50 SlowFast F1 0.853; inertial CNN-LSTM F1 0.852 (same).
- **Kyritsis et al. 2019.** Eating is modelled with five wrist micromovements: pick food (p), upward (u), mouth (m), downward (d), no movement (n). CNN for micromovements, LSTM for intake cycles, F1 0.913 leave-one-subject-out ([DOI 10.1109/JBHI.2019.2892011](https://doi.org/10.1109/JBHI.2019.2892011); definitions also in [Diou et al. 2022, arXiv 2206.02784](https://ar5iv.labs.arxiv.org/html/2206.02784)).
- **Dong, Hoover, Muth 2009 (Bite Counter).**
  - A bite is three events: wrist roll velocity above +10°/s while raising food, then at least 2 s elapse, then roll below −10°/s while lowering. Food enters the mouth between the two rolls.
  - Sensitivity 91% on 10 subjects ([PDF](https://cecas.clemson.edu/~ahoover/bite-counter/BIBM09.pdf)).
  - RisQ reports that Bite Counter, retrained for smoking, mistakes many wrist rotations for puffs ([PMC4682919](https://pmc.ncbi.nlm.nih.gov/articles/PMC4682919)).
- **Wang et al. 2025 (EMBC).** Skeleton ST-GCN-BiLSTM on OREBA. Segmental F1 86.18% for eating and 74.84% for drinking ([arXiv 2504.10635](https://arxiv.org/abs/2504.10635)). Directly relevant as a skeleton baseline for hand-to-mouth gestures.
- **Alt Murphy et al. 2006.** 3D kinematics of drinking from a glass with velocity-threshold phase definitions (details in 2.2 and section 3) ([DOI 10.1186/1743-0003-3-18](https://doi.org/10.1186/1743-0003-3-18); full text via Europe PMC PMC1562432).

### 2.2 Stage timing values to justify the stage features

| Quantity | Value | Source |
|---|---|---|
| **Smoking: puff duration** (cigarette at lips), coded frame-by-frame from video | 1.9 s (SD 0.8) own brand; 2.1 s (0.7) ultra-light. The CReSS device gives 1.7/2.0 s | [Blank et al. 2009, PMC2699933, Table 2](https://pmc.ncbi.nlm.nih.gov/articles/PMC2699933/) |
| Smoking: inter-puff interval (video) | 18.3 s (SD 7.5) own brand; 17.8 s (9.0) ultra-light; 18.3 s (8.3) pooled | same |
| Smoking: puffs per cigarette (video) | 9.2 (SD 3.2) own brand; 9.9 (3.1) ultra-light | same |
| Smoking: puffs per cigarette (cited) | 8–16 | [Lopez-Meyer 2013](https://pmc.ncbi.nlm.nih.gov/articles/PMC3664461/) (citing its ref. 5) |
| Smoking: puffs per episode (wearables) | ~15 (14.75 ± 1) for regular episodes; 6.67 ± 2.5 for a first lapse | [puffMarker](https://pmc.ncbi.nlm.nih.gov/articles/PMC4631252) |
| Smoking: inter-puff interval (wearables) | 28 ± 18.6 s | same |
| Smoking: hand-to-mouth gesture duration window | 3–7 s (attributed to Marian et al.); segments < 0.8 s or > 5 s rejected (±3 SD) | same |
| Smoking: respiration cycle | 3–6 s | same |
| **Smoking: raise ("hand-to-lip") and lower ("hand-off-lip")** | about 0.8 s each (~20 samples) | [Odhiambo 2020 PDF](https://arxiv.org/abs/2001.02101) |
| **Smoking: hold ("hand-on-lip")** | Longer than raise and lower; varies widely between and within people. Grammar accepts 0.5–3 s | same |
| Smoking: hand-near-mouth duration (proximity sensor) | 3.78 s (SD 5.42) smoking vs 6.82 s (SD 21.08) other activities. Proximity amplitude 81.0% vs 49.3% of maximum, i.e. the hand comes closer in smoking | [PMC3664461](https://pmc.ncbi.nlm.nih.gov/articles/PMC3664461/) |
| Smoking: session duration | 326.21 ± 19.65 s; 369 puffs in 17 sessions (369/17 ≈ 21.7 is my own arithmetic) | [RisQ Table 2](https://pmc.ncbi.nlm.nih.gov/articles/PMC4682919) |
| Smoking vs eating: stage profile (qualitative) | Smoking: quick raise, long dwell. Eating: slow raise, very short dwell | [RisQ Fig. 1](https://pmc.ncbi.nlm.nih.gov/articles/PMC4682919) |
| **Drinking (glass), healthy adults, n=20** | reach 1.21 s (0.22); **glass to mouth 1.15 s (0.19); drinking/hold 1.71 s (0.44); back transport 1.77 s (0.37)**; return 1.00 s (0.14); total 6.84 s (1.00). Peak hand velocity 273 mm/s toward the mouth vs 551 mm/s for reaching | [Alt Murphy 2006, Table 2](https://doi.org/10.1186/1743-0003-3-18) |
| Eating or drinking: whole intake gesture | 2.32 s (SD 1.02) single dish; 2.36 s (1.14) shared dish; serving gestures 9.92 s (4.97) | [OREBA Table III](https://ar5iv.labs.arxiv.org/html/2007.15831) |
| Eating (bite) | Detector requires at least 2 s between the raise roll and the lower roll | [Dong 2009](https://cecas.clemson.edu/~ahoover/bite-counter/BIBM09.pdf) |
| Eating: model window (a design choice, not a measurement) | Intake-cycle LSTM uses 3.6 s sequences p…m…d; CNN uses 0.2 s windows | [Diou 2022](https://ar5iv.labs.arxiv.org/html/2206.02784) |

**Not found (gaps):**
- No verified source gives the timing of the visible-exhale stage in video. The only exhalation evidence is respiration-sensor features in puffMarker ([PMC4631252](https://pmc.ncbi.nlm.nih.gov/articles/PMC4631252)) and "smoke holding duration" listed as a topography metric in the [Imtiaz 2019 review](https://doi.org/10.3390/s19214678), with no value.
- No verified source gives the number of sips per drinking episode.
- Both should be measured on the student's own annotated clips.

**Derived design notes (my arithmetic, not from a paper):**
- At 30 fps, a 0.8 s raise is about 24 frames and a 1.7–2 s hold is about 50–60 frames.
- With inter-puff intervals of about 18–28 s, a standard 16–32-frame clip (about 0.5–2 s) can contain at most one stage of one puff.
- So the "several short puffs vs one sip" cue needs an event-level window of about 20–60 s. It cannot be read from a single clip.

---

## 3. Segmenting a hand–mouth distance curve into raise / hold / lower

| Approach | How it maps to d(t) = wrist(or fingertip)–mouth distance | Source |
|---|---|---|
| Velocity-percentage thresholds plus extrema | Alt Murphy's phase table: movement starts when hand speed exceeds 2% of peak. The "drinking" (hold) phase begins when speed falls to 5% of peak and ends when it rises above 5%. Transport phases are bounded by elbow maximal extension. Direct analogue: hold = d small AND \|ḋ\| < k·max\|ḋ\| | [Alt Murphy 2006](https://doi.org/10.1186/1743-0003-3-18) |
| Zero-velocity crossings (ZVC) | Segment where the velocity of a selected kinematic parameter crosses zero. In the paper this is followed by adaptive k-means to group repetitions (useful for counting puffs) | [Wang et al. 2015, 3DV, arXiv 1512.04115](https://arxiv.org/abs/1512.04115) |
| Event-based finite-state rules | Bite Counter: +roll, then ≥ 2 s, then −roll. Odhiambo's grammar: hand-to-lip → hand-on-lip (0.5–3 s) → hand-off-lip | [Dong 2009](https://cecas.clemson.edu/~ahoover/bite-counter/BIBM09.pdf); [Odhiambo 2020](https://arxiv.org/abs/2001.02101) |
| Trajectory peak/trough stages | RisQ: ascending = trough→peak, stationary = near peak, descending = peak→trough | [RisQ](https://pmc.ncbi.nlm.nih.gov/articles/PMC4682919) |
| State-based models / HMMs | A gesture as an ordered chain of configuration states along a prototype trajectory, recognised in unsegmented streams. Wu 2010 uses an HMM for smoking video | [Bobick & Wilson 1997, DOI 10.1109/34.643892](https://profiles.wustl.edu/en/publications/a-state-based-approach-to-the-representation-and-recognition-of-g/); [Wu 2010](https://scholars.ntou.edu.tw/handle/123456789/24754?mode=full) |
| Gesture movement phases (linguistics) | A rule system and coding criteria for movement phases in signs and gestures, with good inter-coder reliability. Supports the idea that hand gestures have phases with different dynamics | [Kita et al. 1998, MPI record](https://www.mpi.nl/publications/item_3018209) |
| Learned frame-wise segmentation | MS-TCN: stacked dilated temporal convolutions with a smoothing loss against over-segmentation. Could be trained on a few annotated d(t) or pose sequences | [Farha & Gall 2019, arXiv 1903.01945](https://arxiv.org/abs/1903.01945); survey: [Ding et al., arXiv 2210.10352 (TPAMI)](https://arxiv.org/abs/2210.10352) |
| Micromovement CNN plus sequence model | Kyritsis p/u/m/d/n micromovements give stage labels learned from wrist signals | [DOI 10.1109/JBHI.2019.2892011](https://doi.org/10.1109/JBHI.2019.2892011) |

Recommendation implied by these sources: use thresholds/ZVC as a transparent baseline that needs no training, and MS-TCN as a learned alternative. Validate both against manual stage annotations on a subset.

---

## 4. Feature significance and explainability for video and skeleton models

- **Temporal masking / frame attribution.** Element Shapley Value splits a video model's class score into per-frame contributions and approximates this in time linear in the number of frames. It is compared with Grad-CAM and Integrated Gradients on TSN/TRN ([Price & Damen, arXiv 2011.12372](https://arxiv.org/abs/2011.12372); ACCV 2020, [DOI 10.1007/978-3-030-69541-5_29](https://doi.org/10.1007/978-3-030-69541-5_29)). This is the closest methodological template for stage masking.
- **Which part of the video is discriminative.** A framework that finds the most discriminative temporal crops; optimal cropping improves several recognisers ([Satkin & Hebert 2010, ECCV](https://publications.ri.cmu.edu/modeling-the-temporal-extent-of-actions)).
- **3D-CNN saliency.** Saliency Tubes show which regions and frames a 3D CNN relies on ([arXiv 1902.01078](https://arxiv.org/abs/1902.01078)).
- **Integrated Gradients.** [arXiv 1703.01365](https://arxiv.org/abs/1703.01365).
- **Permutation importance / model reliance.** For a classifier on stage features ([Fisher, Rudin, Dominici, JMLR 2019, arXiv 1801.01489](https://arxiv.org/abs/1801.01489)).
- **Scene and context bias.**
  - Action models learn scene cues; debiasing helps transfer ([Choi et al. 2019, arXiv 1912.05534](https://arxiv.org/abs/1912.05534)).
  - On Mimetics (mimed actions, smoking included), top-1 is 8.6% for an RGB 3D CNN vs 14.2% (SIP-Net) and 12.6% (ST-GCN) for pose models ([ar5iv 1912.07249](https://ar5iv.labs.arxiv.org/html/1912.07249); IJCV 129:1675–1690, [DOI 10.1007/s11263-021-01446-y](https://doi.org/10.1007/s11263-021-01446-y)).
  - Many classes can be recognised from shuffled frames; "temporal classes" are rare ([Sevilla-Lara et al., arXiv 1907.08340](https://arxiv.org/abs/1907.08340); WACV 2021).
  - Rouast & Adam found appearance > motion for intake gestures ([arXiv 1909.10695](https://arxiv.org/abs/1909.10695)).
  - Implication: test stage significance on the pose stream as well as on RGB, so a measured drop in performance is not just a background effect.
- **Phase-wise importance of gestures.** RisQ computes features per stage, and Odhiambo makes each stage its own class. In the parts I read, neither reports how much each stage contributes to the decision, nor reports it for each confounder pair ([RisQ](https://pmc.ncbi.nlm.nih.gov/articles/PMC4682919); [Odhiambo](https://arxiv.org/abs/2001.02101)).
- **Methodological caution.** Masking skeleton joints can distort the skeleton structure GCNs were trained on; stability may be a more dependable metric than faithfulness ([Pellano et al. 2024, arXiv 2402.12790](https://arxiv.org/abs/2402.12790)). For stage masking, compare several replacements (hold the last pose, linear interpolation, cut and resample) and report how much the importance ranking changes between them.

---

## 5. Gap and the closest prior work

Closest prior work:
1. **RisQ (2014, wearable IMU).** Already splits the hand-to-mouth gesture into ascending, stationary and descending stages and uses per-stage features against eating and drinking. However, it is not video, has no exhale stage, and reports no per-stage significance or pairwise confounder analysis in the sections read ([PMC4682919](https://pmc.ncbi.nlm.nih.gov/articles/PMC4682919)).
2. **Odhiambo et al. 2020 (smartwatch).** Hand-to-lip / hand-on-lip / hand-off-lip as LSTM states with timing rules. Does not compare against individual confounders or rank the stages ([arXiv 2001.02101](https://arxiv.org/abs/2001.02101)).
3. **puffMarker (2015).** Three motion phases plus respiration, which is effectively an inhale/exhale stage, but from a chest band, not video ([PMC4631252](https://pmc.ncbi.nlm.nih.gov/articles/PMC4631252)).
4. **Kyritsis 2019 / Alt Murphy 2006.** Phase models for eating (p/u/m/d) and drinking (velocity thresholds), with no smoking class ([JBHI](https://doi.org/10.1109/JBHI.2019.2892011); [JNER](https://doi.org/10.1186/1743-0003-3-18)).
5. **Video smoking work.** Rule-based keypoint distance, angle and time cycle ([Jiang 2022](https://jsnu.magtech.com.cn/EN/10.15983/j.cnki.jsnu.2022111)), RGB-thermal hand-to-mouth recognition ([Fernandes 2025](https://ojs.aaai.org/index.php/AAAI/article/view/35254)), and detector/CNN classifiers (section 1). None segments stages or measures which stage separates smoking from each look-alike.
6. **Frame-attribution methods.** ESV and temporal cropping are general-purpose: they ignore gesture structure and have not been applied to smoking ([Price & Damen](https://arxiv.org/abs/2011.12372); [Satkin & Hebert](https://publications.ri.cmu.edu/modeling-the-temporal-extent-of-actions)).

**Honest novelty statement.** Splitting the gesture into stages is not new in itself: wearable studies have done it (RisQ, Odhiambo, puffMarker). In the sources I could verify, I found no work that:
- (a) derives raise / hold / lower / exhale stages automatically from video pose keypoints via a hand–mouth distance curve, and
- (b) measures how much each stage, and its duration and repetition count, contributes to telling smoking apart from each specific look-alike (drinking, eating, phone, vaping, inhaler, nail biting, yawning, brushing teeth), by masking stages and measuring the drop in pairwise discrimination for trained video and skeleton networks.

The novelty should be stated as (a)+(b), with RisQ and Odhiambo cited as the wearable precedents.

Search limits: Chinese-language databases (CNKI) and paywalled full texts were not covered, so state the claim as "in the reviewed literature".

---

## Reference list (35, all opened or metadata-verified)

**Vision smoking and datasets**
1. Wu P., Hsieh J.-W., Cheng J.-C., Cheng S.-C., Tseng S.-Y. (2010). Human Smoking Event Detection Using Visual Interaction Clues. ICPR 2010, pp. 4344–4347. DOI 10.1109/ICPR.2010.1056. https://scholars.ntou.edu.tw/handle/123456789/24754 — early video smoking detection: cigarette colour cues plus an HMM.
2. Chien T.-C., Lin C.-C., Fan C.-P. (2020). Deep Learning Based Driver Smoking Behavior Detection for Driving Safety. J. Image & Graphics 8(1):15–20. DOI 10.18178/joig.8.1.15-20. https://www.ee.nchu.edu.tw/Pic/Writings/4175_20200318051129839.pdf — driver smoking with YOLOv2; 96% day vs 85% night.
3. Khan A. et al. (2022). CNN-Based Smoker Classification and Detection in Smart City Application. Sensors 22(3):892. DOI 10.3390/s22030892. https://pmc.ncbi.nlm.nih.gov/articles/PMC8839928/ — 96.87%; negatives are drinking, coughing and inhaler use.
4. Jiang X., Wang B., Xia Y., Li J. (2022). Smoking behavior detection based on human keypoints and YOLOv4. J. Shaanxi Normal Univ. (Nat. Sci.) 50(3):96–103. DOI 10.15983/j.cnki.jsnu.2022111. https://jsnu.magtech.com.cn/EN/10.15983/j.cnki.jsnu.2022111 — hand–mouth distance, arm angle and time-cycle rules.
5. Yan X., He J., Wu G., Zhang C., Wang C. (2022). A Proactive Recognition System for Detecting Commercial Vehicle Driver's Distracted Behavior. Sensors 22(6):2373. DOI 10.3390/s22062373. https://pmc.ncbi.nlm.nih.gov/articles/PMC8955459/ — smoking sub-model 98.6%; smoking and eating postures similar.
6. Fernandes G. et al. (2025). Multi-Modal Hand-to-Mouth Gesture Recognition in Activity-Oriented RGB-Thermal Footage. AAAI-39 (student abstract), 29368–29370. DOI 10.1609/aaai.v39i28.35254. https://ojs.aaai.org/index.php/AAAI/article/view/35254 — video hand-to-mouth recognition, eating vs smoking.
7. Yao B. et al. (2011). Human Action Recognition by Learning Bases of Action Attributes and Parts. ICCV 2011. DOI 10.1109/ICCV.2011.6126386. https://people.csail.mit.edu/khosla/papers/iccv2011_yao_full.pdf — Stanford-40 with smoking, drinking, phoning and brushing-teeth classes.
8. Kuehne H. et al. (2011). HMDB: A large video database for human motion recognition. ICCV 2011, 2556–2563. DOI 10.1109/ICCV.2011.6126543. https://mlanthology.org/iccv/2011/kuehne2011iccv-hmdb — "smoke" vs drink, eat, chew.
9. Kay W. et al. (2017). The Kinetics Human Action Video Dataset. arXiv:1705.06950. https://arxiv.org/abs/1705.06950 — smoking classes inside the "head & mouth" group.

**Hand-to-mouth, puff and intake**
10. Parate A. et al. (2014). RisQ: Recognizing Smoking Gestures with Inertial Sensors on a Wristband. MobiSys 2014, 149–161. DOI 10.1145/2594368.2594379. https://pmc.ncbi.nlm.nih.gov/articles/PMC4682919 — ascending/stationary/descending stage features.
11. Saleheen N. et al. (2015). puffMarker. UbiComp 2015, 999–1010. DOI 10.1145/2750858.2806897. https://pmc.ncbi.nlm.nih.gov/articles/PMC4631252 — phases plus respiration; IPI 28 ± 18.6 s.
12. Odhiambo C.O., Cole C.A., Torkjazi A., Valafar H. (2020). State Transition Modeling of the Smoking Behavior using LSTM Recurrent Neural Networks. arXiv:2001.02101. https://arxiv.org/abs/2001.02101 — hand-to-lip / on-lip / off-lip; about 0.8 s raise and lower.
13. Senyurek V.Y. et al. (2019). Smoking detection based on regularity analysis of hand to mouth gestures. Biomed. Signal Process. Control. DOI 10.1016/j.bspc.2019.01.026. https://doi.org/10.1016/j.bspc.2019.01.026 — rhythm cue; F1 0.81 lab, 0.49 free-living.
14. Lopez-Meyer P., Patil Y., Tiffany T., Sazonov E. (2013). Detection of Hand-to-Mouth Gestures Using a RF Operated Proximity Sensor for Monitoring Cigarette Smoking. Open Biomed. Eng. J. 7:41. DOI 10.2174/1874120701307010041. https://pmc.ncbi.nlm.nih.gov/articles/PMC3664461/ — near-mouth duration 3.78 s; closeness 81% vs 49%.
15. Das A. et al. (2025). A Robust Cross-Platform Solution With the Sense2Quit System to Enhance Smoking Gesture Recognition. JMIR. DOI 10.2196/67186. https://pmc.ncbi.nlm.nih.gov/articles/PMC12134699/ — 15 confounders; F1 67.06 → 97.52.
16. Blank M.D., Disharoon S., Eissenberg T. (2009). Comparison of methods for measurement of smoking behavior: mouthpiece-based computerized devices versus direct observation. Nicotine Tob. Res. 11(7):896–903. DOI 10.1093/ntr/ntp083. https://pmc.ncbi.nlm.nih.gov/articles/PMC2699933/ — video-coded puff 1.9 s, IPI 18.3 s, 9.2 puffs.
17. Rouast P.V., Adam M.T.P. (2020). Learning Deep Representations for Video-Based Intake Gesture Detection. IEEE JBHI 24(6):1727–1737. DOI 10.1109/JBHI.2019.2942845. https://arxiv.org/abs/1909.10695 — video intake; appearance > motion.
18. Rouast P.V., Heydarian H., Adam M.T.P., Rollo M.E. (2020). OREBA. IEEE Access 8:181955–181963. DOI 10.1109/ACCESS.2020.3026965 (per the Newcastle repository record found in search). https://arxiv.org/abs/2007.15831 — 9,069 gestures; mean 2.32 s.
19. Kyritsis K., Diou C., Delopoulos A. (2019). Modeling Wrist Micromovements to Measure In-Meal Eating Behavior From Inertial Sensor Data. IEEE JBHI 23(6):2325–2334. DOI 10.1109/JBHI.2019.2892011 — p/u/m/d/n stage model for eating.
20. Dong Y., Hoover A., Muth E. (2009). A Device for Detecting and Counting Bites of Food Taken by a Person during Eating. IEEE BIBM 2009, 265–268. DOI 10.1109/BIBM.2009.29. https://cecas.clemson.edu/~ahoover/bite-counter/BIBM09.pdf — raise roll, at least 2 s, lower roll.
21. Alt Murphy M., Sunnerhagen K.S., Johnels B., Willén C. (2006). Three-dimensional kinematic motion analysis of a daily activity drinking from a glass: a pilot study. J. NeuroEng. Rehabil. 3:18. DOI 10.1186/1743-0003-3-18 — drinking phase durations and velocity-threshold boundaries.
22. Wang C. et al. (2025). Skeleton-Based Intake Gesture Detection With Spatial-Temporal Graph Convolutional Networks. EMBC 2025. DOI 10.1109/EMBC58623.2025.11252830. https://arxiv.org/abs/2504.10635 — ST-GCN on hand-to-mouth gestures (eat 86.18%, drink 74.84%).

**Segmentation**
23. Bobick A.F., Wilson A.D. (1997). A state-based approach to the representation and recognition of gesture. IEEE TPAMI 19(12):1325–1337. DOI 10.1109/34.643892 — a gesture as a sequence of states.
24. Kita S., van Gijn I., van der Hulst H. (1998). Movement phases in signs and co-speech gestures, and their transcription by human coders. LNCS 1371, 23–35. DOI 10.1007/BFb0052986. https://www.mpi.nl/publications/item_3018209 — gesture phase coding scheme.
25. Wang Q., Kurillo G., Ofli F., Bajcsy R. (2015). Unsupervised Temporal Segmentation of Repetitive Human Actions Based on Kinematic Modeling and Frequency Analysis. 3DV 2015, 562–570. DOI 10.1109/3DV.2015.69. https://arxiv.org/abs/1512.04115 — ZVC segmentation and repetition grouping.
26. Farha Y.A., Gall J. (2019). MS-TCN. CVPR 2019, 3570–3579. DOI 10.1109/CVPR.2019.00369. https://arxiv.org/abs/1903.01945 — learned frame-wise segmentation.
27. Ding G., Sener F., Yao A. (2024). Temporal Action Segmentation: An Analysis of Modern Techniques. IEEE TPAMI 46:1011–1030. DOI 10.1109/TPAMI.2023.3327284. https://arxiv.org/abs/2210.10352 — survey.

**Explainability and bias**
28. Price W., Damen D. (2020). Play Fair: Frame Attributions in Video Models. ACCV 2020. DOI 10.1007/978-3-030-69541-5_29. https://arxiv.org/abs/2011.12372 — Shapley frame importance.
29. Satkin S., Hebert M. (2010). Modeling the Temporal Extent of Actions. ECCV 2010, 536–548. https://publications.ri.cmu.edu/modeling-the-temporal-extent-of-actions — most discriminative temporal portions.
30. Stergiou A. et al. (2019). Saliency Tubes: Visual Explanations for Spatio-Temporal Convolutions. ICIP 2019. DOI 10.1109/ICIP.2019.8803153. https://arxiv.org/abs/1902.01078 — CAM-style saliency for 3D CNNs.
31. Sundararajan M., Taly A., Yan Q. (2017). Axiomatic Attribution for Deep Networks. arXiv:1703.01365. https://arxiv.org/abs/1703.01365 — Integrated Gradients.
32. Fisher A., Rudin C., Dominici F. (2019). All Models are Wrong, but Many are Useful. JMLR 20(177). https://arxiv.org/abs/1801.01489 — permutation importance / model class reliance.
33. Choi J., Gao C., Messou J.C.E., Huang J.-B. (2019). Why Can't I Dance in the Mall? NeurIPS 2019. https://arxiv.org/abs/1912.05534 — scene bias.
34. Weinzaepfel P., Rogez G. (2021). Mimetics: Towards Understanding Human Actions Out of Context. IJCV 129:1675–1690. DOI 10.1007/s11263-021-01446-y. https://arxiv.org/abs/1912.07249 — pose models beat 3D CNNs out of context; includes smoking.
35. Sevilla-Lara L. et al. (2021). Only Time Can Tell: Discovering Temporal Data for Temporal Modeling. WACV 2021, 535–544. DOI 10.1109/WACV48630.2021.00058. https://arxiv.org/abs/1907.08340 — many classes do not need temporal order.

**Optional extras (also verified)**
- Zeiler & Fergus 2014, ECCV, DOI 10.1007/978-3-319-10590-1_53 (§4.2 occlusion sensitivity, [ar5iv](https://ar5iv.labs.arxiv.org/html/1311.2901)).
- Grad-CAM, [arXiv 1610.02391](https://arxiv.org/abs/1610.02391).
- Li et al. 2021, WACV, perturbation explanations for video, [arXiv 2005.00375](https://arxiv.org/abs/2005.00375).
- Huang et al. 2018, CVPR, DOI 10.1109/CVPR.2018.00769: the effect of motion is only 6% on UCF101 and 5% on Kinetics ([mlanthology](https://mlanthology.org/cvpr/2018/huang2018cvpr-makes/)).
- Kowal et al. 2022, CVPR, static vs dynamic information, [arXiv 2206.02846](https://arxiv.org/abs/2206.02846).
- Schindler & Van Gool 2008, CVPR, DOI 10.1109/CVPR.2008.4587730: snippets of 5–7 frames perform about as well as full videos ([mlanthology](https://mlanthology.org/cvpr/2008/schindler2008cvpr-action)).
- Pellano et al. 2024, Sensors 24:1940, skeleton XAI, [arXiv 2402.12790](https://arxiv.org/abs/2402.12790).
- Madeo et al. 2016, ESWA 56:100–115, DOI 10.1016/j.eswa.2016.02.021 (Crossref), gesture phase segmentation; dataset [UCI DOI 10.24432/C5Z32C](https://archive.ics.uci.edu/dataset/302/gesture+phase+segmentation).
- Pundhir et al., [arXiv 2103.12523](https://arxiv.org/abs/2103.12523): 96.74% on 2,400 images. arXiv says "ICIP 2021", but Crossref lists a CVIP/CCIS 2022 version, DOI 10.1007/978-3-031-11349-9_33; flag this conflict.
- Kok, Kadynska, Zalutska, Mazurets 2025, ViT smoking detection from video, Khmelnytskyi National University (Ukrainian work; no accuracy in abstract), https://elar.khmnu.edu.ua/handle/123456789/18984.
- Rouast & Adam 2021, JBHI 25:2733, CTC intake detection, [arXiv 2008.02999](https://arxiv.org/abs/2008.02999).
- Diou et al. 2022, Appetite 176:106096, [arXiv 2206.02784](https://arxiv.org/abs/2206.02784).
- Imtiaz et al. 2019, Sensors 19:4678, review of wearable smoking monitoring, DOI 10.3390/s19214678.
- Kyritsis et al. 2021, Sci. Rep., plate-to-mouth duration, DOI 10.1038/s41598-020-80394-y.

**UNVERIFIED (do not cite without checking)**
- Chiu C.-F. 2018, NCU master's thesis "Smoking Action Recognition Based on Spatial-Temporal CNN". The repository host was unreachable. The figures (TSN, HMDB51 100%, ActivityNet 99.16%, movie clips 91.67%, spatial > temporal) come only from a search snippet.
- Zhao 2022, "Real Time Detection of Drivers' Smoking Behavior Using the Improved YOLO-V4 Model", CTMCD 2022, DOI 10.2991/978-94-6463-046-6_16. Crossref metadata only.
- Khan A. et al. 2025, "Deep learning-based smoker classification and detection: An overview and evaluation", ESWA 267:126208. Crossref metadata only.
- Lin, Karg, Kulić 2016, IEEE THMS 46:325–339, DOI 10.1109/THMS.2015.2493536. Crossref metadata only; the PDF returned 404.
- Fod, Matarić, Jenkins 2002, Autonomous Robots 12:39–54, DOI 10.1023/A:1013254724861. Metadata only; the ZVC attribution comes from secondary sources.
- Amft, Junker, Tröster 2005, ISWC, DOI 10.1109/ISWC.2005.17. Metadata only; no durations seen.
- Computer Applications 2021, "Smoking Action Ratio / GRSA" paper, DOI 10.11772/j.issn.1001-9081.2021061063. Page unreachable (expired certificate).
- Mendeley Smoker Detection Dataset, DOI 10.17632/j45dj8bgfc.1. Seen only in search results.