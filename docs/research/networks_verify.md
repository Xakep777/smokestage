# Fact-check of the "networks" report (MSc thesis: stage-based smoking vs. look-alike actions), as of 2026-10-15

I opened each source below myself. Files I downloaded or inspected are in `/private/tmp/claude-501/-Users-darynka-Desktop-Claude/5df7a124-cf8c-4310-ad62-6561fe7e63b5/scratchpad/verify/`:
- `kin/`: Kinetics CSVs and label maps
- `avak/`: AVA-Kinetics annotations
- `countix/`: Countix annotations
- `pt/`: PyTorch `release/2.14` sources
- `src/`: model-zoo files
- `mpwhl/x`, `captum/x`, `ptv/`: extracted package code

## 1. Checked claims

### Hardware and Kinetics data

| # | Claim in report | Verdict | Correct value / note | Source |
|---|---|---|---|---|
| 1 | Mac16,13, M4, 24 GB, macOS 15.7.4 (24G517), only system Python 3.9.6 | CONFIRMED | CPU has 10 cores (4P+6E). The GPU core count was not re-checked. | local `sw_vers`, `system_profiler` |
| 2 | K700-2020 and K400 annotation CSVs are live | CONFIRMED | All return HTTP 200. K700 train.csv is 21.8 MB, val.csv 1.48 MB. | https://s3.amazonaws.com/kinetics/700_2020/annotations/train.csv |
| 3 | K700-2020 train/val counts for the 13 listed classes | CONFIRMED | All 26 numbers match exactly. Not in the report's table: tasting beer 759/48, licking 679/49, putting on lipstick 695/45. | same CSVs |
| 4 | "Clips actually present in the tars may be fewer (UNVERIFIED)" | CORRECTED | The K700-2020 readme says the CSVs are annotations of downloaded videos. Totals: 536,699 train and 33,966 val, which equal the CSV row counts. `k700_val_559.tar.gz` contains exactly 48 `smoking/*.mp4`. | https://s3.amazonaws.com/kinetics/700_2020/K700_2020_readme.txt |
| 5 | One tar per class; the 14 listed train/val sizes | CONFIRMED | All sizes match (HEAD requests), and the first member of each tar has the right class. The readme says "700 tar files, each for one action class". | readme above; https://s3.amazonaws.com/kinetics/700_2020/train/k700_2020_train_path.txt |
| 6 | Tar index = alphabetical class order | CONFIRMED, with precision | The tar number is 1-based (0-based sorted index + 1). URLs are zero-padded, for example `k700_train_062`, `k700_train_098`. | path list above |
| 7 | K600/K700 class additions; no plain "drinking" in K700 | CONFIRMED | K600/K700 also lack "drinking beer". No Kinetics version has nail biting or **vaping**. | https://github.com/open-mmlab/mmaction2/blob/main/tools/data/kinetics/label_map_k700.txt |
| 8 | Leakage: 38/48 K700 val `smoking` clips are in K400 train; 567/581 K700 train clips are in K400 train or val | CONFIRMED | 537/581 are in K400 train alone. Smoking is unusual: only 349 of 33,966 K700 val clips overlap K400 train, and smoking ranks 3rd of 38 overlapping classes. Clips not in K400 train: **44 train + 10 val = 54**. | CSVs (row 2) and https://s3.amazonaws.com/kinetics/400/annotations/train.csv |
| 9 | K400 heads: smoking = 316, smoking hookah = 317 | CONFIRMED | | https://github.com/pytorch/vision/blob/main/torchvision/models/_meta.py, https://huggingface.co/MCG-NJU/videomae-base-finetuned-kinetics/blob/main/config.json |

### Python packages (PyPI)

| # | Claim in report | Verdict | Correct value / note | Source |
|---|---|---|---|---|
| 10 | torch 2.14.1 released 2026-09-30; cp312 macosx_14_0_arm64 wheel, 127 MB | CONFIRMED | torch 2.14.0 was released 2026-09-02. | https://pypi.org/project/torch/ |
| 11 | torchvision 0.29.1, PyAV 19.0.1 (Python ≥3.12), shap 0.53.0, scikit-learn 1.9.1, ruptures 1.1.10, transformers 5.19.0, captum 0.9.0 (BSD-3), onnxruntime 1.31.0 (20.9 MB) | CONFIRMED | | https://pypi.org/project/av/, https://pypi.org/project/onnxruntime/ |
| 12 | ultralytics 8.4.177 is a pure wheel, AGPL-3.0 | CONFIRMED | Uploaded 2026-10-13. | https://pypi.org/project/ultralytics/ |
| 13 | mediapipe 1.1.1, `py3-none-macosx_11_0_arm64`, 37.2 MB, Python 3.9–3.14 | CONFIRMED | **Uploaded 2026-10-14, one day ago.** Earlier versions: 1.1.0 (10-06), 1.0.1 (08-14), 1.0.0 (07-27). | https://pypi.org/project/mediapipe/ |
| 14 | mmcv has no wheels; MMAction2 needs `mmcv<2.2`; pyskl pins mmcv-full 1.5.0 and decord; decord has no arm64 Mac wheel | CONFIRMED | decord has only macOS x86_64 wheels for cp36–cp38. | https://pypi.org/project/mmcv/, https://github.com/open-mmlab/mmaction2/blob/main/requirements/mminstall.txt, https://github.com/kennymckormick/pyskl/blob/main/requirements.txt, https://pypi.org/project/decord/ |
| 15 | pytorchvideo 0.1.5 sdist line 9 imports `functional_tensor`; GitHub `main` does not | CONFIRMED | torchvision v0.29.1 has only `_functional_tensor.py`. `pytorchvideo/models/x3d.py` imports `fvcore`, so fvcore is needed even when loading through `torch.hub`. | https://github.com/facebookresearch/pytorchvideo/blob/main/pytorchvideo/models/x3d.py |

### MediaPipe and RTMW / rtmlib

| # | Claim in report | Verdict | Correct value / note | Source |
|---|---|---|---|---|
| 16 | The `mp.solutions` API was removed from 0.10.30 | CONFIRMED | The 1.1.1 wheel has no `mediapipe/python/solutions`. | https://github.com/google-ai-edge/mediapipe/issues/6192 |
| 17 | GPU delegate is "limited to Ubuntu", so MediaPipe runs on CPU on a Mac | CONFIRMED | Lines 74–75 of `base_options.py` in the 1.1.1 wheel. | https://github.com/google-ai-edge/mediapipe/blob/master/mediapipe/tasks/python/core/base_options.py |
| 18 | Pose points 9/10 are mouth corners, 17–22 hand points; blendshapes cheekPuff 6, jawOpen 25, mouthClose 27, mouthFunnel 32, mouthPucker 38; lip landmark 61 | CONFIRMED | Checked in the 1.1.1 wheel. | https://github.com/google-ai-edge/mediapipe/blob/master/mediapipe/tasks/python/vision/face_landmarker.py |
| 19 | `.task` model sizes 5.78 / 9.40 / 30.66 / 7.82 / 3.76 / 13.68 MB | CONFIRMED | HEAD requests on storage.googleapis.com. | https://developers.google.com/edge/mediapipe/solutions/vision/pose_landmarker |
| 20 | BlazePose PCK@0.2 and latency (2017 MacBook Pro); palm detector AP 95.7 | CONFIRMED | | https://github.com/google-ai-edge/mediapipe/blob/master/docs/solutions/pose.md, …/hands.md |
| 21 | rtmlib maps `mps` to `CoreMLExecutionProvider` | CONFIRMED | The CoreML provider is compiled into the onnxruntime 1.31.0 macOS wheel (found with `strings`). | https://github.com/Tau-J/rtmlib/blob/main/rtmlib/tools/base.py |
| 22 | RTMW Whole AP: m 58.2, l 66.0 / 70.1, x 70.2 | CONFIRMED, with nuance | RTMW-x 70.2 is the 384×288 file `rtmw-x_simcc-cocktail13…0949e3a9`. RTMW-x at 256×192 is 67.2 AP and 13.1 GFLOPs, which the report left out. `rtmw-dw-l-m` (rtmlib's "lightweight" mode) has **no published AP**, so its accuracy is UNVERIFIED. All file sizes match. | https://github.com/open-mmlab/mmpose/tree/main/projects/rtmpose, https://github.com/Tau-J/rtmlib/blob/main/rtmlib/tools/solution/wholebody.py |
| 23 | rtmlib opencv-python / opencv-contrib-python conflict (marked UNVERIFIED) | CONFIRMED as a real risk | rtmlib requires both packages, mediapipe requires `opencv-contrib-python`, and ultralytics requires `opencv-python`. OpenCV's own instructions are to install only one package per environment, because all of them use the same `cv2` namespace. | https://pypi.org/project/rtmlib/, https://pypi.org/project/opencv-python/ |

### PyTorch on MPS (Apple GPU)

| # | Claim in report | Verdict | Correct value / note | Source |
|---|---|---|---|---|
| 24 | PR #188802 (Conv3d on Metal kernels) is merged and in 2.14 | CONFIRMED | Merged 2026-07-31. `release/2.14` contains `conv3d_mpp` and `conv3d_simd`. | https://github.com/pytorch/pytorch/pull/188802 |
| 25 | The fast `conv3d_mpp` kernel runs only on **macOS 26+** | **CORRECTED** | In `release/2.14`, `has_mpp()` requires **macOS 26.2+** (`MPSDevice.mm:138–140`), and `Convolution.mm` says "MPP on macOS 26.2+, simdgroup otherwise". | https://github.com/pytorch/pytorch/blob/release/2.14/aten/src/ATen/mps/MPSDevice.mm |
| 26 | Benchmark: SIMD 1.95 TFLOP/s vs MPP 20.02 TFLOP/s; no-bias MPP path is in 2.14 | CONFIRMED | `nobias` kernel variants exist in `release/2.14`. The benchmark hardware was an **M5 Max** (see #192213), so the absolute numbers do not carry over to the M4. | https://github.com/pytorch/pytorch/pull/192229 |
| 27 | Conv3d ran at about 7 % of matmul throughput in 2.12 and 97 % in a 2.14 nightly | CONFIRMED, with caveats | M5 Max, fp16, the 97 % figure is the author's own, macOS 26.5.2. | https://github.com/pytorch/pytorch/issues/192213 |
| 28 | Silently wrong Conv3d results on macOS 26.2; fixed for the reporter on 26.7; not reproduced on 26.3 | CONFIRMED | Closed as "not planned". | https://github.com/pytorch/pytorch/issues/197114 |
| 29 | `adaptive_avg_pool3d` has no MPS kernel; PR #195273 still open; output size (1,1,1) is rewritten to `mean()`; `avg_pool3d` / `max_pool3d` have MPS kernels | CONFIRMED | #195273 is an open draft. | https://github.com/pytorch/pytorch/blob/release/2.14/aten/src/ATen/native/AdaptiveAveragePooling3d.cpp |
| 30 | AMP + Conv3d type-mismatch issue #160415 is open | CONFIRMED | | https://github.com/pytorch/pytorch/issues/160415 |
| 31 | #184612, #117949 | NOT RE-CHECKED | Low impact on decisions. | — |

### Models, licences and literature

| # | Claim in report | Verdict | Correct value / note | Source |
|---|---|---|---|---|
| 32 | YOLO11-pose mAP, speed and sizes; YOLO26-pose 57.2–71.6 and 40.3 ms; 17 COCO keypoints | CONFIRMED | | https://github.com/ultralytics/ultralytics/blob/main/docs/en/models/yolo11.md, https://docs.ultralytics.com/tasks/pose/ |
| 33 | YOLO-World v2 mAP 37.7 / 43.0 / 45.8 / 47.1 and file sizes | CONFIRMED | Missed: `set_classes` runs `check_requirements("git+https://github.com/ultralytics/CLIP.git")`, so it pip-installs CLIP from git at runtime. Pre-install it for offline use. | https://github.com/ultralytics/ultralytics/blob/main/ultralytics/nn/text_model.py |
| 34 | COCO / Objects365 / LVIS class ids for cups, phones, cigarettes etc. | CONFIRMED | LVIS 583 is "igniter/ignitor/lighter". No vape class in Objects365 or LVIS. | https://github.com/ultralytics/ultralytics/blob/main/ultralytics/cfg/datasets/lvis.yaml |
| 35 | X3D-XS/S/M zoo numbers; `.pyth` files 30.8 MB; SlowFast 277.1 MB | CONFIRMED | The three X3D files are byte-identical in size (30,779,313 B). | https://github.com/facebookresearch/pytorchvideo/blob/main/docs/source/model_zoo.md |
| 36 | torchvision video models: params, ops, top-1, sizes | CONFIRMED | | https://github.com/pytorch/vision/blob/main/torchvision/models/video/resnet.py |
| 37 | torchvision top-1 is "single crop, 16 frames" | CORRECTED | The docs say "video-level with `frame_rate=15`, `clips_per_video=5`, `clip_len=16`". | same file, `_docs` |
| 38 | VideoMAE-S/B 79.0 / 81.5; HF sizes and CC-BY-NC licences for VideoMAE, VideoMAEv2, TimeSformer; ViViT and X-CLIP MIT | CONFIRMED | | https://github.com/MCG-NJU/VideoMAE/blob/main/MODEL_ZOO.md, HF API |
| 39 | TimeSformer repo archived 2025-01-01, CC-NC | CONFIRMED | | https://github.com/facebookresearch/TimeSformer |
| 40 | X-CLIP zero-shot is a "possible zero-training baseline" | CORRECTED | The model card says "This model was trained on Kinetics 400", so it has the same smoking leakage. | https://huggingface.co/microsoft/xclip-base-patch16-zero-shot |
| 41 | Start from self-supervised `videomae-base` to avoid leakage | PARTLY CORRECTED | It was pre-trained on K400 (1600 epochs, self-supervised). It has seen the leaked videos without labels. | https://huggingface.co/MCG-NJU/videomae-base |
| 42 | Use ImageNet weights to avoid leakage | CORRECTED | torchvision video models have only `KINETICS400_V1` weights; Swin3D-B also has `KINETICS400_IMAGENET22K_V1`. There are no ImageNet-only video weights. | torchvision `resnet.py`, `s3d.py`, `mvit.py`, `swin_transformer.py` |
| 43 | ST-GCN is BSD-2, 196 + 66 + 157 lines; CTR-GCN is CC BY-NC 4.0; MS-TCN is "MIT+CC"; OpenPose is non-commercial | CONFIRMED | MS-TCN is **supervised**: it needs frame-wise ground-truth labels (`gt_path`) and was tested only with PyTorch 0.4.1 and Python 2.7. | https://github.com/yysijie/st-gcn, https://github.com/yabufarha/ms-tcn |
| 44 | MMAction2 ST-GCN 88.95 / 92.34 (3.1 M, 3.8 G); ST-GCN++ 89.29; PoseC3D 93.6 / 93.5 (2.0 M, 20.6 G) | CONFIRMED | | https://github.com/open-mmlab/mmaction2/tree/main/configs/skeleton/stgcn |
| 45 | Captum Integrated Gradients casts step sizes to float32 (line 377); this removes the float64-on-MPS error in captum#1240 | CONFIRMED | | https://github.com/meta-pytorch/captum/issues/1240 |
| 46 | Captum `ShapleyValues` needs "16 distinct coalitions" for 4 stages | **CORRECTED** | Captum evaluates every permutation, "a total of n * n! evaluations" (docstring), so **96 forward passes** for 4 stages. The 2⁴ = 16-coalition exact computation has to be written by hand. | captum 0.9.0 `attr/_core/shapley_value.py` |
| 47 | `LayerGradCam` keeps the time axis | CONFIRMED | It averages gradients over dims ≥ 2 and keeps the layer's T×H×W. That T is the **layer's** temporal size (see missed item 4). | captum 0.9.0 `layer/grad_cam.py` |
| 48 | CigDet: 557 images (446 / 111), YOLO format, CC BY 4.0 | CONFIRMED | Contributor Ali Khan, 28 March 2024, DOI 10.17632/6hyrr8typ7.1. | https://data.mendeley.com/datasets/6hyrr8typ7/1 |
| 49 | Ultralytics AGPL: free for "Academic research and university coursework", but you must open-source the whole project | CONFIRMED | | https://www.ultralytics.com/license |
| 50 | Papers: arXiv 2203.12602 (VideoMAE) and 2102.05095 (TimeSformer) | CONFIRMED | VideoMAE: Tong, Song, Wang, Wang, 2022. TimeSformer, "Is Space-Time Attention All You Need for Video Understanding?": Bertasius, Wang, Torresani, 2021. | https://export.arxiv.org/api/query?id_list=2203.12602,2102.05095 |
| 51 | Training-time estimates (FLOP-based) | **CORRECTED (×2)** | The video and skeleton "GFLOPs" in the model zoos are multiply-accumulates (MACs). My hand count for r3d_18 at 16×112² gives 40.67 G MACs, and torchvision lists `_ops` 40.697. The ViT-B 1568-token count also matches VideoMAE's 180 G as MACs. The TFLOP/s throughput figures count 2 FLOPs per MAC (2·8192³ / 46.556 ms = 23.6 TFLOP/s). So every video and skeleton estimate should be **about doubled**. The YOLO figures stay as they are: Ultralytics already multiplies thop MACs by 2. | torchvision `resnet.py`; #192229; Ultralytics `torch_utils.py:get_flops` |
| 52 | M4 GPU about 3.8–4.3 TFLOPS; star counts; UniFormerV2 licence; grad-cam PR #472 | NOT RE-CHECKED | Low impact. Note that grad-cam 1.5.7 is sdist-only (pure Python). | — |

## 2. What the report missed that changes the recommendation

1. **Training time is about 2× too optimistic.** The cause is the MAC-vs-FLOP mix-up in row 51.
   - R(2+1)D-18, 16 frames: about 4–17 h. With 8 frames: about 2–8 h.
   - X3D-S: about 0.6–2.4 h.
   - ST-GCN, 30 epochs: about 0.8–3.2 h (MMAction2's 3.8 G is probably also MACs, UNVERIFIED).
   - Total: about 7–24 h instead of 3.5–12 h, so the plan no longer fits 10–12 h without cuts.
2. **The Shapley cost was understated about 6×** if Captum's `ShapleyValues` is used: 96 forward passes per clip, not 16 (row 46). An exact 16-coalition loop is about 20 lines of own code.
3. **The macOS gate is 26.2+, and 26.2 itself gave wrong results.** On the current macOS 15.7.4, every Conv3d uses the SIMD path. The only safe upgrade target is ≥ 26.3. Updating the OS is the student's decision.
4. **Temporal resolution limits stage-level explanation.**
   - torchvision R3D / R(2+1)D downsample time with stride 2 in layers 2–4 (`get_downsample_stride` returns `(s, s, s)`, see https://github.com/pytorch/vision/blob/main/torchvision/models/video/resnet.py). For 16 input frames, layer4 has only T = 2, so temporal Grad-CAM cannot separate four stages.
   - X3D has `stage_temporal_stride=(1,1,1,1)` (https://github.com/facebookresearch/pytorchvideo/blob/main/pytorchvideo/models/x3d.py), so it keeps all 13 frames.
   - VideoMAE uses `tubelet_size` = 2, giving 8 time tokens.
5. **The pretraining windows are too short to contain the whole gesture.**
   - torchvision: 16 frames at 15 fps, about 1.07 s.
   - X3D-S: 13 frames at stride 6, about 2.6 s at 30 fps.
   - These are arithmetic from the protocols in rows 35–37. For the stage analysis, one input must hold the whole raise → hold → lower → exhale cycle, so sample sparsely (for example 16 frames over 6–10 s) and fine-tune with that sampling.
6. **Repetitions are rarely visible inside a 10-second Kinetics clip.**
   - Puff-topography papers report puff durations of about 1.2–2.6 s and gaps between puffs of about 19–28 s.
   - **Only partly verified:** the articles' existence and metadata I checked through Europe PMC (Brinkman et al. 2015, Chem Res Toxicol, 10.1021/tx500318h; Joseph et al. 2018, Drug Alcohol Depend, 10.1016/j.drugalcdep.2018.01.039). The numbers come from search snippets, because the PMC pages were behind a CAPTCHA.
   - So the "several short puffs vs one sip" feature needs longer, untrimmed videos (own recordings), or must be redefined as within-puff dynamics.
7. **Leakage affects every popular pretrained video weight, not only K400 classifiers** (rows 40–42). Only 54 smoking clips in K700-2020 are free of K400 train.
   - AVA-Kinetics labels "smoke" (label_id 54) with person boxes on 263 train and 115 val Kinetics clips, of which 161 and 92 are free of K400 train.
   - Most of those clips are pipe or hookah videos; only 2 + 5 come from the `smoking` class (https://s3.amazonaws.com/kinetics/700_2020/annotations/ava_kinetics_v1_0.tar.gz).
   - A clean smoking test set therefore needs non-Kinetics positives.
   - HMDB51's official download URL now redirects (301) to https://serre.lab.brown.edu, so it is no longer a direct download.
8. **Missing look-alike classes.** There is no vaping or nail-biting class in Kinetics 400/600/700, and no vape class in COCO, Objects365 or LVIS. These two look-alikes need own clips or another dataset.
9. **There are no stage labels anywhere.** Kinetics, AVA and Countix have none; Countix's 53 classes include nothing smoking-related. MS-TCN cannot be trained without frame-wise stage annotations. Use rule-based or `ruptures` segmentation on d(t) and the blendshapes, and hand-label a small subset only for evaluation.
10. **Install hygiene.**
    - Keep only `opencv-contrib-python`: install it last, or force-reinstall it after the other packages (row 23).
    - Pin `mediapipe` (1.1.1 is a day old) and record the version.
    - Pre-install Ultralytics' CLIP for YOLO-World.
    - The Kinetics licence is **UNVERIFIED** from a primary source. The CVDF README states none.

## 3. Corrected final recommendation

- **Pose.**
  - Primary: MediaPipe Tasks with pinned versions, on CPU: `pose_landmarker_full` + `hand_landmarker` + `face_landmarker` with blendshapes. Compute the fingertip–lip distance d(t) and mouth signals, and cache them to `.npz`.
  - Comparison: RTMW-l through rtmlib's "balanced" mode (`rtmw-dw-x-l` 256×192 + YOLOX-m, Whole AP 66.0, about 307 MB).
  - YOLO11-pose only as a wrist-to-nose baseline.
- **Stage segmentation.** Rule-based or change-point segmentation (`ruptures`) on d(t) and the blendshapes. Hand-annotate stage boundaries on about 100–200 clips to evaluate it. Avoid MS-TCN unless frame-level labels are created.
- **Data.**
  - The 14 K700-2020 per-class tars total about 10.3 GB train and 0.7 GB val; all URLs are live and the counts are real.
  - Build a test split with no K400-train YouTube IDs (only 54 such smoking clips exist), and add own recordings for smoking, vaping, nail biting and multi-puff sequences.
- **Clip sampling.** Each input must span the whole raise–hold–lower–exhale cycle. Use sparse sampling over 6–10 s rather than the 1–2.6 s pretraining windows, and train with random stage-dropout.
- **Video networks.**
  - **X3D-S** (pytorchvideo from git + fvcore) is primary. It keeps full temporal resolution, so stage Grad-CAM and occlusion are meaningful, and it is the cheapest model.
  - **R(2+1)D-18 with 8 frames** is the popular baseline. Use input-level stage occlusion only, because layer4 has T = 2.
  - VideoMAE-B frozen features are optional (CC-BY-NC, K400-pretrained).
  - Train in fp32. Global (1,1,1) pooling heads only.
- **macOS and MPS.** On macOS 15 every Conv3d takes the slow path. Either keep the models small, or the student decides to update to macOS ≥ 26.3 (not 26.2). In both cases run a CPU-vs-MPS output check and a 50-iteration benchmark before fixing epochs.
- **Budget, after the ×2 correction.**
  - Pose extraction about 1–2 h (benchmark first).
  - X3D-S about 0.6–2.4 h.
  - R(2+1)D-18 8f about 2–8 h; reduce epochs or freeze early layers.
  - ST-GCN (pure-PyTorch port) about 0.8–3 h.
  - YOLO11n on CigDet about 0.25–1 h.
  - To stay at or under 12 h, drop R(2+1)D or Swin and keep X3D-S + ST-GCN + a small TCN/BiGRU on stage features.
- **Significance.**
  - Captum `FeatureAblation` (5 passes per clip) plus a hand-coded exact Shapley over 16 coalitions, not Captum's 96-evaluation version.
  - Report the pairwise "smoking vs X" drop in AUC or margin for each stage.
  - Add permutation importance on the tabular stage features.
- **Detection.** YOLO11n fine-tuned on CigDet (CC BY 4.0), run on hand and mouth crops. AGPL means the Flask app's source must be published. The Apache-2.0 alternative is RT-DETRv2-r18. Do not use X-CLIP or any other K400-trained model as a "zero-shot" baseline on Kinetics smoking clips.