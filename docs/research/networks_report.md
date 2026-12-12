# Popular free networks for each block of the stage-based smoking method, compared (status 2026-10-15)

The task covers the thesis "Method for determining the significance of spatio-temporal features for NN differentiation of actions visually similar to tobacco smoking". The chosen novelty splits the gesture into four stages: (1) the hand rises, (2) it holds at the mouth, (3) it lowers, (4) exhale.

All numbers below were opened and checked today unless marked **UNVERIFIED** or **ESTIMATE**. Where a source was read through an API or a raw file, the human-readable page is cited.

---

## 0. Key findings

1. **The target Mac, checked locally with `system_profiler` and `sw_vers`.**
   - MacBook Air (Mac16,13), Apple M4 with a 10-core GPU, 24 GB memory.
   - **macOS 15.7.4 (24G517).** Only the system Python 3.9.6 is installed, so Python 3.12 has to be installed first.
   - Third-party spec sites put the M4 10-core GPU at about 3.8–4.3 TFLOPS FP32 peak. Apple does not publish this figure. Sources: [eatyourbytes](https://www.eatyourbytes.com/applecpu-detail/apple-m4-10-core-gpu/), [nanoreview](https://nanoreview.net/en/gpu-compare/apple-m4-pro-gpu-20-core-vs-apple-m4-gpu-10-core).
2. **YOLO-pose has no mouth points and no fingertips.**
   - It outputs 17 COCO keypoints: nose, eyes, ears, shoulders, elbows, wrists, hips, knees and ankles ([Ultralytics pose docs](https://docs.ultralytics.com/tasks/pose/)).
   - So a "fingertip–lip distance" cannot be computed from it.
   - MediaPipe can: pose points 9 and 10 are the mouth corners, the hand model gives 21 points per hand, and the face model gives 478 points plus 52 blendshapes. RTMW can too, with 133 whole-body points.
3. **MediaPipe changes.**
   - The legacy `mp.solutions` API was removed from version 0.10.30 onwards ([issue #6192](https://github.com/google-ai-edge/mediapipe/issues/6192)). Use the **Tasks API** with `.task` model files.
   - In the Python package the GPU delegate is "limited to Ubuntu platforms", so it runs **on CPU on a Mac** ([base_options.py](https://github.com/google-ai-edge/mediapipe/blob/master/mediapipe/tasks/python/core/base_options.py)).
4. **PyTorch 2.14 Conv3d on MPS.**
   - It now uses Metal kernels: PR [#188802](https://github.com/pytorch/pytorch/pull/188802) is contained in `release/2.14` (I checked with the GitHub compare API).
   - The fast `conv3d_mpp` kernel only runs on **macOS 26+**. Older macOS versions fall back to `conv3d_simd` ([#188802](https://github.com/pytorch/pytorch/pull/188802)).
   - In the benchmark of PR [#192229](https://github.com/pytorch/pytorch/pull/192229), SIMD reached 1.95 TFLOP/s against 20.02 for MPP, about 10× slower.
   - **On macOS 26.2, Conv3d returned silently wrong results.** The reporter fixed it by updating to 26.7, and a maintainer could not reproduce it on 26.3 ([#197114](https://github.com/pytorch/pytorch/issues/197114)).
   - So on this Mac (macOS 15) 3D CNNs run on the slow path. Either update to macOS 26.3 or later (not 26.2), or keep the 3D CNN small, and in both cases run a CPU-vs-MPS output check once.
5. **`adaptive_avg_pool3d` has no MPS kernel in 2.14.**
   - No MPS entry in [native_functions.yaml@release/2.14](https://github.com/pytorch/pytorch/blob/release/2.14/aten/src/ATen/native/native_functions.yaml), and PR [#195273](https://github.com/pytorch/pytorch/pull/195273) is still open.
   - The exception is output size (1,1,1), which is rewritten to `mean()` ([AdaptiveAveragePooling3d.cpp](https://github.com/pytorch/pytorch/blob/release/2.14/aten/src/ATen/native/AdaptiveAveragePooling3d.cpp)). Standard global-pooling classifier heads therefore work.
6. **`pytorchvideo` 0.1.5 on PyPI (January 2022, sdist only) is broken with current torchvision.**
   - Its line `import torchvision.transforms.functional_tensor as F_t` fails. I found it in the sdist (`pytorchvideo/transforms/augmentations.py:9`); the module was made private in newer torchvision ([forum](https://discuss.pytorch.org/t/no-module-named-torchvision-transforms-functional-tensor/206390)).
   - The GitHub `main` branch no longer has this import. Install from git, or load models through `torch.hub`.
7. **Licences that matter.**
   - VideoMAE v1/v2 and TimeSformer weights are **CC-BY-NC-4.0** (HF model cards). That is fine for a non-commercial thesis.
   - Ultralytics is **AGPL-3.0**. It is free for "academic research and university coursework", but the whole project must then be open-sourced ([Ultralytics licence](https://www.ultralytics.com/license)).
   - OpenPose allows only academic or non-profit non-commercial use ([LICENSE](https://github.com/CMU-Perceptual-Computing-Lab/openpose/blob/master/LICENSE)).
   - CTR-GCN is CC BY-NC 4.0 ([LICENSE](https://github.com/Uason-Chen/CTR-GCN/blob/main/LICENSE)).
8. **Every Kinetics-400 classifier head already contains `smoking` (index 316) and `smoking hookah` (317).**
   - Confirmed in [torchvision `_meta.py`](https://github.com/pytorch/vision/blob/main/torchvision/models/_meta.py) and the [VideoMAE config](https://huggingface.co/MCG-NJU/videomae-base-finetuned-kinetics/blob/main/config.json).
   - **Leakage risk.** By YouTube-ID match, 38 of the 48 Kinetics-700-2020 *val* `smoking` videos are in K400 *train*, and 567 of 581 K700 train `smoking` IDs are in K400 train or val. Computed from the annotation CSVs at [K700-2020](https://s3.amazonaws.com/kinetics/700_2020/annotations/train.csv) and [K400](https://s3.amazonaws.com/kinetics/400/annotations/train.csv).
9. **The K700-2020 videos on CVDF come as one tar per class.**
   - Train `smoking` is `k700_train_559.tar.gz` (483 MB) and val is `k700_val_559.tar.gz` (44 MB). I checked this by reading the first archive member ([CVDF repo](https://github.com/cvdfoundation/kinetics-dataset)).
   - So only the needed classes have to be downloaded.
10. **MMAction2, MMPose and pyskl are a poor fit on this Mac.**
    - mmcv has no wheels at all: only an sdist for 2.2.0 ([PyPI](https://pypi.org/project/mmcv/)).
    - MMAction2 requires `mmcv>=2.0.0rc4,<2.2.0` ([mminstall.txt](https://github.com/open-mmlab/mmaction2/blob/main/requirements/mminstall.txt)). pyskl pins `mmcv-full==1.5.0` and `decord`, and decord has no macOS arm64 wheels ([pyskl requirements](https://github.com/kennymckormick/pyskl/blob/main/requirements.txt), [decord PyPI](https://pypi.org/project/decord/)).
    - The original ST-GCN is about 420 lines of pure PyTorch and NumPy under BSD-2-Clause ([st_gcn.py](https://github.com/yysijie/st-gcn/blob/master/net/st_gcn.py)).
11. **Captum 0.9.0 covers the stage-significance measurement.**
    - `FeatureAblation(feature_mask=stage_id)` is exactly "hide one stage".
    - `ShapleyValues` gives exact Shapley values over the 4 stages (4! = 24 permutations, 16 distinct coalitions).
    - Its Integrated Gradients already casts the step sizes to float32 (`torch.tensor(step_sizes).float()`, line 377 in the 0.9.0 wheel). That removes the float64-on-MPS failure from [captum#1240](https://github.com/meta-pytorch/captum/issues/1240).

---

## 1. Pose and keypoint estimation (need wrist, fingertips and mouth on every frame)

| Model | Mouth points | Fingertips | Published accuracy | Published speed | Size | Install on macOS arm64, Python 3.12 | Licence |
|---|---|---|---|---|---|---|---|
| **YOLO11-pose** n/s/m/l/x | none (nose, eyes, ears only) | none (wrist only) | COCO-kpt mAP50-95: 50.0 / 58.9 / 64.9 / 66.1 / 69.5 ([yolo11.md](https://github.com/ultralytics/ultralytics/blob/main/docs/en/models/yolo11.md)) | n: 52.4 ms CPU-ONNX, 1.7 ms on T4-TRT; 2.9 M params, 7.5 GFLOPs (same source) | n 6.3 MB, s 20.4, m 42.5, l 53.2, x 118.5 MB ([assets v8.3.0](https://github.com/ultralytics/assets/releases/tag/v8.3.0)) | `ultralytics` 8.4.177 is pure Python; needs `torch` 2.14.1 (cp312 macosx_14_0_arm64 wheel, 127 MB) ([PyPI](https://pypi.org/project/ultralytics/), [torch](https://pypi.org/project/torch/)) | AGPL-3.0 |
| **YOLO26-pose** (now the default generation) | none | none | 57.2 (n) to 71.6 (x) ([pose docs](https://docs.ultralytics.com/tasks/pose/)) | n: 40.3 ms CPU-ONNX; 2.9 M params, 7.6 GFLOPs (same) | n 7.9 MB, s 24.2 MB ([assets v8.4.0](https://github.com/ultralytics/assets/releases/tag/v8.4.0)) | same as YOLO11 | AGPL-3.0 |
| **MediaPipe Pose Landmarker** (BlazePose GHUM 3D, 33 points) | 9 = mouth_left, 10 = mouth_right | coarse: 17–22 (pinky, index, thumb per hand) ([pose_landmarker.py](https://github.com/google-ai-edge/mediapipe/blob/master/mediapipe/tasks/python/vision/pose_landmarker.py)) | PCK@0.2 on Yoga/Dance/HIIT, 17 COCO points only: Heavy 96.4/97.2/97.5, Full 95.5/96.3/95.7, Lite 90.2/92.5/93.5 ([pose.md](https://github.com/google-ai-edge/mediapipe/blob/master/docs/solutions/pose.md)) | 2017 MacBook Pro: Heavy 38 ms, Full 27 ms, Lite 25 ms (same source, legacy). On M4: **UNVERIFIED** | lite 5.78 MB, full 9.40 MB, heavy 30.66 MB (HTTP HEAD on the [model URLs](https://developers.google.com/edge/mediapipe/solutions/vision/pose_landmarker)) | `mediapipe` 1.1.1 wheel `py3-none-macosx_11_0_arm64` (37.2 MB), classifiers list Python 3.9–3.14 ([PyPI](https://pypi.org/project/mediapipe/)); CPU only on macOS | Apache-2.0 (package) |
| **MediaPipe Hand Landmarker** (21 points per hand) | – | tips 4, 8, 12, 16, 20 ([hand_landmarker.py](https://github.com/google-ai-edge/mediapipe/blob/master/mediapipe/tasks/python/vision/hand_landmarker.py)) | palm detector AP 95.7 % ([hands.md](https://github.com/google-ai-edge/mediapipe/blob/master/docs/solutions/hands.md)) | Pixel 6: CPU 17.12 ms, GPU 12.27 ms ([guide](https://developers.google.com/edge/mediapipe/solutions/vision/hand_landmarker)) | 7.82 MB | same | Apache-2.0 |
| **MediaPipe Face Landmarker** (478 points plus 52 blendshapes) | full lips (for example corners 61 and 291 in `FACE_LANDMARKS_LIPS`); blendshapes cheekPuff=6, jawOpen=25, mouthClose=27, mouthFunnel=32, mouthPucker=38 ([face_landmarker.py](https://github.com/google-ai-edge/mediapipe/blob/master/mediapipe/tasks/python/vision/face_landmarker.py)) | – | not published on the page | not published | 3.76 MB ([guide](https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker)) | same | Apache-2.0 |
| **MediaPipe Holistic** (pose 33 + face 478 + 2×21 hands, optional blendshapes) | yes | yes | – | "real time", no numbers ([guide](https://developers.google.com/edge/mediapipe/solutions/vision/holistic_landmarker)) | 13.68 MB | Python guide exists (same page) | Apache-2.0 |
| **RTMW** through `rtmlib` (ONNX, 133 COCO-WholeBody points) | face 23–90 (68 iBUG points; mouth 71–90) ([coco_wholebody.py](https://github.com/open-mmlab/mmpose/blob/main/configs/_base_/datasets/coco_wholebody.py)) | left hand 91–111, right 112–132 | Whole AP on COCO-WholeBody val: RTMW-m 58.2; RTMW-l 66.0 (256×192) and 70.1 (384×288); RTMW-x 70.2. GFLOPs 4.3 / 7.9 / 17.7 / 29.3 ([RTMPose README](https://github.com/open-mmlab/mmpose/tree/main/projects/rtmpose)) | the body model RTMPose-m takes 11.06 ms ORT on an i7-11700; RTMW CPU latency not published. On M4: **UNVERIFIED** | rtmw-dw-m-s 58.1 MB, rtmw-dw-l-m 120.0 MB, rtmw-dw-x-l 212.7 MB (256×192) / 213.4 MB (384×288); detector YOLOX-tiny 18.9 MB / YOLOX-m 94.2 MB (HEAD on the [rtmlib](https://github.com/Tau-J/rtmlib) URLs) | `rtmlib` 0.0.16 pure wheel (Python ≥3.10) plus `onnxruntime` 1.31.0 cp312 macosx_14_0_arm64 (20.9 MB) ([PyPI](https://pypi.org/project/onnxruntime/)); `device='mps'` maps to `CoreMLExecutionProvider` ([base.py](https://github.com/Tau-J/rtmlib/blob/main/rtmlib/tools/base.py)) | Apache-2.0 (code); training-data licences **UNVERIFIED** |
| **DWPose-m** (rtmlib, 133 points) | yes | yes | Whole AP 60.6, 2.22 GFLOPs ([RTMPose README](https://github.com/open-mmlab/mmpose/tree/main/projects/rtmpose)) | 13.50 ms ORT on i7-11700 (same) | 67.0 MB | same | Apache-2.0 |
| **ViTPose / ViTPose++** (HF transformers) | base-simple: 17 COCO, no mouth | – | ViTPose++-b 77.0 COCO AP; whole-body ViTPose++-b 57.4 ([rtmlib table](https://github.com/Tau-J/rtmlib)) | needs a separate person detector (the docs use RT-DETR) ([HF docs](https://huggingface.co/docs/transformers/model_doc/vitpose)) | vitpose-base-simple 85.9 M params, 343.7 MB; plus-small 132.6 MB; plus-base 501.6 MB ([HF API](https://huggingface.co/usyd-community/vitpose-base-simple)) | `transformers` 5.19.0 pure wheel (Python ≥3.10) ✓ | Apache-2.0 |
| **OpenPose** (135 points) | 70-point face | 21 per hand | – | GPU-oriented; CPU-only build "highly recommended: ≥8 cores" ([install doc](https://github.com/CMU-Perceptual-Computing-Lab/openpose/blob/master/doc/installation/0_index.md)) | – | no pip wheel; Caffe build from source | academic non-commercial only |

**Notes for the method**
- The hand–mouth distance curve d(t) needs fingertip positions relative to the lips.
  - With YOLO-pose this is only "wrist relative to an estimated mouth", because it has no mouth point.
  - The grip type is also informative: a pinch between index and middle finger for a cigarette versus a wrap grip for a cup. Measuring it needs the 21-point hand model.
- The face blendshapes (mouthPucker/Funnel, cheekPuff, jawOpen) give observable signals for the "hold at mouth" puff and the "exhale" stage, without relying on visible smoke ([face_landmarker.py](https://github.com/google-ai-edge/mediapipe/blob/master/mediapipe/tasks/python/vision/face_landmarker.py)).
- MediaPipe has `num_poses` for several people ([pose_landmarker.py](https://github.com/google-ai-edge/mediapipe/blob/master/mediapipe/tasks/python/vision/pose_landmarker.py)) and a `VIDEO` running mode ([guide](https://developers.google.com/edge/mediapipe/solutions/vision/pose_landmarker)).
- **ESTIMATE of extraction cost:** 5,000 clips × 10 s × 10 fps = 500k frames. At 15–50 ms per frame for pose, hand and face together, that is 2.1–6.9 h in one process, or about 0.5–1.7 h with 4 processes. The per-frame time on M4 is **UNVERIFIED**, so benchmark 200 frames first. Cache the keypoints to `.npz` once and reuse them in every later experiment.

---

## 2. Video action classifiers to fine-tune

GFLOPs are per view at each model's reference input. Top-1 accuracies use different test protocols, as noted.

| Model | Params | GFLOPs per view (input) | K400 top-1 | Pretrained weights (exact) | Size | Licence | MPS notes |
|---|---|---|---|---|---|---|---|
| **X3D-XS / S / M** | 3.79 M | 0.91 / 2.96 / 6.72 (4×12, 13×6, 16×5) | 69.12 / 73.33 / 75.94 (30 views) ([PTV zoo](https://github.com/facebookresearch/pytorchvideo/blob/main/docs/source/model_zoo.md)) | `torch.hub.load('facebookresearch/pytorchvideo','x3d_s',pretrained=True)`; crops 182 / 182 / 256 ([hub page](https://pytorch.org/hub/facebookresearch_pytorchvideo_x3d/)) | `X3D_XS/S/M.pyth`, 30.8 MB each (HEAD) | Apache-2.0 | depthwise Conv3d goes to `conv3d_simd` on macOS <26 |
| **SlowFast R50 8×8** | 34.57 M | 65.71 | 76.94 ([PTV zoo](https://github.com/facebookresearch/pytorchvideo/blob/main/docs/source/model_zoo.md)) | hub `slowfast_r50` | `SLOWFAST_8x8_R50.pyth` 277.1 MB | Apache-2.0 | input is a two-pathway list |
| **R3D-18** | 33.4 M | 40.70 (16×112²) | 63.20 (single crop, 16 frames) ([torchvision](https://docs.pytorch.org/vision/stable/models.html)) | `torchvision.models.video.r3d_18(weights="KINETICS400_V1")` | `r3d_18-b3b3357e.pth` 133.5 MB | BSD (code) | convolutions have `bias=False`; MPP no-bias path in 2.14 ([#192229](https://github.com/pytorch/pytorch/pull/192229)) |
| **MC3-18** | 11.7 M | 43.34 | 63.96 | `mc3_18` | 46.8 MB | BSD | same |
| **R(2+1)D-18** | 31.5 M | 40.52 (16×112²) | 67.46 | `r2plus1d_18(weights="KINETICS400_V1")`; resize 128×171, crop 112 ([source](https://github.com/pytorch/vision/blob/main/torchvision/models/video/resnet.py)) | `r2plus1d_18-91a641e6.pth` 126.2 MB | BSD | 1×3×3 and 3×1×1 kernels; MPP shapes listed on macOS 26 ([#188802](https://github.com/pytorch/pytorch/pull/188802)) |
| **S3D** | 8.3 M | 17.98 | 68.37 | `s3d` | `s3d-d76dad2f.pth` 33.5 MB | BSD | cheap alternative baseline |
| **MViTv2-S** | 34.5 M | 64.22 (16×224²) | 80.76 | `mvit_v2_s` | `mvit_v2_s-ae3be167.pth` 138.3 MB | BSD | pooling attention uses Conv3d |
| **Video Swin-T** (torchvision `swin3d_t`) | 28.2 M | 43.88 | 77.72 (S 79.52, B 79.43; B-IN22K 81.64) | `swin3d_t` | 127.4 MB | BSD (code), Apache-2.0 (original repo) | MMAction2 lists Swin-T 32×2 at 88 G, 78.90 ([README](https://github.com/open-mmlab/mmaction2/tree/main/configs/recognition/swin)) |
| **VideoMAE-S / B** | 22 M / 87 M | 57 / 180 (16×224²) | 79.0 / 81.5 (5×3 views) ([paper Table 7](https://arxiv.org/abs/2203.12602)); the HF card for B gives 80.9 ([card](https://huggingface.co/MCG-NJU/videomae-base-finetuned-kinetics)) | `MCG-NJU/videomae-small-finetuned-kinetics`, `MCG-NJU/videomae-base-finetuned-kinetics`; self-supervised only (no head): `MCG-NJU/videomae-base` | 88.2 MB / 346.2 MB / 376.9 MB ([HF API](https://huggingface.co/api/models/MCG-NJU/videomae-base-finetuned-kinetics?blobs=true)) | **CC-BY-NC-4.0** | mostly matmul; one Conv3d for patch embedding |
| **VideoMAE V2-B** | – | – | **UNVERIFIED** | `OpenGVLab/VideoMAEv2-Base` (custom code, `trust_remote_code`) ([HF](https://huggingface.co/OpenGVLab/VideoMAEv2-Base)) | 344.9 MB | CC-BY-NC-4.0 | – |
| **TimeSformer-B** (8×224) | 121.4 M | paper: "0.59 TFLOPs" inference; whether this is per view or for all 3 views is not stated ([paper](https://arxiv.org/abs/2102.05095)) | 78.0 (paper) / 77.9 (repo) | `facebook/timesformer-base-finetuned-k400` (k600 also available) | 486.3 MB | CC-BY-NC-4.0; **repo archived 2025-01-01** ([repo](https://github.com/facebookresearch/TimeSformer)) | matmul-heavy |
| **UniFormerV2-B/16** (CLIP initialisation) | 115 M | "0.1 T" (4×3 views) | 84.3 (reference) / 84.4 (MMAction2) ([MMAction2](https://github.com/open-mmlab/mmaction2/tree/main/configs/recognition/uniformerv2)) | MMAction2 checkpoint only; not on HF | **UNVERIFIED** | GitHub says Apache-2.0, README says MIT (inconsistent) ([repo](https://github.com/OpenGVLab/UniFormerV2)) | needs MMAction2 and mmcv, so impractical on this Mac |
| *extra:* ViViT-B | – | – | – | `google/vivit-b-16x2-kinetics400` | 355.9 MB | MIT | – |
| *extra:* X-CLIP, zero-shot text prompts | – | – | – | `microsoft/xclip-base-patch16-zero-shot` | 779.8 MB | MIT ([HF](https://huggingface.co/microsoft/xclip-base-patch16-zero-shot)) | possible zero-training baseline |

**2.1 MPS facts (PyTorch 2.14.1, released 2026-09-30, [PyPI](https://pypi.org/project/torch/))**
- **Conv3d forward** dispatches as follows ([#188802](https://github.com/pytorch/pytorch/pull/188802)):
  - 1×1×1 kernels go to `mm`;
  - shapes where an im2col heuristic wins go to unfold plus matmul;
  - `conv3d_mpp` is used only on macOS 26 or later;
  - everything else goes to `conv3d_simd`.
- **Throughput history.** In 2.12, conv3d ran at about 7 % of matmul throughput. A 2.14 nightly with bias reached 97 % ([#192213](https://github.com/pytorch/pytorch/issues/192213)).
- **channels_last_3d** gets an NDHWC fast path from 2.13 onward ([#184612](https://github.com/pytorch/pytorch/pull/184612)).
- **AMP plus Conv3d:** a type-mismatch issue is listed as open ([#160415](https://github.com/pytorch/pytorch/issues/160415)). Train in **fp32**.
- **3D pooling:** `avg_pool3d` and `max_pool3d` have MPS kernels; `adaptive_avg_pool3d` is covered only for (1,1,1) output (Key finding 5).
- **"slow_conv3d_forward not implemented" errors** are usually an input left on the CPU while the weights are on MPS ([#117949](https://github.com/pytorch/pytorch/issues/117949)).

**2.2 Install notes**
- torchvision 0.29.1 has a cp312 macOS arm64 wheel ([PyPI](https://pypi.org/project/torchvision/)).
- pytorchvideo: install from GitHub `main`, plus `fvcore`, which is an sdist only ([PyPI](https://pypi.org/project/fvcore/)).
- Video decoding: **PyAV** 19.0.1 has a cp312-abi3 macOS-14 arm64 wheel and needs Python ≥3.12 ([PyPI](https://pypi.org/project/av/)); OpenCV is the alternative. decord has no arm64 Mac wheel.
- Offline use of Hugging Face models: set `HF_HUB_OFFLINE=1` or pass `local_files_only=True` ([HF docs](https://huggingface.co/docs/transformers/installation)).

**2.3 The "smoking" class and leakage**
- **K400** contains smoking, smoking hookah, drinking, drinking beer, drinking shots, 9 "eating …" classes, tasting food, tasting beer, yawning, brushing teeth, sneezing, blowing nose and whistling ([label_map_k400](https://github.com/open-mmlab/mmaction2/blob/main/tools/data/kinetics/label_map_k400.txt)).
- **K600 and K700** add smoking pipe, sipping cup, using inhaler, talking on cell phone, chewing gum, licking and putting on lipstick; K700 also adds coughing ([k600](https://github.com/open-mmlab/mmaction2/blob/main/tools/data/kinetics/label_map_k600.txt), [k700](https://github.com/open-mmlab/mmaction2/blob/main/tools/data/kinetics/label_map_k700.txt)).
- **K700-2020 has no plain "drinking" class.** No Kinetics version has nail biting.
- **Clip counts in K700-2020 (train/val):**

| Class | Train | Val |
|---|---|---|
| smoking | 581 | 48 |
| smoking hookah | 939 | 49 |
| smoking pipe | 709 | 49 |
| sipping cup | 819 | 49 |
| drinking shots | 787 | 49 |
| eating burger | 936 | 46 |
| tasting food | 906 | 47 |
| talking on cell phone | 724 | 48 |
| using inhaler | 563 | 49 |
| yawning | 723 | 48 |
| brushing teeth | 979 | 48 |
| chewing gum | 647 | 47 |
| coughing | 551 | 47 |

  These come from the [CSV](https://s3.amazonaws.com/kinetics/700_2020/annotations/train.csv). Clips that are actually present in the tars may be fewer (**UNVERIFIED**).
- **Leakage (Key finding 8):** do not test K400-pretrained models on Kinetics smoking clips. Use your own or non-Kinetics test clips, or start from the self-supervised `videomae-base` (no labels) or ImageNet weights.

**2.4 ESTIMATE of fine-tuning time on about 5,000 clips**
- Assumptions:
  - training FLOPs ≈ 3 × forward FLOPs × clips × epochs;
  - effective throughput of 0.3 TFLOP/s (about 8 % of peak, in line with the SIMD/matmul ratio of 1.95/23.6 in [#192229](https://github.com/pytorch/pytorch/pull/192229)) versus 1.2 TFLOP/s (MPP path or matmul-heavy models);
  - video decoding excluded, because clips are pre-decoded to uint8 once (for example 13×182² ≈ 1.3 MB per clip, about 6.5 GB for 5k).
- **These are rough estimates. Measure 50 iterations before planning.**

| Model (epochs) | Train PFLOP | Hours at 0.3 / 1.2 TFLOP/s |
|---|---|---|
| X3D-XS (30) | 0.41 | 0.38 / 0.09 |
| **X3D-S (30)** | 1.33 | 1.2 / 0.3 |
| X3D-M (30) | 3.0 | 2.8 / 0.7 |
| S3D (15) | 4.0 | 3.8 / 0.9 |
| **R(2+1)D-18, 16 frames (15)** | 9.1 | 8.4 / 2.1; 8 frames is about half |
| Swin3D-T (15) | 9.9 | 9.1 / 2.3 |
| MViTv2-S (15) | 14.5 | 13.4 / 3.3 |
| SlowFast R50 (15) | 14.8 | 13.7 / 3.4 |
| VideoMAE-B full fine-tune (10) | 27 | 25 / 6.3 |
| VideoMAE-B frozen-feature extraction (one pass) | 0.9 | 0.83 / 0.21 |

Note that X3D's low FLOP count does not translate fully into speed, because depthwise convolutions are memory-bound.

---

## 3. Skeleton-based recognition

| Option | NTU60-XSub (2D keypoints) | Params / FLOPs | Code and licence | Installs on this Mac? |
|---|---|---|---|---|
| **ST-GCN**, original | – | – | pure PyTorch and NumPy: `st_gcn.py` 196 lines + `tgcn.py` 66 + `graph.py` 157; BSD-2-Clause ([repo](https://github.com/yysijie/st-gcn)) | ✓ copy the code and define a custom graph layout |
| ST-GCN (MMAction2) | joint 88.95; 4-stream 92.34 | 3.1 M / 3.8 G | Apache-2.0 ([README](https://github.com/open-mmlab/mmaction2/tree/main/configs/skeleton/stgcn)) | ✗ needs mmcv <2.2 (sdist only) |
| ST-GCN++ (MMAction2 / pyskl) | joint 89.29; 4-stream 92.77 | 1.39 M / 1.95 G ([README](https://github.com/open-mmlab/mmaction2/tree/main/configs/skeleton/stgcnpp)) | Apache-2.0 | ✗ (mmcv; pyskl pins mmcv-full 1.5.0 and decord) |
| CTR-GCN | – | – | model file imports only torch and numpy, but **CC BY-NC 4.0** ([repo](https://github.com/Uason-Chen/CTR-GCN)) | ✓ by copying the code |
| PoseC3D (SlowOnly-R50 on heatmaps) | 93.5–93.6 | 2.0 M / 20.6 G ([README](https://github.com/open-mmlab/mmaction2/tree/main/configs/skeleton/posec3d)) | Apache-2.0 | ✗, and it uses Conv3d |
| 1D-CNN, TCN or BiGRU on d(t) plus stage features | – | MFLOPs | own code | ✓, trains in minutes (**ESTIMATE**) |
| MS-TCN (frame-wise stage segmentation) | – | – | "MIT+CC License" ([LICENSE](https://github.com/yabufarha/ms-tcn/blob/master/LICENSE)) | ✓ pure PyTorch |
| Change-point detection (non-NN) | – | – | `ruptures` 1.1.10, BSD-2, cp312 arm64 wheel ([PyPI](https://pypi.org/project/ruptures/)) | ✓ |

**ESTIMATE:** ST-GCN at about 3.8 GFLOPs per sample × 5k × 80 epochs comes to 4.2 / 1.1 h at 0.3 / 1.2 TFLOP/s. With 30 epochs it is about 0.4–1.6 h. Masking analysis on skeletons is practically free.

---

## 4. Object detection (cigarette, vape, cup, bottle, phone, cutlery, food)

- **Relevant YOLO11 COCO classes** ([coco.yaml](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/cfg/datasets/coco.yaml)): person 0, bottle 39, wine glass 40, cup 41, fork 42, knife 43, spoon 44, bowl 45, banana 46, apple 47, sandwich 48, orange 49, carrot 51, hot dog 52, pizza 53, donut 54, cake 55, cell phone 67, toothbrush 79.
- **There is no cigarette, vape or lighter class.** The only match on "light" is "traffic light".
- **Other vocabularies do have cigarettes:**
  - Objects365 has "Cigar/Cigarette" (196) and "Lighter" (332) ([Objects365.yaml](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/cfg/datasets/Objects365.yaml)).
  - LVIS has cigarette (258), cigarette case/pack (259), hookah (566), lighter (583) and ashtray (23) ([lvis.yaml](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/cfg/datasets/lvis.yaml)).
- YOLO11n detector: 39.5 mAP, 2.6 M params, 6.5 GFLOPs, 5.6 MB ([YOLO11 docs](https://docs.ultralytics.com/models/yolo11/), [assets](https://github.com/ultralytics/assets/releases/tag/v8.3.0)).

**Open-vocabulary detectors**

| Model | Zero-shot accuracy | Size | Licence | Notes |
|---|---|---|---|---|
| YOLO-World v2 s / m / l / x (Ultralytics) | COCO mAP 37.7 / 43.0 / 45.8 / 47.1 ([yolo-world.md](https://github.com/ultralytics/ultralytics/blob/main/docs/en/models/yolo-world.md)) | 25.9 / 57.2 / 94.2 / 146.4 MB; `set_classes` loads CLIP ViT-B/32 (354.0 MB) the first time ([text_model.py](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/nn/text_model.py)) | AGPL-3.0 (Ultralytics); the official repo is GPL-3.0 ([repo](https://github.com/AILab-CVC/YOLO-World)) | pretrained on O365v1 + GoldG + CC-LiteV2 (same repo), so "cigarette" boxes were seen in training. Save the custom model after `set_classes` to work offline |
| YOLOE | built-in vocabulary of 4,585 names ([docs](https://docs.ultralytics.com/models/yoloe/)) | yoloe-11s-seg 27.8 MB | AGPL-3.0 | – |
| Grounding DINO tiny (Swin-T) | COCO zero-shot 48.4 ([repo](https://github.com/IDEA-Research/GroundingDINO)) | 689.4 MB | Apache-2.0 | prompts lower-case and ending with "." ([HF](https://huggingface.co/IDEA-Research/grounding-dino-tiny)) |
| OWLv2 `google/owlv2-base-patch16-ensemble` | the base model's figure is **UNVERIFIED** (the abstract's 44.6 LVIS-rare AP is for L/14) ([HF docs](https://huggingface.co/docs/transformers/model_doc/owlv2)) | 619.9 MB | Apache-2.0 | – |

**Cigarette fine-tuning data**
- **CigDet:** 557 images (446 train / 111 test), YOLO format, cigarette boxes only, CC BY 4.0 ([Mendeley](https://data.mendeley.com/datasets/6hyrr8typ7/1)). Verified.
- **Roboflow sets (UNVERIFIED; the pages return 403, so these come from search snippets only):**
  - ivisionbeta: 1,230 images with classes cigarette_in_hand and cigarette_near_mouth ([link](https://universe.roboflow.com/ivisionbeta/cigarette-detection-5g76q));
  - ihj: 480 images ([link](https://universe.roboflow.com/ihj/cigarette-detection-usfmk));
  - cigarette-finder ([link](https://universe.roboflow.com/deyan-markov/cigarette-finder)).
- **ESTIMATE:** YOLO11n for 100 epochs takes 1.0 / 0.25 h on 557 images and 2.2 / 0.56 h on 1,230 images. `device="mps"` is supported ([train docs](https://docs.ultralytics.com/modes/train/)).
- Cigarettes are small objects, so run the detector on a mouth or hand crop taken from the pose output.
- **Licence-free alternative to AGPL:** RT-DETRv2-r18, `PekingU/rtdetr_v2_r18vd`, 80.9 MB, Apache-2.0 ([HF](https://huggingface.co/PekingU/rtdetr_v2_r18vd)). Fine-tuning it on MPS is **UNVERIFIED**.

---

## 5. Explainability and significance methods

| Method | What it answers for the stages | Library | Cost per clip | MPS |
|---|---|---|---|---|
| **Stage occlusion** (`FeatureAblation` with `feature_mask` = stage id per frame) | drop in the "smoking vs X" margin or AUC when stage k is hidden | Captum 0.9.0, BSD-3, py3 wheel ([PyPI](https://pypi.org/project/captum/), [repo](https://github.com/meta-pytorch/captum)) | 5 forward passes (4 stages + 1) | forward only, so device-agnostic |
| **Exact Shapley over 4 stages** (`ShapleyValues`) or KernelSHAP | additive contribution of each stage, including interactions | Captum `ShapleyValues` / `KernelShap`; `shap` 0.53.0, MIT, cp312 arm64 wheel, Python ≥3.12 ([PyPI](https://pypi.org/project/shap/)) | 16 distinct coalitions | forward only |
| **Permutation importance** | importance of tabular stage features (durations, number of puffs, rhythm) | `sklearn.inspection` (scikit-learn 1.9.1 cp312 arm64 wheel ([PyPI](https://pypi.org/project/scikit-learn/))); Captum `FeaturePermutation` permutes across the batch | number of repeats × features | CPU |
| **Integrated Gradients** | per-frame attribution | Captum (fp32 step sizes in 0.9.0) | about 50 × forward+backward | likely OK; an actual run is **UNVERIFIED** |
| **Temporal Grad-CAM** | per-frame relevance, summed within each stage | Captum `LayerGradCam` averages gradients over dimensions ≥2 and sums over channels, so the T axis is kept (source, 0.9.0); `pytorch-grad-cam` 1.5.7 (MIT) handles 5-D activations ([base_cam.py](https://github.com/jacobgil/pytorch-grad-cam/blob/master/pytorch_grad_cam/base_cam.py)) and accepts an MPS device ([PR #472](https://github.com/jacobgil/pytorch-grad-cam/pull/472)) | 1 forward + 1 backward | ✓ |

- **ESTIMATE of masking cost** for 1,000 test clips × 16 coalitions: X3D-S about 0.01–0.04 h, R(2+1)D-18 0.15–0.6 h, VideoMAE-B 0.7–2.7 h.
- **Caveat:** hiding frames shifts the input distribution. Train with random "stage dropout" so the model has seen masked clips, and report the masking fill used (mean frame, held frame or interpolation).

---

## 6. Recommended stack

| Block | Primary | Comparison / baseline | Popularity | Licence | Accuracy | Speed on M4 | Install on Py3.12 arm64 | Offline |
|---|---|---|---|---|---|---|---|---|
| Pose | **MediaPipe Tasks**: Pose full + Hand + Face with blendshapes | **RTMW-l** via rtmlib/ONNX | 37.3k★ mediapipe / 7.95k★ mmpose, 684★ rtmlib (GitHub API) | Apache / Apache | PCK@0.2 95.5–96.3 / Whole AP 66.0 | CPU, ms-level (**UNVERIFIED**) / CoreML EP | ✓ wheel / ✓ wheels | ✓ local `.task` / `.onnx` |
| Video | **X3D-S** (pytorchvideo hub) | **R(2+1)D-18** (torchvision) | 3.6k★ / torchvision | Apache / BSD | 73.33 / 67.46 | 0.3–1.2 h / 2–8 h (**ESTIMATE**) | git install / ✓ | ✓ |
| Video (optional reference) | VideoMAE-B with frozen backbone + linear head | – | 376k HF downloads (`videomae-base`, HF API) | CC-BY-NC | 81.5 | 0.2–0.8 h for features | ✓ | ✓ |
| Skeleton | **ST-GCN** (pure PyTorch port) | **BiGRU / 1D-TCN + Random Forest** on stage features | 1.8k★ | BSD-2 / own code | NTU 88.95 (MMAction2 reference) | 0.4–1.6 h / minutes | ✓ | ✓ |
| Detection | **YOLO11n** (COCO objects) + **YOLO11n fine-tuned on "cigarette"** | **YOLO-World v2-s** zero-shot (or Grounding DINO-tiny, Apache) | 62.5k★ | AGPL (or Apache) | 39.5 mAP / 37.7 zero-shot | 0.6–2.2 h fine-tune | ✓ | ✓ after `set_classes` + save |
| Significance | **Stage occlusion + exact Shapley** (Captum) | **Temporal Grad-CAM** + permutation importance / SHAP | 5.7k★ Captum, 13k★ grad-cam | BSD-3 / MIT | – | minutes | ✓ | ✓ |

- **Total budget ESTIMATE:**
  - pose extraction ≈1–2 h;
  - X3D-S ≈0.3–1.2 h;
  - R(2+1)D-18 with 8 frames ≈1–4 h;
  - ST-GCN ≈0.4–1.6 h;
  - YOLO11n ≈0.6–2.2 h;
  - significance analysis <1 h.
- That is **about 3.5–12 h**. It fits the 10–12 h target only at the mid-to-optimistic end, so benchmark first and adjust frames or epochs.

---

## 7. Model files to download

| File | Size |
|---|---|
| `pose_landmarker_full.task` | 9.40 MB |
| (alt) `pose_landmarker_heavy.task` | 30.66 MB |
| `hand_landmarker.task` | 7.82 MB |
| `face_landmarker.task` | 3.76 MB |
| (alt) `holistic_landmarker.task` | 13.68 MB |
| `rtmw-dw-x-l_simcc-cocktail14_270e-256x192_20231122.zip` | 212.7 MB |
| `yolox_m_8xb8-300e_humanart-c2c7a14a.zip` | 94.2 MB |
| (light pair) `rtmw-dw-l-m_…256x192_20231122.zip` + `yolox_tiny_8xb8-300e_humanart-6f3252f9.zip` | 120.0 + 18.9 MB |
| `X3D_S.pyth` | 30.8 MB |
| `r2plus1d_18-91a641e6.pth` | 126.2 MB |
| (optional) `s3d-d76dad2f.pth` | 33.5 MB |
| (optional) `mvit_v2_s-ae3be167.pth` | 138.3 MB |
| (optional) `MCG-NJU/videomae-base-finetuned-kinetics` | 346.2 MB |
| (optional) `MCG-NJU/videomae-base` | 376.9 MB |
| `yolo11n.pt` | 5.6 MB |
| (optional) `yolo11n-pose.pt` | 6.3 MB |
| `yolov8s-worldv2.pt` | 25.9 MB |
| `ViT-B-32.pt` (CLIP, one-time) | 354.0 MB |
| (alt) `grounding-dino-tiny` | 689.4 MB |

**Data: K700-2020 per-class tars, train / val.** The tar index comes from the alphabetical class order; I verified it for indices 559, 541, 657, 609 and 170.

| Index | Class | Train | Val |
|---|---|---|---|
| 559 | smoking | 483 MB | 44 MB |
| 560 | smoking hookah | 730 MB | 31 MB |
| 561 | smoking pipe | 786 MB | 80 MB |
| 541 | sipping cup | 834 MB | 56 MB |
| 170 | drinking shots | 711 MB | 44 MB |
| 614 | tasting beer | 895 MB | 51 MB |
| 180 | eating burger | 996 MB | 76 MB |
| 615 | tasting food | 1,291 MB | 61 MB |
| 609 | talking on cell phone | 676 MB | 48 MB |
| 657 | using inhaler | 517 MB | 48 MB |
| 698 | yawning | 524 MB | 39 MB |
| 62 | brushing teeth | 894 MB | 48 MB |
| 98 | chewing gum | 512 MB | 39 MB |
| 126 | coughing | 489 MB | 51 MB |

URL pattern: `https://s3.amazonaws.com/kinetics/700_2020/train/k700_train_NNN.tar.gz`.

---

## 8. Unverified items

- Inference latencies of MediaPipe, RTMW and YOLO on M4.
- All training and inference time figures (FLOP-based estimates).
- Image counts and licences of the Roboflow datasets.
- OWLv2-base zero-shot AP.
- VideoMAE V2-B accuracy.
- UniFormerV2 checkpoint sizes and the licence conflict.
- Whether HF ViTPose++ with `dataset_index=5` outputs 133 points.
- Licence terms of the MediaPipe model cards.
- Integrated Gradients actually running on MPS.
- Whether rtmlib's dual opencv-python / opencv-contrib-python dependency causes a conflict.
- The number of clips actually present inside each Kinetics tar.

Annotation and source files I saved:
- `/private/tmp/claude-501/-Users-darynka-Desktop-Claude/5df7a124-cf8c-4310-ad62-6561fe7e63b5/scratchpad/research/kinetics/` (`k700_train.csv`, `k700_val.csv`, `k400_train.csv`, `k400_val.csv`)
- `.../research/labels/` (Kinetics label maps, `coco.yaml`, `o365.yaml`, `lvis.yaml`)
- `.../research/pypi/` (PyPI metadata JSON)
- `.../research/mma/` (MMAction2 READMEs)