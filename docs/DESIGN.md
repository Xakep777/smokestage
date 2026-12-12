# smokestage — design and module contracts (topic 2)

Method: **«Метод визначення значущості просторово-часових ознак для нейромережевої диференціації візуально подібних
до тютюнопаління поведінкових дій»**. Chosen novelty: the hand-to-mouth gesture is split automatically (from video
pose keypoints) into stages **raise → hold → lower → exhale**, and for every pair «smoking vs look-alike X» the method
measures how much each stage (and its duration / repetitions) contributes to the networks' discrimination, by hiding
one stage at a time and measuring the drop of the pairwise AUC (plus exact Shapley values over the 4 stages).

Everything lives in `~/Desktop/Claude/magisterska-program-2` (ROOT). Python 3.12 venv in `.venv`
(`.venv/bin/python`). Never touch `~/Desktop/Claude/magisterska-program` (another project).
All model caches are inside ROOT (`smokestage/config.py` sets HF_HOME, TORCH_HOME, YOLO_CONFIG_DIR, MPLCONFIGDIR);
**every script/module must `from smokestage import config` before importing torch/ultralytics/matplotlib.**
Code in English, comments sparse; all user-facing text (web app, figure titles in the web app) in Ukrainian.
Device: `config.device()` → `torch.device("mps")` if available else cpu. Apple MPS notes: Conv3d works but slow,
`adaptive_avg_pool3d` only for output (1,1,1); train in fp32.
DO NOT import PyAV (`av`) — it clashes with OpenCV on macOS (objc duplicate classes → hang). Decode with OpenCV.

## 0. Data (already prepared — do not re-run unless asked)

* `data/clips.csv` — one row per clip. Columns: `clip_id, path (relative to ROOT), dataset (kinetics|hmdb51),
  label (one of config.CLASSES, or "other" for HMDB classes outside them), kinetics_class, hmdb_class, youtube_id,
  source, in_k400_train (0/1), split (train|val|test|unused|hmdb_test), fps, n_frames, duration, width, height`.
  Kinetics: 9 classes × (500 train, 60 val, ~120 test). val/test contain only YouTube ids NOT in Kinetics-400
  train (no leakage from K400-pretrained weights) and are split by YouTube id. `unused` rows are ignored.
  HMDB51 external test: split `hmdb_test`, `hmdb_class` in {smoke, drink, eat, chew, talk, laugh, smile, kiss},
  label smoking/drinking/eating for smoke/drink/eat, else `other`.
* Classes (`config.CLASSES`, this order everywhere, index = logit column):
  `smoking, drinking, eating, phone, inhaler, yawning, brushing_teeth, blowing_nose, lollipop`.
  Ukrainian names in `config.CLASS_UA`. Stages: `config.STAGES = [rest, raise, hold, lower, exhale]`
  (int codes 0..4), Ukrainian in `config.STAGE_UA`.
* Videos: `data/videos/kinetics/<kinetics_class_with_underscores>/<clip_id>.mp4`, HMDB in
  `data/raw/hmdb51/hmdb51_org/<class>/<clip_id>.avi`. Mostly 10 s (≥ 5 s), fps ≥ 12, often 360p.
* EatSense (stage ground truth for eating/drinking): poses+labels unzipped in `data/eatsense_x/True2D/*.csv`
  (HigherHRNet 2D, pixel coords) and `data/eatsense_x/True3D/<video>.csv` (columns `Action, Imgs, head_x, ...,
  Left-Wrist_z`; per-frame `Action` label, 15 fps; 135 videos). Five RGB videos (deepfaked faces) with the same
  labels: `data/raw/eatsense/videos/<video>_deepfaked.mp4` (video ids 20210620_150313, 20210804_145925,
  20210923_161107, 20210923_163801, 20211029_144948). Label → stage: `move hand towards mouth`→raise,
  `eat it`/`drink`→hold, `move hand away from mouth`→lower, everything else→rest. EatSense is academic-use only:
  never copy its frames into the web app or release.
* Cigarette detector data: `data/cigdet_x/CigDet_dataset/{train,test}/*.jpg|.txt` (YOLO format, 1 class
  cigarette; 446 train / 111 test labelled images, 250×250). `data/smoker_x/Smoker Detection/{Training,Validation,
  Testing}/` — smoking / not-smoking images without boxes (CC BY 4.0); its not-smoking images (drinking, inhaler,
  phone, coughing) serve as hard negatives. CigDet was built from the smoking images of Smoker Detection → never
  evaluate on Smoker Detection *smoking* images after training on CigDet.
* Models (offline files): `models_cache/mediapipe/{pose_landmarker_full,hand_landmarker,face_landmarker}.task`,
  `models_cache/ultralytics/yolo11n.pt`, `yolo11n-pose.pt`, `models_cache/torch/hub/checkpoints/
  resnet50-11ad3fa6.pth` (torchvision ResNet50_Weights.IMAGENET1K_V2), `.../r2plus1d_18-91a641e6.pth`
  (torchvision R2Plus1D_18_Weights.KINETICS400_V1).

## 1. Pose cache (DONE by `scripts/extract_pose.py`, module `smokestage/pose.py`)

`data/cache/pose/<dataset>/<clip_id>.npz`, 10 frames/s over the whole clip; load with `pose.load_pose(path)` →
`PoseSeq(times[T], pose[T,33,5] (x,y in 0..1, z, visibility, presence), face[T,12,3] (FACE_POINTS),
blend[T,52] (+blend_names), hands[T,2,21,3] (slot 0 left, 1 right), width, height, src_fps, sample_fps,
n_src_frames)`; NaN where not detected. `pose.pose_path(clip_id, dataset)`, `pose.read_frames(path, sample_fps,
max_side)` (OpenCV decode, returns RGB frames, times, meta). Pose frames were resized so the longer side ≤ 640:
coordinates are normalised, so multiply by the ORIGINAL video size when cropping from full-resolution frames.
Shared geometry (pixels in the PoseSeq frame): `smokestage/geometry.py` — `mouth_center(seq)`, `head_width(seq)`,
`hand_points(seq, side)`, `hand_mouth_distance(seq)` → (dist[T,2], closest[T,2,2]), `roi_box(mouth_xy, hand_xy,
head_w, width, height)`.

## 2. Signals and stages — module A (`smokestage/signals.py`, `smokestage/stages.py`)

```python
@dataclass
class Signals:
    times: np.ndarray        # [T] s
    d: np.ndarray            # [T] hand–mouth distance / head width (min over hands), smoothed, NaN = unknown
    d_side: np.ndarray       # [T, 2] per hand (left, right), same units
    side: np.ndarray         # [T] int8 0/1 active (closest) hand, -1 unknown
    v: np.ndarray            # [T] dd/dt (head widths per second)
    mouth: np.ndarray        # [T, 2] px (PoseSeq frame)
    hand: np.ndarray         # [T, 2] px, closest point of the active hand
    head_w: float            # px
    hand_ear: np.ndarray     # [T] active hand to nearest ear / head width (phone)
    hand_above: np.ndarray   # [T] (mouth_y - hand_y) / head width, >0 = hand above mouth
    head_pitch: np.ndarray   # [T] (ear_mid_y - nose_y) / head width, larger = head tilted back
    jaw_open, mouth_funnel, mouth_pucker, cheek_puff, lip_gap: np.ndarray  # [T] (blendshapes; lip gap / head w)
    face_ok, pose_ok: np.ndarray  # [T] bool
    width: int; height: int   # PoseSeq frame size
def compute_signals(seq: PoseSeq) -> Signals
def signals_from_xy(times, d, ...) -> Signals   # helper used for EatSense official poses (wrist–head signal)

@dataclass
class StageParams: near_thr, merge_gap, min_hold, max_raise, max_lower, speed_frac, min_raise_amp,
                   exhale_max, max_gap_interp ...   # all in seconds / head widths; JSON-serialisable
DEFAULT_PARAMS: StageParams           # loaded from outputs/results/stages/stage_params.json if it exists

@dataclass
class StageResult:
    times: np.ndarray        # [T]
    labels: np.ndarray       # [T] int8 codes of config.STAGES
    cycles: list[dict]       # each: {"raise": (t0,t1)|None, "hold": (t1,t2), "lower": (t2,t3)|None,
                             #        "exhale": (t3,t4)|None, "min_d": float, "side": int}
def segment(sig: Signals, params: StageParams = DEFAULT_PARAMS) -> StageResult
def stage_mask(res: StageResult, query_times: np.ndarray, stage: str) -> np.ndarray[bool]
    # True where query time falls inside any interval of that stage (nearest-neighbour on res.times)
def main_window(res: StageResult, duration: float, length: float = 6.4) -> tuple[float, float]
    # window of `length` s centred on the main cycle (longest hold), clipped to [0, duration]; clip centre if none
def analyze_pose(seq: PoseSeq, params=DEFAULT_PARAMS) -> tuple[Signals, StageResult]
```
Algorithm (transparent, no training): interpolate gaps ≤ max_gap_interp, smooth (median 3 + Savitzky–Golay),
hold = runs with d < near_thr (merge gaps < merge_gap, drop < min_hold); raise = from the last local maximum of d
before the hold (≤ max_raise) where speed first exceeds speed_frac·peak, until hold start (None if amplitude <
min_raise_amp or truncated by clip start); lower = symmetric after the hold; exhale = after lower until next raise
or exhale_max s or clip end. Label priority hold > raise/lower > exhale > rest.
Validation script `scripts/validate_stages.py`: (1) EatSense official 2D poses, wrist–head distance normalised by
shoulder width, video-wise split (tune ≈100 videos, test ≈35) — frame accuracy, per-stage F1, boundary error;
(2) full pipeline (MediaPipe on the 5 RGB videos, our mouth–hand signal) — tune `near_thr` etc. leave-one-video-out.
Writes `outputs/results/stages/stage_params.json` (final params for our signal), `stages_eatsense.json`,
`stages_eatsense.md` (tables). Also `scripts/stage_stats.py`: per-class durations of raise/hold/lower/exhale,
cycles per clip on Kinetics train+val (median, IQR, bootstrap CI) vs literature
(puff hold ≈ 1.9 s ± 0.8 Blank 2009; raise/lower ≈ 0.8 s Odhiambo 2020; drinking hold 1.71 s Alt Murphy 2006).

## 3. Objects — module B (`smokestage/detect.py`, scripts)

* `scripts/train_detector.py`: fine-tune YOLO11n (from `models_cache/ultralytics/yolo11n.pt`) on CigDet (one
  class "cigarette"), with Smoker Detection not-smoking Training images added as background images (no boxes).
  Validation = 15 % of CigDet train; report on CigDet test (precision, recall, mAP50, mAP50-95) and false-positive
  rate on Smoker Detection not-smoking **Testing** images; curves to `outputs/results/detector/`.
  Weights → `models_cache/detector/cigarette_yolo11n.pt`. imgsz 320–416, device mps (fallback cpu).
* `ObjectDetector` (`detect.py`): loads COCO YOLO11n + cigarette model; `scores(crops: list[np.ndarray RGB]) ->
  list[dict]` with keys `cigarette, vessel (cup|wine glass|bottle), phone (cell phone), utensil (fork|knife|spoon),
  food (bowl, banana..cake ids 45–55), toothbrush` = max confidence (0 if none).
* `scripts/extract_objects.py`: per clip, frames at the middle of up to 4 holds (if no hold: 3 evenly spaced
  frames) decoded at ORIGINAL resolution; ROI via `geometry.roi_box` (convert pose px → original px);
  output `data/cache/objects/<dataset>/<clip_id>.json`: `{"hold": {key: max}, "any": {key: max},
  "frames": [{"t": s, "box": [x0,y0,x1,y1], "scores": {...}}]}`.

## 4. Frame features + temporal network — module C

* `scripts/extract_frame_features.py`: 5 frames/s over the whole clip; per frame ResNet-50 (ImageNet V2,
  `fc` removed, 2048-d, eval, MPS) on (a) the full frame (resize short side 256, centre crop 224) and (b) the
  hand+mouth ROI crop (pose interpolated to the frame time; `roi_box`; if unknown → central square of the upper
  half), resized 224. ImageNet normalisation. Output `data/cache/frames/<dataset>/<clip_id>.npz`:
  `times[T] f32, glob[T,2048] f16, roi[T,2048] f16, roi_box[T,4] f32 (original px)`. Also save
  `data/cache/frames/neutral.npz` with the features of a mid-grey image (used by the "neutral" mask).
* `smokestage/models/temporal.py`: `FrameTransformer` — Linear(4096→256) + learned/sinusoidal time encoding
  (from `times`) → 2-layer TransformerEncoder (d=256, 4 heads, dropout 0.1) with key-padding mask → masked mean
  → Linear(256→9). Augment: random temporal crop (≥ 60 %), random frame drop 10 %.
* `scripts/train_temporal.py --seed k`: AdamW, cosine LR, ~40 epochs, select epoch by val macro-F1;
  history CSV, checkpoint, predictions (see §7).

## 5. Skeleton network and 3D CNN — module D

* `smokestage/models/stgcn.py`: ST-GCN (Yan et al. 2018, pure PyTorch re-implementation, BSD-2 original) on
  MediaPipe joints 0–22 (face 0–10, shoulders, elbows, wrists, hand points) + 1 virtual joint = mouth centre
  (geometry.mouth_center) → 24 joints; channels (x, y, visibility) with x,y centred on the mouth and divided by
  head width; missing → 0 and visibility 0. Fixed T = 100 (pad/crop; 10 fps). Graph = MediaPipe pose topology
  restricted to these joints + mouth linked to 9, 10, 0. Train from scratch (no Kinetics leakage).
  `scripts/train_stgcn.py --seed k` (≈40 epochs, AdamW, augment: random scale/shift/rotation ±10°, horizontal
  mirror with joint swap, temporal crop).
* `smokestage/models/r2plus1d.py`: torchvision `r2plus1d_18` with Kinetics-400 weights, new head (9 classes),
  stem+layer1+layer2 frozen. Input: 16 frames uniformly over the window `stages.main_window(res, duration, 6.4)`,
  resize short side 128, crop 112 (random in train, centre in eval), K400 mean/std.
  `scripts/cache_r3d.py` → `data/cache/r3d/<dataset>/<clip_id>.npz` (`frames[16,128,128,3] uint8` centre
  square after short-side resize, `times[16]`). `scripts/train_r2plus1d.py --seed 0` (≈6 epochs, SGD/AdamW,
  batch 8; ~0.28 s per clip per step on this Mac → ≈25 min per epoch).

## 6. Stage features, tabular model, fusion, significance, reports — module E

* `smokestage/features.py`: `clip_features(sig: Signals, res: StageResult, objects: dict|None) -> dict` and
  `FEATURE_GROUPS: dict[str, str]` feature → group in {raise, hold, lower, exhale, rhythm}; plus `QUALITY_COLS`
  (valid_frac, face_frac, pose_frac, head_w_rel) that are NOT model inputs (used only for reliability).
  raise: raise_dur, raise_speed, raise_amp; hold: hold_dur_med, hold_dur_max, hold_min_d, hold_d_std, hold_jaw,
  hold_pucker, hold_funnel, hold_hand_ear, hold_hand_above, hold_pitch, obj_cigarette, obj_vessel, obj_phone,
  obj_utensil, obj_food, obj_toothbrush (objects seen DURING holds); lower: lower_dur, lower_speed, lower_amp;
  exhale: exh_funnel, exh_pucker, exh_jaw, exh_lip_gap, exh_pitch_delta, exh_dur; rhythm: n_cycles,
  cycles_per_10s, interval_med, near_frac, hold_total. NaN when a stage is absent (HistGradientBoosting handles NaN).
* `scripts/build_features.py` → `data/cache/features.csv` (clip_id + features + quality cols).
* `scripts/train_stage_model.py --seed k`: `HistGradientBoostingClassifier` (early stopping on loss, curves from
  `train_score_`/`validation_score_`), model = `smokestage/stage_model.py: StageFeatureModel`.
* `scripts/train_fusion.py`: multinomial logistic regression on the concatenated per-model log-softmax outputs
  of the VAL split (seed-averaged), evaluated on test/hmdb. Also reliability thresholds chosen on VAL only:
  `outputs/results/fusion/reliability.json` with levels висока / середня / знижена from fused max-probability,
  model agreement and pose quality.
* `smokestage/significance.py` + `scripts/significance.py` (see §8).
* `scripts/evaluate.py` / `scripts/make_report.py`: accuracy, macro-F1 (bootstrap 95 % CI, 2000 resamples),
  per-class P/R/F1, confusion matrices (PNG, Ukrainian labels), training curves (PNG), pairwise AUC table
  smoking-vs-X, HMDB external test (3-way smoke/drink/eat restricted to those logits + smoking false-alarm rate on
  other HMDB classes at a threshold chosen on val), summary `outputs/results/summary.md` + `summary.json`.

## 7. Common model interface (used by significance and the web app)

`smokestage/models/__init__.py`:
```python
MODEL_NAMES = ["stage", "frames", "stgcn", "r2plus1d"]
def get_model(name: str, seed: int = 0, device=None) -> "ClipModel"
class ClipModel(Protocol):
    name: str
    def load_inputs(self, clip: dict) -> dict          # clip = row of clips.csv (or {"clip_id","dataset","path",
                                                         # "duration"} for an uploaded video after caches exist)
                                                         # returns {"x": ..., "times": np.ndarray[T_in]} (sequence
                                                         # models) — "stage" model returns {"x": feature row}
    def predict_logits(self, inputs: list[dict]) -> np.ndarray   # [N, 9] in config.CLASSES order
    def mask(self, inputs: dict, step_mask: np.ndarray, strategy: str) -> dict
        # hide the time steps where step_mask is True; strategy in {"freeze", "neutral", "drop"}:
        # freeze = repeat the last unmasked step before the gap (or first after), neutral = model-specific
        # "nothing visible" (grey-image features / zero joints with visibility 0 / mean-grey frames),
        # drop = remove the steps (sequence shortens; fixed-length models resample the rest to the same length)
```
Checkpoints: `outputs/checkpoints/<name>/seed<k>.pt` (or `.joblib` for the stage model).
Training history: `outputs/results/<name>/history_seed<k>.csv` (epoch, train_loss, val_loss, train_acc, val_acc,
val_macro_f1). Predictions: `outputs/results/predictions/<name>_seed<k>.csv` with columns `clip_id, dataset, split,
label, logit_<class>` for the 9 classes, rows for splits val, test, hmdb_test.

## 8. Significance analysis (the novelty) — `smokestage/significance.py`

For each sequence model (frames, stgcn, r2plus1d) and seed, on TEST clips (Kinetics) whose StageResult has ≥ 1
hold: logits with every stage s ∈ {raise, hold, lower, exhale} hidden (step mask = `stages.stage_mask(res,
inputs["times"], s)`), for strategies freeze / neutral / drop; control = a random window of the same total
length placed in `rest` steps (seeded). Pair score for (smoking, X): margin = logit_smoking − logit_X;
ΔAUC(X, s) = AUC(full) − AUC(stage s hidden) over smoking-vs-X test clips; paired bootstrap 95 % CI (2000).
Exact Shapley values over the 4 stages (16 coalitions, strategy freeze) per clip on each pair margin → mean ± CI.
Stage model: grouped permutation importance per pair (group = stage), 50 repeats + bootstrap CI.
Feature level: permutation importance of single features (durations, n_cycles, …) per pair.
Ranking stability across strategies: Kendall τ. Outputs in `outputs/results/significance/`:
`delta_auc.csv` (model, seed, pair, stage, strategy, auc_full, auc_masked, delta, ci_low, ci_high, n_pos, n_neg),
`shapley.csv`, `stage_model_importance.csv`, `feature_importance.csv`, `stability.csv`, `summary.json`
({pair: {"key_stage", "key_feature", "delta", "ci"}}), `significance.md` (Ukrainian table).

## 9. Inference for one uploaded video + web app — module F

`smokestage/infer.py`: `Analyzer(seeds=(0,), device=None)`; `.analyze(video_path, work_dir) -> dict`:
```json
{"ok": true, "error": null,
 "verdict": {"is_smoking": true, "class": "smoking", "class_ua": "куріння",
             "sentence": "На відео — куріння.",          // or "Не куріння: людина п'є з чашки."
             "reliability": "висока", "reliability_reason": "...", "probs": {"smoking": 0.91, ...}},
 "video": {"duration": 10.0, "fps": 30.0, "width": 640, "height": 360},
 "quality": {"pose_frac": 0.98, "face_frac": 0.8, "valid_frac": 0.9},
 "timeline": {"times": [...], "d": [...], "labels": [...]},        // 10 fps, for the SVG chart
 "cycles": [{"raise": [t0,t1], "hold": [t1,t2], "lower": [t2,t3], "exhale": [t3,t4]}],
 "stage_contrib": {"raise": 0.05, "hold": 0.41, "lower": 0.08, "exhale": 0.22},  // Shapley, smoking margin
 "key_stage": "hold", "explanation": ["Рука трималась біля рота 1,9 с ...", "..."],
 "features": {"hold_dur_med": 1.9, "n_cycles": 1, "obj_cigarette": 0.83, ...},
 "keyframes": [{"stage": "hold", "t": 3.1, "file": "kf_hold.jpg"}],
 "models": {"stage": {...probs}, "frames": {...}, "stgcn": {...}, "r2plus1d": {...}}}
```
Flask app `webapp/app.py` (`python -m webapp.app --port 5002`), design D «Професійний сервіс»: deep indigo top
bar and primary buttons, light-grey page background, white cards with 1 px borders, strictly flat colours, NO
gradients, semantic flat badges (red = куріння, green = не куріння, amber = знижена надійність), reliability scale
with three notches, system font stack, footer «Магістерська робота · 2026», fully offline (no CDN, no web fonts).
Pages: «Аналіз відео» (upload + examples), result (one-sentence conclusion FIRST, reliability level — never the
words «не впевнений»/«не знаю» — stage timeline SVG with coloured stage bands, key frames per stage, «Що вплинуло
на рішення» in plain Ukrainian with numbers, per-class probabilities), «Експерименти» (tables/figures from
outputs/results), «Про метод» (6-step scheme, novelty text, datasets & networks with licences).

## 10. Changes after the code review (15.10.2026)

* Data: overlapping K600/K700 copies of one YouTube segment are de-duplicated (`prepare_data.py`); all bootstrap CIs
  resample YouTube videos (cluster bootstrap; an HMDB clip is its own cluster); fusion CV uses StratifiedGroupKFold.
* Geometry: one hand ↔ body-side association (`geometry.associated_hands`; a hidden pose wrist costs 1 head width;
  a hand far from both visible wrists is dropped); face-mesh mouth/blendshapes are used only when the face matches the
  body (`geometry.face_matches`); head width = clip median of max(ear-to-ear, 1.90 × eye-to-mouth) (yaw-robust;
  1.90 = median ratio on frontal frames of Kinetics train). Stage params re-tuned on EatSense: near_thr 1.0,
  min_raise_amp 0.4 (LOVO pooled mean F1 0.626).
* Features: hold_total and near_frac belong to the hold group; rhythm = n_cycles, cycles_per_10s, interval_med;
  raise/lower speed and amplitude are measured on the moving hand's own distance.
* Significance: stage masks and controls only on valid steps (ST-GCN steps < n_valid); vs_control only on clips whose
  control lies wholly in rest (≥ 10 per class, else NaN and no control criterion); logits cache fingerprinted;
  stage model: 5 players (4 stages + rhythm), exact Shapley over 32 coalitions, permutation primary; seed means from
  one joint bootstrap. ST-GCN "drop" shortens the sequence and zero-pads (matches its pad/crop training input).
* Inference: model inputs are built from a 10-s window around the main gesture (`stages.main_window`); decoded
  duration capped at 60 s; frames decoded with the longer side ≤ 1280 px (same in training); YOLO square letterbox;
  per-model seeds follow the fitted fusion (`Fusion.seeds_by_model`); the frames checkpoint stores its neutral vector.
