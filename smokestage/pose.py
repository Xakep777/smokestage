"""Per-frame body, face and hand keypoints with MediaPipe Tasks (CPU).

One clip -> one ``.npz`` file (see :func:`save_pose`), keys:
    times       float32 [T]          seconds of each sampled frame
    pose        float32 [T, 33, 5]   x, y (0..1 of image width/height), z, visibility, presence; NaN if no person
    face        float32 [T, 12, 3]   selected face-mesh points (FACE_POINTS order), x, y in 0..1; NaN if no face
    blend       float32 [T, 52]      face blendshape scores (names in ``blend_names``); NaN if no face
    hands       float32 [T, 2, 21, 3] hand landmarks, slot 0 = left hand, 1 = right hand (as seen by the person);
                                      NaN when that hand is not found
    blend_names str [52]
    width, height, src_fps, sample_fps, n_src_frames  scalars
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from . import config

MP_DIR = config.MODELS / "mediapipe"

# MediaPipe Pose landmark indices used by the method
NOSE, L_EYE_OUT, R_EYE_OUT, L_EAR, R_EAR, MOUTH_L, MOUTH_R = 0, 3, 6, 7, 8, 9, 10
L_SHOULDER, R_SHOULDER, L_ELBOW, R_ELBOW, L_WRIST, R_WRIST = 11, 12, 13, 14, 15, 16
L_PINKY, R_PINKY, L_INDEX, R_INDEX, L_THUMB, R_THUMB = 17, 18, 19, 20, 21, 22
HAND_POINTS = {0: [L_WRIST, L_PINKY, L_INDEX, L_THUMB], 1: [R_WRIST, R_PINKY, R_INDEX, R_THUMB]}

# Face-mesh points kept (index into the 478-point mesh) -> name
FACE_POINTS = {
    13: "upper_lip_inner", 14: "lower_lip_inner", 61: "mouth_corner_left", 291: "mouth_corner_right",
    0: "upper_lip_outer", 17: "lower_lip_outer", 1: "nose_tip", 152: "chin",
    33: "eye_outer_right_img", 263: "eye_outer_left_img", 234: "face_edge_right_img", 454: "face_edge_left_img",
}
FACE_IDX = list(FACE_POINTS)
N_BLEND = 52


@dataclass
class PoseSeq:
    times: np.ndarray
    pose: np.ndarray
    face: np.ndarray
    blend: np.ndarray
    hands: np.ndarray
    blend_names: list
    width: int
    height: int
    src_fps: float
    sample_fps: float
    n_src_frames: int

    @property
    def T(self) -> int:
        return len(self.times)


def sample_frame_indices(n_frames: int, src_fps: float, sample_fps: float) -> np.ndarray:
    """Indices of source frames nearest to t = 0, 1/sample_fps, 2/sample_fps, ..."""
    if n_frames <= 0 or src_fps <= 0:
        return np.zeros(0, dtype=int)
    duration = n_frames / src_fps
    t = np.arange(0.0, duration, 1.0 / sample_fps)
    idx = np.clip(np.round(t * src_fps).astype(int), 0, n_frames - 1)
    return np.unique(idx)


def read_frames(path: str | Path, sample_fps: float = 10.0, max_side: int = 640):
    """Decode a video with OpenCV and return (frames RGB uint8 list, times seconds, meta dict)."""
    cap = cv2.VideoCapture(str(path))
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if src_fps <= 0:
        src_fps = 25.0
    wanted = set(sample_frame_indices(n, src_fps, sample_fps).tolist()) if n > 0 else None
    frames, times = [], []
    i = 0
    last_t = -1.0
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        t = i / src_fps
        take = (i in wanted) if wanted is not None else (t - last_t >= 1.0 / sample_fps - 1e-6)
        if take:
            h, w = fr.shape[:2]
            s = max_side / max(h, w)
            if s < 1.0:
                fr = cv2.resize(fr, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
            frames.append(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
            times.append(t)
            last_t = t
        i += 1
    cap.release()
    h, w = (frames[0].shape[:2] if frames else (0, 0))
    meta = {"src_fps": float(src_fps), "n_src_frames": int(i), "width": int(w), "height": int(h)}
    return frames, np.asarray(times, dtype=np.float32), meta


class PoseExtractor:
    """Wraps the three MediaPipe landmarkers. Create one per process; call :meth:`run` per clip."""

    def __init__(self, use_hands: bool = True):
        import mediapipe as mp  # noqa: F401  (imported lazily: heavy)
        from mediapipe.tasks.python import BaseOptions, vision

        self._mp = mp
        self._vision = vision
        self._base = BaseOptions
        self.use_hands = use_hands

    def _make(self):
        v, B = self._vision, self._base
        pose = v.PoseLandmarker.create_from_options(v.PoseLandmarkerOptions(
            base_options=B(model_asset_path=str(MP_DIR / "pose_landmarker_full.task")),
            running_mode=v.RunningMode.VIDEO, num_poses=1))
        face = v.FaceLandmarker.create_from_options(v.FaceLandmarkerOptions(
            base_options=B(model_asset_path=str(MP_DIR / "face_landmarker.task")),
            running_mode=v.RunningMode.VIDEO, num_faces=1, output_face_blendshapes=True))
        hand = None
        if self.use_hands:
            hand = v.HandLandmarker.create_from_options(v.HandLandmarkerOptions(
                base_options=B(model_asset_path=str(MP_DIR / "hand_landmarker.task")),
                running_mode=v.RunningMode.VIDEO, num_hands=2))
        return pose, face, hand

    def run(self, frames: list, times: np.ndarray, meta: dict, sample_fps: float) -> PoseSeq:
        T = len(frames)
        pose_a = np.full((T, 33, 5), np.nan, np.float32)
        face_a = np.full((T, len(FACE_IDX), 3), np.nan, np.float32)
        blend_a = np.full((T, N_BLEND), np.nan, np.float32)
        hands_a = np.full((T, 2, 21, 3), np.nan, np.float32)
        names: list = []
        pose, face, hand = self._make()
        try:
            last_ms = -1
            for k, (fr, t) in enumerate(zip(frames, times)):
                ms = max(int(round(float(t) * 1000)), last_ms + 1)
                last_ms = ms
                im = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=np.ascontiguousarray(fr))
                rp = pose.detect_for_video(im, ms)
                if rp.pose_landmarks:
                    pose_a[k] = [[p.x, p.y, p.z, p.visibility or 0.0, p.presence or 0.0]
                                 for p in rp.pose_landmarks[0]]
                rf = face.detect_for_video(im, ms)
                if rf.face_landmarks:
                    lm = rf.face_landmarks[0]
                    face_a[k] = [[lm[i].x, lm[i].y, lm[i].z] for i in FACE_IDX]
                    if rf.face_blendshapes:
                        cats = rf.face_blendshapes[0]
                        if not names:
                            names = [c.category_name for c in cats]
                        blend_a[k, :len(cats)] = [c.score for c in cats]
                if hand is not None:
                    rh = hand.detect_for_video(im, ms)
                    for lms, hd in zip(rh.hand_landmarks, rh.handedness):
                        # MediaPipe reports handedness for a mirrored (selfie) image: "Left" label = person's right
                        slot = 1 if hd[0].category_name == "Left" else 0
                        if np.isnan(hands_a[k, slot, 0, 0]):
                            hands_a[k, slot] = [[p.x, p.y, p.z] for p in lms]
        finally:
            pose.close()
            face.close()
            if hand is not None:
                hand.close()
        return PoseSeq(times=times.astype(np.float32), pose=pose_a, face=face_a, blend=blend_a, hands=hands_a,
                       blend_names=names or [""] * N_BLEND, width=meta["width"], height=meta["height"],
                       src_fps=meta["src_fps"], sample_fps=float(sample_fps), n_src_frames=meta["n_src_frames"])


def save_pose(seq: PoseSeq, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, times=seq.times, pose=seq.pose, face=seq.face, blend=seq.blend, hands=seq.hands,
                        blend_names=np.array(seq.blend_names), width=seq.width, height=seq.height,
                        src_fps=seq.src_fps, sample_fps=seq.sample_fps, n_src_frames=seq.n_src_frames)
    tmp.replace(path)


def load_pose(path: str | Path) -> PoseSeq:
    z = np.load(path, allow_pickle=False)
    return PoseSeq(times=z["times"], pose=z["pose"], face=z["face"], blend=z["blend"], hands=z["hands"],
                   blend_names=[str(s) for s in z["blend_names"]], width=int(z["width"]), height=int(z["height"]),
                   src_fps=float(z["src_fps"]), sample_fps=float(z["sample_fps"]),
                   n_src_frames=int(z["n_src_frames"]))


def pose_path(clip_id: str, dataset: str) -> Path:
    return config.CACHE / "pose" / dataset / f"{clip_id}.npz"


def extract_clip(extractor: PoseExtractor, video: str | Path, sample_fps: float = 10.0) -> PoseSeq:
    frames, times, meta = read_frames(video, sample_fps=sample_fps)
    return extractor.run(frames, times, meta, sample_fps)
