#!/bin/bash
# Downloads every public dataset and pretrained model used by the method.
# Re-running is safe: finished files are skipped, partial files are resumed (curl -C -).
# HMDB51 (per-class folders on the Hugging Face hub) is fetched separately by scripts/download_hmdb51.py.
cd "$(dirname "$0")/.."
set -u
RAW=data/raw
MODELS=models_cache
mkdir -p outputs/logs

LIST=$(mktemp)

add() {  # add <url> <destination path>
  echo "$1 $2" >> "$LIST"
}

# --- Kinetics annotations (CVDF mirror, CC BY 4.0 annotations) ---
K=https://s3.amazonaws.com/kinetics
for s in train val test; do add "$K/400/annotations/$s.csv" "$RAW/kinetics/annotations/k400_$s.csv"; done
for s in train val; do
  add "$K/600/annotations/$s.csv" "$RAW/kinetics/annotations/k600_$s.csv"
  add "$K/600/annotations/$s.txt" "$RAW/kinetics/annotations/k600_$s.txt"
done
for s in train val test; do add "$K/700_2020/annotations/$s.csv" "$RAW/kinetics/annotations/k700_$s.csv"; done

# --- Kinetics videos: one tar per class (K700-2020 index = 1-based alphabetical class order) ---
# class name | K700-2020 index
CLASSES="smoking:559
sipping cup:541
drinking shots:170
eating burger:180
eating chips:183
talking on cell phone:609
using inhaler:657
yawning:698
brushing teeth:062
blowing nose:043
sucking lolly:589"
while IFS=: read -r name idx; do
  safe=${name// /_}
  enc=${name// /%20}
  for s in train val; do
    add "$K/700_2020/$s/k700_${s}_${idx}.tar.gz" "$RAW/kinetics/tars/k700_${s}_${safe}.tar.gz"
    add "$K/600/$s/$enc.tar.gz" "$RAW/kinetics/tars/k600_${s}_${safe}.tar.gz"
  done
done <<< "$CLASSES"

# --- EatSense: per-frame stage labels for eating/drinking (academic use only) ---
DS=https://datashare.ed.ac.uk/server/api/core/bitstreams
add "$DS/1e531a36-0b59-4e8d-b223-994c8a8a25b3/content" "$RAW/eatsense/True2D3D.zip"
add "$DS/2d17843e-4662-4ab1-82a1-e6dd434cad92/content" "$RAW/eatsense/README.txt"
add "$DS/d43e64af-5c7e-482e-8b4e-68746f519237/content" "$RAW/eatsense/videos/20210804_145925_deepfaked.mp4"
add "$DS/a3fc4c49-ff36-4c25-8b1e-e5a0114e3253/content" "$RAW/eatsense/videos/20210923_163801_deepfaked.mp4"
add "$DS/7fdbad71-014f-4813-8684-d1fc67c53656/content" "$RAW/eatsense/videos/20210620_150313_deepfaked.mp4"
add "$DS/62b69903-fe11-41c8-9299-70340d6622af/content" "$RAW/eatsense/videos/20210923_161107_deepfaked.mp4"
add "$DS/f163701b-d281-43f8-af37-3c7c77eb608c/content" "$RAW/eatsense/videos/20211029_144948_deepfaked.mp4"

# --- Cigarette images for the YOLO detector (Mendeley Data, CC BY 4.0) ---
MD=https://data.mendeley.com/public-files/datasets
add "$MD/6hyrr8typ7/files/24e3327e-155e-4565-ab44-8b45dc6445ee/file_downloaded" "$RAW/cigdet/CigDet_dataset.zip"
add "$MD/j45dj8bgfc/files/c386d8e9-2b49-4ade-ae3b-fb2f63815eaf/file_downloaded" "$RAW/smoker_detection/Smoker_Detection.rar"

# --- Pretrained models ---
MP=https://storage.googleapis.com/mediapipe-models
add "$MP/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task" "$MODELS/mediapipe/pose_landmarker_full.task"
add "$MP/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task" "$MODELS/mediapipe/hand_landmarker.task"
add "$MP/face_landmarker/face_landmarker/float16/1/face_landmarker.task" "$MODELS/mediapipe/face_landmarker.task"
UA=https://github.com/ultralytics/assets/releases/download/v8.3.0
add "$UA/yolo11n.pt" "$MODELS/ultralytics/yolo11n.pt"
add "$UA/yolo11n-pose.pt" "$MODELS/ultralytics/yolo11n-pose.pt"
add "https://download.pytorch.org/models/resnet50-11ad3fa6.pth" "$MODELS/torch/hub/checkpoints/resnet50-11ad3fa6.pth"
add "https://download.pytorch.org/models/r2plus1d_18-91a641e6.pth" "$MODELS/torch/hub/checkpoints/r2plus1d_18-91a641e6.pth"

fetch() {  # fetch "<url> <dest>"
  url=${1%% *}; dest=${1#* }
  mkdir -p "$(dirname "$dest")"
  if [ -f "$dest.done" ]; then echo "SKIP $dest"; return 0; fi
  for attempt in 1 2 3 4 5; do
    if curl -fsSL -A "Mozilla/5.0" --retry 5 --retry-delay 5 -C - -o "$dest" "$url"; then
      touch "$dest.done"; echo "OK   $dest ($(du -h "$dest" | cut -f1))"; return 0
    fi
    echo "RETRY $attempt $dest"; sleep 10
  done
  echo "FAIL $dest"; return 1
}
export -f fetch

echo "START $(date)  files: $(wc -l < "$LIST")"
tr '\n' '\0' < "$LIST" | xargs -0 -P 4 -I{} bash -c 'fetch "$@"' _ {}
echo "END $(date)"
missing=0
while read -r url dest; do [ -f "$dest.done" ] || { echo "MISSING $dest"; missing=$((missing+1)); }; done < "$LIST"
echo "MISSING_TOTAL $missing"
rm -f "$LIST"
