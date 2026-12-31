#!/usr/bin/env bash
# End-to-end 7-GPU Trilingual v0.2 (~400h Ultra-Diverse ZH/JA/EN) Pipeline for Irodori-TTS v5 Small
# Runs on GPUs 1,2,3,4,5,6,7 — leaves live GPU 0 (best Aratako/Irodori-TTS-v5-Small RF + Whisper) 100% untouched!
set -euo pipefail

REPO="/root/deps/Irodori-TTS"
PY="/root/irodori-venv/bin/python"
TORCHRUN="/root/irodori-venv/bin/torchrun"
WORK="/root/irodori_work/trilingual_v2"
SHARED_RAW="/root/irodori_work/trilingual/raw"
V5_BASE="/root/irodori_work/checkpoints/v5-Small/model.safetensors"

export HF_HUB_DISABLE_XET=1
export IRODORI_AUTOTUNE=off
export TOKENIZERS_PARALLELISM=false
unset WORLD_SIZE RANK LOCAL_RANK MASTER_ADDR MASTER_PORT || true

cd "$REPO"
mkdir -p "$WORK"

pick_best_ckpt() {
  local dir="$1"
  "$PY" - "$dir" <<'PY'
import re, sys
from pathlib import Path
d = Path(sys.argv[1])
bests = []
for p in d.glob("checkpoint_best_val_loss_*.pt"):
    m = re.search(r"checkpoint_best_val_loss_(\d+)_(-?\d+(?:\.\d+)?)\.pt$", p.name)
    if m:
        bests.append((float(m.group(2)), -int(m.group(1)), str(p)))
if bests:
    bests.sort()
    print(bests[0][2])
else:
    finals = sorted(d.glob("checkpoint_*.pt"), key=lambda x: x.stat().st_mtime, reverse=True)
    print(str(finals[0]))
PY
}

echo "============================================================"
echo "[1/4] Building ~400h Ultra-Diverse Trilingual v0.2 Manifest + 7-GPU DACVAE Latents ($(date))"
echo "============================================================"
if [ ! -f "$WORK/train_manifest.jsonl" ]; then
  "$PY" scripts/build_trilingual_manifest.py \
    --work-dir "$WORK" \
    --raw-dir "$SHARED_RAW" \
    --gpus 1,2,3,4,5,6,7 \
    --expresso-shards 12 \
    --libritts-shards 16 \
    --en-scribe-shards 60 \
    --genshin-shards 67 \
    --emilia-shards 24 \
    --emilia-min-dnsmos 3.2 \
    --azl-jp-clips 46000 \
    --ja-emilia-shards 16 \
    --chunk-shards 10
else
  echo "Manifest already exists: $WORK/train_manifest.jsonl ($(wc -l < "$WORK/train_manifest.jsonl") lines)"
fi

echo "============================================================"
echo "[2/4] Stage 1: Multilingual Text-Encoder Alignment (mmBERT-base, 4k steps WSD, 7x H20) ($(date))"
echo "============================================================"
if [ ! -f "$WORK/stage1_align/checkpoint_final.pt" ]; then
  CUDA_VISIBLE_DEVICES=1,2,3,4,5,6,7 "$TORCHRUN" --nproc_per_node=7 --master_port=29621 \
    train.py \
    --config configs/trilingual/train_v5_small_trilingual_v2_stage1_align.yaml \
    --manifest "$WORK/train_manifest.jsonl" \
    --init-checkpoint "$V5_BASE" \
    --output-dir "$WORK/stage1_align"
fi
STAGE1_CKPT=$(pick_best_ckpt "$WORK/stage1_align")
echo "Stage 1 selected checkpoint: $STAGE1_CKPT"

echo "============================================================"
echo "[3/4] Stage 2: Joint Full-Model Trilingual RF Training (20k steps WSD, 7x H20) ($(date))"
echo "============================================================"
if [ ! -f "$WORK/stage2_joint/checkpoint_final.pt" ]; then
  CUDA_VISIBLE_DEVICES=1,2,3,4,5,6,7 "$TORCHRUN" --nproc_per_node=7 --master_port=29622 \
    train.py \
    --config configs/trilingual/train_v5_small_trilingual_v2_stage2_joint.yaml \
    --manifest "$WORK/train_manifest.jsonl" \
    --init-checkpoint "$STAGE1_CKPT" \
    --output-dir "$WORK/stage2_joint"
fi
STAGE2_CKPT=$(pick_best_ckpt "$WORK/stage2_joint")
echo "Stage 2 selected checkpoint: $STAGE2_CKPT"

echo "============================================================"
echo "[4/4] Stage 3: Tag-Aware Duration Predictor (2.5k steps, 7x H20) + Export ($(date))"
echo "============================================================"
if [ ! -f "$WORK/stage3_duration/checkpoint_final.pt" ]; then
  CUDA_VISIBLE_DEVICES=1,2,3,4,5,6,7 "$TORCHRUN" --nproc_per_node=7 --master_port=29623 \
    train.py \
    --config configs/trilingual/train_v5_small_trilingual_v2_duration.yaml \
    --manifest "$WORK/train_manifest.jsonl" \
    --init-checkpoint "$STAGE2_CKPT" \
    --output-dir "$WORK/stage3_duration"
fi
STAGE3_CKPT=$(pick_best_ckpt "$WORK/stage3_duration")
echo "Exporting final self-contained safetensors + mmBERT tokenizer from $STAGE3_CKPT ..."
"$PY" convert_checkpoint_to_safetensors.py \
  "$STAGE3_CKPT" \
  --output "$WORK/export/model.safetensors" \
  --force

echo "============================================================"
echo "ALL v0.2 STAGES COMPLETE ($(date)) -> $WORK/export/model.safetensors"
echo "============================================================"
