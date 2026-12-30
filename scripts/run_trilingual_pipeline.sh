#!/usr/bin/env bash
# End-to-end 5-GPU Trilingual (ZH/JA/EN) Transfer Pipeline for Irodori-TTS v5 Small
# Runs on GPUs 3,4,5,6,7 (leaving GPUs 0,1,2 free for live https://irodori.apeiria.cn studio!)
set -euo pipefail

REPO="/root/deps/Irodori-TTS"
PY="/root/irodori-venv/bin/python"
TORCHRUN="/root/irodori-venv/bin/torchrun"
WORK="/root/irodori_work/trilingual"
V5_BASE="/root/irodori_work/checkpoints/v5-Small/model.safetensors"

export HF_HUB_DISABLE_XET=1
export IRODORI_AUTOTUNE=off
export TOKENIZERS_PARALLELISM=false
unset WORLD_SIZE RANK LOCAL_RANK MASTER_ADDR MASTER_PORT || true

cd "$REPO"
mkdir -p "$WORK"

echo "============================================================"
echo "[1/4] Building Trilingual (ZH/JA/EN) Manifest + 5-GPU DACVAE Latents ($(date))"
echo "============================================================"
if [ ! -f "$WORK/train_manifest.jsonl" ]; then
  "$PY" scripts/build_trilingual_manifest.py \
    --work-dir "$WORK" \
    --gpus 3,4,5,6,7 \
    --expresso-shards 12 \
    --genshin-shards 14 \
    --emilia-shards 4 \
    --azl-jp-clips 6000
else
  echo "Manifest already exists: $WORK/train_manifest.jsonl ($(wc -l < "$WORK/train_manifest.jsonl") lines)"
fi

echo "============================================================"
echo "[2/4] Stage 1: Multilingual Text-Encoder Alignment (mmBERT-base, DiT frozen, 5x H20) ($(date))"
echo "============================================================"
CUDA_VISIBLE_DEVICES=3,4,5,6,7 "$TORCHRUN" --nproc_per_node=5 --master_port=29611 \
  train.py \
  --config configs/trilingual/train_v5_small_trilingual_stage1_align.yaml \
  --manifest "$WORK/train_manifest.jsonl" \
  --init-checkpoint "$V5_BASE" \
  --output-dir "$WORK/stage1_align"

STAGE1_CKPT=$(ls -t "$WORK/stage1_align"/checkpoint_*.pt | head -n 1)
echo "Stage 1 final checkpoint: $STAGE1_CKPT"

echo "============================================================"
echo "[3/4] Stage 2: Joint Full-Model Trilingual RF Training (5x H20) ($(date))"
echo "============================================================"
CUDA_VISIBLE_DEVICES=3,4,5,6,7 "$TORCHRUN" --nproc_per_node=5 --master_port=29612 \
  train.py \
  --config configs/trilingual/train_v5_small_trilingual_stage2_joint.yaml \
  --manifest "$WORK/train_manifest.jsonl" \
  --init-checkpoint "$STAGE1_CKPT" \
  --output-dir "$WORK/stage2_joint"

STAGE2_CKPT=$(ls -t "$WORK/stage2_joint"/checkpoint_*.pt | head -n 1)
echo "Stage 2 final checkpoint: $STAGE2_CKPT"

echo "============================================================"
echo "[4/4] Stage 3: Tag-Aware Trilingual Duration Predictor + Export ($(date))"
echo "============================================================"
CUDA_VISIBLE_DEVICES=3,4,5,6,7 "$TORCHRUN" --nproc_per_node=5 --master_port=29613 \
  train.py \
  --config configs/trilingual/train_v5_small_trilingual_duration.yaml \
  --manifest "$WORK/train_manifest.jsonl" \
  --init-checkpoint "$STAGE2_CKPT" \
  --output-dir "$WORK/stage3_duration"

STAGE3_CKPT=$(ls -t "$WORK/stage3_duration"/checkpoint_*.pt | head -n 1)
echo "Exporting final self-contained safetensors + mmBERT tokenizer from $STAGE3_CKPT ..."
"$PY" convert_checkpoint_to_safetensors.py \
  "$STAGE3_CKPT" \
  --output "$WORK/export/model.safetensors" \
  --force

echo "============================================================"
echo "ALL STAGES COMPLETE ($(date)) -> $WORK/export/model.safetensors"
echo "============================================================"
