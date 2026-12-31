#!/usr/bin/env bash
# End-to-end 7-GPU Trilingual v0.3 Pipeline (GPUs 1-7; GPU 0 live studio untouched!):
#   [1/4] 5-Judge Multi-Model Baseline (Official v5-Small vs v0.2 default vs v0.2 CFG-Rescale)
#   [2/4] 7-GPU Pure 48 kHz Studio Filter + Qwen2-Audio Inline Tagging + Same-Speaker Emotion Stitching
#   [3/4] 7-GPU Stage 2b Studio Full-Band + Inline-Tag Annealing (6,000 steps WSD from v0.2 best ckpt)
#   [4/4] 7-GPU Stage 3 Duration Predictor (2,500 steps) + Export + Final 5-Judge Showdown!
set -euo pipefail

REPO="/root/deps/Irodori-TTS"
PY="/root/irodori-venv/bin/python"
TORCHRUN="/root/irodori-venv/bin/torchrun"
V2_WORK="/root/irodori_work/trilingual_v2"
V3_WORK="/root/irodori_work/trilingual_v3"
V2_STAGE2_BEST="$V2_WORK/stage2_joint/checkpoint_best_val_loss_0020000_0.831450.pt"
V5_OFFICIAL="/root/irodori_work/checkpoints/v5-Small/model.safetensors"

export HF_HUB_DISABLE_XET=1
export IRODORI_AUTOTUNE=off
export TOKENIZERS_PARALLELISM=false
unset WORLD_SIZE RANK LOCAL_RANK MASTER_ADDR MASTER_PORT || true

cd "$REPO"
mkdir -p "$V3_WORK"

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
echo "[1/4] 5-Judge Baseline: Official v5-Small vs v0.2 vs v0.2-Rescale ($(date))"
echo "============================================================"
if [ ! -f "$V3_WORK/eval_baseline/multijudge_report.json" ]; then
  CUDA_VISIBLE_DEVICES=1 "$PY" scripts/eval_multijudge.py \
    --models \
      "official_v5=$V5_OFFICIAL:cfg_text=3.0:cfg_spk=4.0" \
      "v02_def=$V2_WORK/export/model.safetensors:cfg_text=3.5:cfg_spk=3.5" \
      "v02_rescale=$V2_WORK/export/model.safetensors:cfg_text=3.0:cfg_spk=3.5:rescale_k=1.2:rescale_sigma=3.0" \
    --out-dir "$V3_WORK/eval_baseline"
else
  echo "Baseline eval already exists: $V3_WORK/eval_baseline/multijudge_report.json"
fi

echo "============================================================"
echo "[2/4] 7-GPU 48kHz Studio Filter + Qwen2-Audio Inline Tagging + Stitching ($(date))"
echo "============================================================"
if [ ! -f "$V3_WORK/train_manifest.jsonl" ]; then
  "$PY" scripts/annotate_studio_inline_tags.py \
    --v2-dir "$V2_WORK" \
    --v3-dir "$V3_WORK" \
    --gpus 1,2,3,4,5,6,7 \
    --batch-size 16 \
    --max-zh-clips 65000 \
    --max-ja-clips 46000 \
    --stitch-zh 12000 \
    --stitch-ja 8000 \
    --stitch-en 4000
else
  echo "v0.3 studio manifest already exists: $(wc -l < "$V3_WORK/train_manifest.jsonl") lines"
fi

echo "============================================================"
echo "[3/4] 7-GPU Stage 2b: Pure 48kHz Studio + Inline-Tag Annealing (6k steps WSD) ($(date))"
echo "============================================================"
if [ ! -f "$V3_WORK/stage2b_studio/checkpoint_final.pt" ]; then
  CUDA_VISIBLE_DEVICES=1,2,3,4,5,6,7 "$TORCHRUN" --nproc_per_node=7 --master_port=29631 \
    train.py \
    --config configs/trilingual/train_v5_small_trilingual_v3_stage2b_studio.yaml \
    --manifest "$V3_WORK/train_manifest.jsonl" \
    --init-checkpoint "$V2_STAGE2_BEST" \
    --output-dir "$V3_WORK/stage2b_studio"
fi
STAGE2B_CKPT=$(pick_best_ckpt "$V3_WORK/stage2b_studio")
echo "Stage 2b selected checkpoint: $STAGE2B_CKPT"

echo "============================================================"
echo "[4/4] 7-GPU Stage 3 Duration (2.5k steps) + Export + Final 5-Judge Showdown ($(date))"
echo "============================================================"
if [ ! -f "$V3_WORK/stage3_duration/checkpoint_final.pt" ]; then
  CUDA_VISIBLE_DEVICES=1,2,3,4,5,6,7 "$TORCHRUN" --nproc_per_node=7 --master_port=29632 \
    train.py \
    --config configs/trilingual/train_v5_small_trilingual_v3_duration.yaml \
    --manifest "$V3_WORK/train_manifest.jsonl" \
    --init-checkpoint "$STAGE2B_CKPT" \
    --output-dir "$V3_WORK/stage3_duration"
fi
STAGE3_CKPT=$(pick_best_ckpt "$V3_WORK/stage3_duration")
echo "Exporting v0.3 safetensors from $STAGE3_CKPT ..."
"$PY" convert_checkpoint_to_safetensors.py \
  "$STAGE3_CKPT" \
  --output "$V3_WORK/export/model.safetensors" \
  --force

CUDA_VISIBLE_DEVICES=1 "$PY" scripts/eval_multijudge.py \
  --models \
    "official_v5=$V5_OFFICIAL:cfg_text=3.0:cfg_spk=4.0" \
    "v02_def=$V2_WORK/export/model.safetensors:cfg_text=3.5:cfg_spk=3.5" \
    "v03_def=$V3_WORK/export/model.safetensors:cfg_text=3.0:cfg_spk=4.0" \
    "v03_rescale=$V3_WORK/export/model.safetensors:cfg_text=3.0:cfg_spk=4.0:rescale_k=1.2:rescale_sigma=3.0" \
  --out-dir "$V3_WORK/eval_final"

echo "============================================================"
echo "ALL v0.3 STAGES + 5-JUDGE SHOWDOWN COMPLETE ($(date))"
echo "============================================================"
