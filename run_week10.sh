#!/usr/bin/env bash
set -euo pipefail

exec 9>/tmp/week10.lock
if ! flock -n 9; then
  echo "[$(date -u +%FT%TZ)] Another run_week10.sh instance is already running; exiting."
  exit 0
fi

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${REPO_DIR}"
export PATH="${REPO_DIR}/venv/bin:${PATH:-}"
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

COMMON_ARGS=(
  --epochs 3.0
  --seed 42
  --batch-size 2
  --grad-accum-steps 8
  --eval-every-steps 300
  --log-every-steps 25
  --dev-gen-batch-size 32
  --save-every-minutes 20
  --hourly-rate-usd 0.3915
  --fast-loop
  --masked-lm-head
  --frozen-quant-eval
  --fused-adamw
  --num-workers 2
  --wandb-mode offline
)

run_if_needed() {
  local name="$1"
  shift
  local out_dir="checkpoints/${name}"
  if [ -f "${out_dir}/summary.json" ]; then
    echo "[$(date -u +%FT%TZ)] SKIP ${name} (summary.json exists)"
    return 0
  fi
  echo "[$(date -u +%FT%TZ)] START ${name}"
  "${REPO_DIR}/venv/bin/python" -m train.distill --run-name "${name}" --output-dir "${out_dir}" "${COMMON_ARGS[@]}" "$@"
  rm -f "${out_dir}/checkpoint_latest.pt" "${out_dir}/checkpoint_latest.pt.tmp"
  echo "[$(date -u +%FT%TZ)] DONE ${name}"
}

run_if_needed "F-seed42" --variant F --lr 5e-5 --init-checkpoint checkpoints/stage1-warmup-500m-lr15e4/best_hf
run_if_needed "E-seed42" --variant E --lr 5e-5 --init-checkpoint checkpoints/stage1-warmup-500m-lr15e4/best_hf
run_if_needed "C-seed42" --variant C --lr 2e-5
