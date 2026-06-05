#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_DIR}"

PYTHON_BIN="${PYTHON_BIN:-python}"
DEVICE="${DEVICE:-auto}"
EPOCH="${EPOCH:-100}"

DATASETS=(
  "school"
  "dblp"
  "patent"
  "arXivAI"
  "arXivCS"
)

for DATASET in "${DATASETS[@]}"; do
  echo
  echo "=================================================="
  echo "Running HiNoS on ${DATASET}"
  echo "=================================================="
  "${PYTHON_BIN}" main.py \
    --dataset "${DATASET}" \
    --device "${DEVICE}" \
    --epoch "${EPOCH}"
done
