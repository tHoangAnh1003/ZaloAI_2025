#!/bin/bash
set -e

echo "===== Zalo AI Challenge 2025 - AeroEyes ====="
echo "Starting prediction..."

START_TIME=$(date +%s%3N)

python3 predict.py \
    --input /data \
    --output /result/submission.json

END_TIME=$(date +%s%3N)
ELAPSED=$((END_TIME - START_TIME))

echo "Prediction done."
echo "Total inference time (ms): $ELAPSED"
