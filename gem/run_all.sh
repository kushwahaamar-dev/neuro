#!/bin/bash
set -e

echo "========================================"
echo "   NEUROTRACK ULTIMATE SURVIVAL KIT"
echo "========================================"
echo "Starting GEMINI-X Training (Subject-Adaptive, ROCKET, OneCycleLR)..."
python3 gem/train_x.py

echo "========================================"
echo "Training Complete. Generating Submissions..."
python3 gem/evaluate.py

echo "========================================"
echo "Zipping Submission Files..."
cd gem/outputs
zip -r submission.zip y_pred_*.npy
cd ../..

echo "========================================"
echo "DONE. Submission file: gem/outputs/submission.zip"
