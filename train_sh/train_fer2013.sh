#!/bin/bash
# FER2013 Training Script
# Dataset: Face Expression Recognition 2013 (7 classes, 48x48 grayscale face images)
# Classes: Angry, Disgust, Fear, Happy, Neutral, Sad, Surprise
#
# Prerequisites:
#   python prepare_fer2013.py   (downloads and prepares the dataset)

python main.py \
  --mode train \
  --exper-name FER2013_RAPT-CLIP \
  --dataset FER2013 \
  --gpu mps \
  --epochs 30 \
  --batch-size 32 \
  --optimizer AdamW \
  --lr 2e-5 \
  --lr-image-encoder 1e-6 \
  --lr-prompt-learner 3e-4 \
  --lr-adapter 1e-4 \
  --weight-decay 0.005 \
  --milestones 15 25 \
  --gamma 0.1 \
  --temporal-layers 1 \
  --num-segments 1 \
  --duration 1 \
  --image-size 224 \
  --seed 42 \
  --print-freq 100 \
  --root-dir ./dataset/ \
  --train-annotation ./dataset/FER2013/annotation/train.txt \
  --val-annotation ./dataset/FER2013/annotation/val.txt \
  --test-annotation ./dataset/FER2013/annotation/test.txt \
  --clip-path ViT-B/16 \
  --bounding-box-face ./dataset/FER2013/bounding_box/face.json \
  --bounding-box-body ./dataset/FER2013/bounding_box/face.json \
  --text-type prompt_ensemble \
  --contexts-number 8 \
  --class-token-position end \
  --class-specific-contexts True \
  --load_and_tune_prompt_learner True \
  --loss-type ce \
  --label-smoothing 0.05 \
  --lambda_dc 0.0 \
  --lambda_mi 0.0 \
  --grad-clip 1.0 \
  --mixup-alpha 0.0
