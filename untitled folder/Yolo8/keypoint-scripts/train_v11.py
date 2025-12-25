#!/usr/bin/env python
# train.py
import os
import json
import logging
import shutil
import yaml
from ultralytics import YOLO

logging.basicConfig(level=logging.INFO)

DATA_DIR      = "/opt/ml/input/data/training"           
DATA_YAML     = os.path.join(DATA_DIR, "data.yaml")
MODEL_YAML    = os.path.join(DATA_DIR, "yolo11-pose.yaml")
MODEL_WEIGHT  = os.path.join(DATA_DIR, "yolo11x-pose.pt")
RUNS_DIR      = "runs/pose"
MODEL_OUT_DIR = "/opt/ml/model"

# ------------------------------------------------------------------
# 1. データ & モデルファイルの存在確認
# ------------------------------------------------------------------
for f in (DATA_YAML, MODEL_YAML, MODEL_WEIGHT):
    if not os.path.exists(f):
        raise FileNotFoundError(f"Required file not found: {f}")
    logging.info("Found %s", f)

# data.yaml の中身を確認（デバッグ用）
with open(DATA_YAML, "r") as fp:
    logging.info("data.yaml content:\n%s", yaml.safe_dump(yaml.safe_load(fp), sort_keys=False))

# ------------------------------------------------------------------
# 2. モデルのロード & トレーニング
# ------------------------------------------------------------------
model = YOLO(MODEL_YAML).load(MODEL_WEIGHT)

model.train(
    data=DATA_YAML,
    epochs=200,
    batch=32
)

# ------------------------------------------------------------------
# 3. 検証 & メトリクス保存
# ------------------------------------------------------------------
val_result = model.val(project=RUNS_DIR, name="eval")
metrics = val_result.results_dict

eval_path = os.path.join(RUNS_DIR, "eval", "evaluation.json")
os.makedirs(os.path.dirname(eval_path), exist_ok=True)

with open(eval_path, "w") as f:
    json.dump(metrics, f, indent=2)
logging.info("Saved evaluation metrics -> %s", eval_path)

# ------------------------------------------------------------------
# 4. 生成物を SageMaker 既定の /opt/ml/model にまとめる
# ------------------------------------------------------------------
for subdir in ("train", "eval"):
    src = os.path.join(RUNS_DIR, subdir)
    dst = os.path.join(MODEL_OUT_DIR, subdir)
    if os.path.exists(dst):          # 既にあれば削除してから移動
        shutil.rmtree(dst)
    shutil.move(src, dst)
    logging.info("Moved %s -> %s", src, dst)

logging.info("Done. Contents in /opt/ml/model: %s", os.listdir(MODEL_OUT_DIR))