import os
import json
import shutil
import logging
import yaml
from ultralytics import YOLO

print("pwd", os.getcwd())
print("listdir", os.listdir())
print("data listdir", os.listdir("/opt/ml/input/data"))
print("training listdir", os.listdir("/opt/ml/input/data/training"))

# Load and print the contents of data.yaml to verify its structure
DATA_YAML = '/opt/ml/input/data/training/data.yaml'
try:
    with open(DATA_YAML, 'r') as stream:
        data_yaml = yaml.safe_load(stream)
    print(json.dumps(data_yaml, indent=2))
except Exception as e:
    print(f"Failed to load or parse {DATA_YAML}: {e}")

# YOLO setup
PROJECT = "runs/pose"
TRAIN_NAME = "train"   # 固定名にして毎回同じ出力先を使う
VAL_NAME = "val"
MODEL_OUT_DIR = "/opt/ml/model"

model = YOLO('yolov8-pose.yaml').load('yolov8m-pose.pt')

# Train with Early Stopping
model.train(
    data=DATA_YAML,
    epochs=600,
    batch=16,
    patience=30,          # Early Stopping
    project=PROJECT,
    name=TRAIN_NAME,
    exist_ok=True         # 同名runを上書き
)

# Validate and save metrics
val_result = model.val(
    project=PROJECT,
    name=VAL_NAME,
    exist_ok=True
)
metric = val_result.results_dict

# valの保存先にevaluation.jsonを保存
val_dir = os.path.join(PROJECT, VAL_NAME)
os.makedirs(val_dir, exist_ok=True)
with open(os.path.join(val_dir, "evaluation.json"), 'w') as out_file:
    json.dump(metric, out_file, indent=2)

# Move artifacts to /opt/ml/model（存在確認のうえで移動）
os.makedirs(MODEL_OUT_DIR, exist_ok=True)

train_dir = os.path.join(PROJECT, TRAIN_NAME)
dst_train_dir = os.path.join(MODEL_OUT_DIR, TRAIN_NAME)
if os.path.exists(dst_train_dir):
    shutil.rmtree(dst_train_dir)
if os.path.exists(train_dir):
    shutil.move(train_dir, dst_train_dir)

val_dir = os.path.join(PROJECT, VAL_NAME)
dst_val_dir = os.path.join(MODEL_OUT_DIR, VAL_NAME)
if os.path.exists(dst_val_dir):
    shutil.rmtree(dst_val_dir)
if os.path.exists(val_dir):
    shutil.move(val_dir, dst_val_dir)

# Logging
if os.path.exists("runs/pose"):
    logging.info("------Processing dir in runs/pose: %s", os.listdir("runs/pose"))
else:
    logging.info("------runs/pose does not exist")