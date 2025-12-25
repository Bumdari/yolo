import os
import json
import sys
import subprocess
import shutil
import logging
# Import YAML to handle YAML files
import yaml

print("pwd", os.getcwd())
print("listdir", os.listdir())
print("data listdir", os.listdir("/opt/ml/input/data"))
print("training listdir", os.listdir("/opt/ml/input/data/training"))

# Load and print the contents of data.yaml to verify its structure
try:
    with open('/opt/ml/input/data/training/data.yaml', 'r') as stream:
        data_yaml = yaml.safe_load(stream)
    print(json.dumps(data_yaml, indent=2))
except Exception as e:
    print(f"Failed to load or parse /opt/ml/input/data/training/data.yaml: {e}")
    # Optionally, raise an error to halt execution if the data.yaml file is critical
    # raise e

# Proceed with model loading and training
from ultralytics import YOLO

model = YOLO('yolov8-pose-p6.yaml').load('yolov8x-pose-p6.pt')
model.train(data="/opt/ml/input/data/training/data.yaml", epochs=200, batch=32)
# model.train(data="/opt/ml/input/data/training/data.yaml", epochs=200)
val_result = model.val()
metric = val_result.results_dict
with open("runs/pose/train2/evaluation.json", 'w') as out_file:
    json.dump(metric, out_file)

import shutil
shutil.move("runs/pose/train", "/opt/ml/model")
shutil.move("runs/pose/train2", "/opt/ml/model")

# Move the training and validation output to the designated model directory
logging.info("------Processing dir in runs/pose: %s", os.listdir("runs/pose"))

# os.environ["SM_MODEL_DIR"]