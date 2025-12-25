# import os
# import json
# print("pwd", os.getcwd())
# print("listdir", os.listdir())
# print("data listdir", os.listdir("/opt/ml/input/data/dataset"))
# # os.listdir("/opt/ml/input/data/dataset")


# import sys
# import subprocess
# subprocess.check_call([
#     sys.executable, "-m", "pip", "install", "-r",
#     "/opt/ml/code/requirements.txt",
# ])

# from ultralytics import YOLO

# model = YOLO('yolov8m-pose.yaml').load('yolov8m-pose.pt')
# model.train(data="/opt/ml/input/data/dataset/data.yaml", epochs=80)
# val_result = model.val()
# metric = val_result.results_dict
# with open("runs/pose/val/evaluation.json", 'w') as out_file:
#     json.dump(metric, out_file)

# import shutil
# shutil.move("runs/pose/train", "/opt/ml/model")
# shutil.move("runs/pose/val", "/opt/ml/model")

## ____________________________________________________________________________________________
## train

import os
import json
import sys
import subprocess
import shutil
import logging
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

model = YOLO('yolov8l.yaml').load('yolov8l.pt')
model.train(data="/opt/ml/input/data/training/data.yaml", epochs=100)

print("START VALIDATION!")
val_result = model.val()
metric = val_result.results_dict
print("-"*50)
print(json.dumps(metric,indent=2))
print("-"*50)

# Move the training and validation output to the designated model directory
logging.info("------Processing dir in runs/detect/train: %s", os.listdir("runs/detect/train"))

# Move the training and validation output to the designated model directory
print(os.listdir("runs/detect/train"))
shutil.move("runs/detect/train", "/opt/ml/model")
shutil.move("runs/detect/train2", "/opt/ml/model")

## ____________________________________________________________________________________________
## tfjs model training yolov8n.pt

# import os
# import json
# import sys
# import subprocess
# import shutil
# import logging
# # Import YAML to handle YAML files
# import yaml

# print("pwd", os.getcwd())
# print("listdir", os.listdir())
# print("data listdir", os.listdir("/opt/ml/input/data"))
# print("training listdir", os.listdir("/opt/ml/input/data/training"))

# # Load and print the contents of data.yaml to verify its structure
# try:
#     with open('/opt/ml/input/data/training/data-disney-v8.yaml', 'r') as stream:
#         data_yaml = yaml.safe_load(stream)
#     print(json.dumps(data_yaml, indent=2))
# except Exception as e:
#     print(f"Failed to load or parse /opt/ml/input/data/training/data-disney-v8.yaml: {e}")
#     # Optionally, raise an error to halt execution if the data.yaml file is critical
#     # raise e

# # Proceed with model loading and training
# from ultralytics import YOLO

# model = YOLO('yolov8m.yaml').load('yolov8m.pt')
# model.train(data="/opt/ml/input/data/training/data-disney-v8.yaml", epochs=10)

# # Export the model to TF.js format
# # model.export(format="tfjs")  # creates '/yolov8n_web_model'

# print("START VALIDATION!")
# val_result = model.val()
# metric = val_result.results_dict
# # model.export(format="tfjs")
# print("-"*50)
# print(json.dumps(metric,indent=2))
# print("-"*50)

# # Move the training and validation output to the designated model directory
# logging.info("------Processing dir in runs/detect/train: %s", os.listdir("runs/detect/train"))

# # Move the training and validation output to the designated model directory
# print(os.listdir("./"))
# shutil.move("runs/detect/train", "/opt/ml/model")
# shutil.move("runs/detect/train2", "/opt/ml/model")


# # os.environ["SM_MODEL_DIR"]