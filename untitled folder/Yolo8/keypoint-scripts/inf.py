import json
import logging
import sys
import os
import copy
import uuid
from io import BytesIO

import boto3
import torch
import torch.nn as nn
import numpy as np
from ultralytics import YOLO
from PIL import Image

logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)
logger.addHandler(logging.StreamHandler(sys.stdout))

VERSIONS_USE_NEW_API = ["1.7.1", "1.8.0"]  # define the versions that use new API

# defining model and loading weights to it.
def model_fn(model_dir):
    model = YOLO(os.path.join(model_dir, "train/weights/best.pt"))
    return model

# data preprocessing
def input_fn(request_body, request_content_type):
    assert request_content_type == "application/json"
    obj_name = json.loads(request_body)["inputs"]
    
    bucket, key = obj_name.replace("s3://", "").split("/", 1)
    s3 = boto3.client('s3')
    body = s3.get_object(Bucket=bucket, Key=key)["Body"].read()
    data = Image.open(BytesIO(body))
    print("input is over")
    return data

def predict_fn(input_data, model):
    logger.info(
        "Performing EIA inference with Torch JIT context with input of size {}".format(
            input_data.shape
        )
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    input_data = input_data.to(device)
    with torch.no_grad():
       if torch.__version__ in VERSIONS_USE_NEW_API:
            import torcheia

            torch._C._jit_set_profiling_executor(False)
            with torch.jit.optimized_execution(True):
                try:
                    outputs = model.predict(source=input_data)
                    results = {}
                    results['boxes'] = outputs[0].boxes.data.cpu().numpy().tolist()
                    results['keypoints'] = outputs[0].keypoints.data.cpu().numpy().tolist()

                except Exception as e:
                    print("predict_fn Except", e)
                return results
        else:
            with torch.jit.optimized_execution(True, {"target_device": "eia:0"}):
                try:
                    outputs = model.predict(source=input_data)
                    results = {}
                    results['boxes'] = outputs[0].boxes.data.cpu().numpy().tolist()
                    results['keypoints'] = outputs[0].keypoints.data.cpu().numpy().tolist()

                except Exception as e:
                    print("predict_fn Except", e)
                return results

# postprocess
def output_fn(predictions, content_type):
    assert content_type == "application/json"
    return json.dumps(predictions)