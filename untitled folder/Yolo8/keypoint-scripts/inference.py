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
    # data = np.array(obj_name, dtype=np.uint8)
    # data = data[:,:,:3]
    print("input is over")
    return data


# inference
def predict_fn(img, model):
    try:
        outputs = model.predict(source=img, conf=0.5)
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
