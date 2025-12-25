import os
import shutil
import subprocess
import sys
import logging

logging.basicConfig(level=logging.INFO)

logging.info("listdir: %s", os.listdir())
logging.info("pwd: %s", os.getcwd())
logging.info("processing dir: %s", os.listdir("/opt/ml/processing/input"))


def install(package):
    subprocess.check_call([sys.executable, "-m", "pip", "install", package])

# Open and read the requirements.txt file
with open('/opt/ml/processing/input/preprocess_req/requirements.txt', 'r') as file:
    for package in file.readlines():
        install(package)

import json
import pandas as pd
import yaml
import random
from sklearn.model_selection import train_test_split

random.seed(123)

def main(DATASET_DIR, annotation_path, out_dir):
    with open(annotation_path, 'r') as f:
        data = json.load(f)

    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(os.path.join(out_dir, "labels"), exist_ok=True)
    os.makedirs(os.path.join(out_dir, "train/labels"), exist_ok=True)
    os.makedirs(os.path.join(out_dir, "train/images"), exist_ok=True)
    os.makedirs(os.path.join(out_dir, "val/labels"), exist_ok=True)
    os.makedirs(os.path.join(out_dir, "val/images"), exist_ok=True)

    category_ids = [cat['id'] for cat in data['categories']]

    keypoint_num = 0
    for cat in data['categories']:
        if 'keypoints' in cat:
            if keypoint_num < len(cat['keypoints']):
                keypoint_num = len(cat['keypoints'])

    all_paths = []
    for tmp_img in data['images']:

        image_path = tmp_img['path']
        width = tmp_img['width']
        height = tmp_img['height']
        all_paths.append(image_path)

        ann_results = []
        for ann in data['annotations']:
            if tmp_img['id'] != ann['image_id']:
                continue
            if ann['bbox'] == [0,0,0,0]:
                continue
            if not ann['category_id'] in category_ids:
                continue

            box = ann['bbox']
            box = [(box[0]+box[2]/2)/width, (box[1]+box[3]/2)/height, box[2]/width, box[3]/height]

            if keypoint_num != 0:
                new_kpts = [0] * keypoint_num * 3
                if 'keypoints' in ann:
                    kpts = ann['keypoints']
                    for idx in range(len(kpts)//3):
                        kpt_x = kpts[idx*3]/width
                        kpt_y = kpts[idx*3+1]/height
                        new_kpts[idx*3] = kpt_x
                        new_kpts[idx*3+1] = kpt_y
                        new_kpts[idx*3+2] = kpts[idx*3+2]
                tmp = [ann['category_id'] - 1, *box, *new_kpts]
            else:
                tmp = [ann['category_id'] - 1, *box]

            tmp = [str(i) for i in tmp]
            ann_results.append(tmp)

        with open(os.path.join(out_dir, "labels/{}.txt".format(tmp_img["file_name"].split(".")[0])), "w") as f:
            for tmp in ann_results:
                f.write(' '.join(tmp) + '\n')
    label_files = [f for f in os.listdir(os.path.join(out_dir, "labels")) if f.endswith(".txt")]

    train, val = train_test_split(label_files, test_size=0.15, random_state=123)
    
    # test.txt file created manually for specific model accuracy test 
    # with open(dataset_dir+"/test.txt", 'r') as f:
    #     files = f.readlines()
    # test = [file.strip() for file in files]
    
    print(f"TRAIN:{len(train)},VAL:{len(val)}")


    for f in train:
        shutil.copy(os.path.join(out_dir, "labels", f), os.path.join(out_dir, "train/labels", f))
        shutil.copy(os.path.join(DATASET_DIR, "images", f.split(".")[0] + ".jpg"), os.path.join(out_dir, "train/images", f.split(".")[0] + ".jpg"))

    for f in val:
        shutil.copy(os.path.join(out_dir, "labels", f), os.path.join(out_dir, "val/labels", f))
        shutil.copy(os.path.join(DATASET_DIR, "images", f.split(".")[0] + ".jpg"), os.path.join(out_dir, "val/images", f.split(".")[0] + ".jpg"))
    
    data_yaml = {}
    data_yaml['train'] = '/opt/ml/input/data/training/train/'
    data_yaml['val'] = '/opt/ml/input/data/training/val/'
    data_yaml['test'] = '/opt/ml/input/data/training/test/'
    data_yaml['nc'] = len(category_ids)
    data_yaml['names'] = [cat['name'] for cat in data['categories']]
    data_yaml['kp_names'] = [{cat['name']: cat['keypoints']} for cat in data['categories'] if 'keypoints' in cat]
    data_yaml['kpt_shape'] = [keypoint_num, 3]
    with open(os.path.join(out_dir, 'data.yaml'), 'w') as f:
        yaml.dump(data_yaml, f)
    
    
if __name__ == "__main__":
    # args = get_args()
    # PATH_TO_DATA = args.path_to_data
    dataset_dir = "/opt/ml/processing/input"
    annotation_path = "/opt/ml/processing/input/annotations/data_coordination_candi_brigth_4000.json"
    out_dir = "/opt/ml/processing/output"
    main(dataset_dir, annotation_path, out_dir)