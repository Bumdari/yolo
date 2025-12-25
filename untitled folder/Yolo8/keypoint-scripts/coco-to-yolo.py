import os
import shutil
import subprocess
import sys
import logging
import json
import pandas as pd
import yaml
import random

logging.basicConfig(level=logging.INFO)

logging.info("listdir: %s", os.listdir())
logging.info("pwd: %s", os.getcwd())
logging.info("processing dir: %s", os.listdir("/opt/ml/processing/eval-data"))


def install(package):
    subprocess.check_call([sys.executable, "-m", "pip", "install", package])
    
    
# Open and read the requirements.txt file
with open('./requirements.txt', 'r') as file:
    for package in file.readlines():
        install(package)
        
def main(DATASET_DIR, annotation_path, out_dir):
    logging.info("Loading annotation file from: %s", annotation_path)
    with open(annotation_path,'r') as f:
        data=json.load(f)
    
    logging.info("Creating output directories if they don't exist")
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(os.path.join(out_dir, "labels"), exist_ok=True)
    os.makedirs(os.path.join(out_dir, "images"), exist_ok=True)
    
    category_ids = [cat['id'] for cat in data['categories']]
    logging.info("Categories found: %s", category_ids)

    keypoint_num = 0
    for cat in data['categories']:
        if 'keypoints' in cat:
            if keypoint_num < len(cat['keypoints']):
                keypoint_num = len(cat['keypoints'])

    for tmp_img in data['images']:
        # Use 'file_name' instead of 'path'
        image_file_name = tmp_img['file_name']
        width = tmp_img['width']
        height = tmp_img['height']

        logging.info("Processing image: %s", image_file_name)

        # Adjust the src path based on DATASET_DIR and 'file_name'
        img_src_path = os.path.join(DATASET_DIR, image_file_name)
        img_dest_path = os.path.join(out_dir, "images", image_file_name)
        
        logging.info("Source image path: %s", img_src_path)
        logging.info("Destination image path: %s", img_dest_path)
        
        # Check if the file actually exists before attempting to copy
        if os.path.exists(img_src_path):
            shutil.copy(img_src_path, img_dest_path)
            logging.info("Successfully copied image to destination directory")
        else:
            logging.error(f"Image file not found: {img_src_path}")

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

        label_file_path = os.path.join(out_dir, "labels", "{}.txt".format(image_file_name.split(".")[0]))
        logging.info("Creating label file: %s", label_file_path)
        with open(label_file_path, "w") as f:
            for tmp in ann_results:
                f.write(' '.join(tmp) + '\n')
    
    label_files = [f for f in os.listdir(os.path.join(out_dir, "labels")) if f.endswith(".txt")]
    logging.info("Label files count: %d", len(label_files))

if __name__ == "__main__":
    
    dataset_dir = "/opt/ml/processing/eval-data"
    annotation_path = "/opt/ml/processing/eval-data/annotations/test.json"
    out_dir = "/opt/ml/processing/eval-data/test"

    logging.info(f"Dataset directory: {dataset_dir}")
    logging.info(f"Annotation path: {annotation_path}")
    logging.info(f"Output directory: {out_dir}")
    
    main(dataset_dir, annotation_path, out_dir)
