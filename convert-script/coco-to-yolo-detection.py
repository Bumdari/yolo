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
# with open('/opt/ml/processing/input/preprocess_req/requirements.txt', 'r') as file:
#     for package in file.readlines():
#         install(package)
requirements_path = '/opt/ml/processing/input/preprocess_req/requirements.txt'
logging.info("Reading requirements from: %s", requirements_path)

with open(requirements_path, 'r') as file:
    lines = file.readlines()

if 'PyYAML\n' not in lines and 'PyYAML' not in lines:
    lines.append('PyYAML\n')

with open(requirements_path, 'w') as file:
    file.writelines(lines)

# Install the packages listed in the requirements.txt file
with open(requirements_path, 'r') as file:
    for package in file.readlines():
        install(package.strip())
        
import yaml
import numpy as np
from sklearn.model_selection import train_test_split
from tqdm import tqdm
from pycocotools.coco import COCO

def main(DATASET_DIR, annotation_path, output_path):
    
    coco=COCO(annotation_path)

    for i in coco.cats:
        print(f"{coco.cats[i]['id']} {coco.cats[i]['name']}")
    
    os.makedirs(output_path, exist_ok=True)
    os.makedirs(os.path.join(output_path, "labels"), exist_ok=True)
    os.makedirs(os.path.join(output_path, "train/labels"), exist_ok=True)
    os.makedirs(os.path.join(output_path, "train/images"), exist_ok=True)
    os.makedirs(os.path.join(output_path, "val/labels"), exist_ok=True)
    os.makedirs(os.path.join(output_path, "val/images"), exist_ok=True)


    for i in tqdm(coco.imgs):
        img = coco.imgs[i]
        annIds = coco.getAnnIds(i)
        anns = [coco.anns[j] for j in annIds]
        if len(anns) > 0:
            w, h = img["width"], img["height"]
            with open(os.path.join(output_path, "labels/{}.txt".format(img["file_name"].split(".")[0])), "w") as f:
            # with open(os.path.join(output_path, "labels/{}.txt".format(img["file_name"].split(".jpg")[0])), "w") as f:
                for ann in anns:
                    bbox_x, bbox_y, bbox_w, bbox_h = np.array(ann["bbox"])
                    bbox_x /= w
                    bbox_y /= h
                    bbox_w /= w
                    bbox_h /= h
                    cx, cy = bbox_x + bbox_w / 2, bbox_y + bbox_h / 2
                    out_str = "{} {} {} {} {} ".format(int(ann["category_id"])-1, cx, cy, bbox_w, bbox_h)
                    f.write(out_str + "\n")


    label_files = [f for f in os.listdir(os.path.join(output_path, "labels")) if f.endswith(".txt")]

    train, test = train_test_split(label_files, test_size=0.15, random_state=123)

    for f in train:
        shutil.copy(os.path.join(output_path, "labels", f), os.path.join(output_path, "train/labels", f))
        shutil.copy(os.path.join(DATASET_DIR, "images", f.split(".")[0] + ".jpg"), os.path.join(output_path, "train/images", f.split(".")[0] + ".jpg"))

    for f in test:
        shutil.copy(os.path.join(output_path, "labels", f), os.path.join(output_path, "val/labels", f))
        shutil.copy(os.path.join(DATASET_DIR, "images", f.split(".")[0] + ".jpg"), os.path.join(output_path, "val/images", f.split(".")[0] + ".jpg"))
    
#     for f in train:
#         shutil.copy(os.path.join(output_path, "labels", f), os.path.join(output_path, "train/labels", f))
#         base_name = ".".join(f.split(".")[:-1]) 
#         shutil.copy(os.path.join(DATASET_DIR, "images", base_name + ".jpg"), os.path.join(output_path, "train/images", base_name + ".jpg"))

#     for f in test:
#         shutil.copy(os.path.join(output_path, "labels", f), os.path.join(output_path, "val/labels", f))
#         base_name = ".".join(f.split(".")[:-1]) 
#         shutil.copy(os.path.join(DATASET_DIR, "images", base_name + ".jpg"), os.path.join(output_path, "val/images", base_name + ".jpg"))  #changed cuz of this weird image file name for store detecting. Will remove it after getting a result.

    try:
        data_yaml = {}
        data_yaml['train'] = '/opt/ml/input/data/training/train/'
        data_yaml['val'] = '/opt/ml/input/data/training/val/'
        data_yaml['test'] = '/opt/ml/input/data/training/val/'
        data_yaml['nc'] = len(coco.cats)
        data_yaml['names'] = [cat['name'] for cat in coco.dataset['categories']]

        yaml_path = os.path.join(output_path, 'data.yaml')
        with open(yaml_path, 'w') as f:
            yaml.dump(data_yaml, f)

        logging.info("YAML configuration file created at %s", yaml_path)
    except Exception as e:
        logging.error("An error occurred while creating the YAML file: %s", str(e))
        raise

     
        
if __name__ == "__main__":
    dataset_dir = "/opt/ml/processing/input"
    annotation_path = "/opt/ml/processing/input/annotations/oi_ocha_0519.json"
    out_dir = "/opt/ml/processing/output"
    main(dataset_dir, annotation_path, out_dir)
    
    
    
    
