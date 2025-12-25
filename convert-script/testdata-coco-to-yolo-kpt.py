import os
import json
import yaml
import logging
import argparse
import shutil

logging.basicConfig(level=logging.INFO)

def parse_args():
    parser = argparse.ArgumentParser(description='Convert COCO annotations to YOLO format.')
    parser.add_argument('--dataset_dir', type=str, required=True, help='Path to dataset images directory')
    parser.add_argument('--annotation_path', type=str, required=True, help='Path to COCO annotations JSON file')
    parser.add_argument('--output_dir', type=str, required=True, help='Path to output directory')
    return parser.parse_args()

def main():
    args = parse_args()
    DATASET_DIR = args.dataset_dir
    annotation_path = args.annotation_path
    out_dir = args.output_dir

    # Load COCO annotations
    with open(annotation_path, 'r') as f:
        data = json.load(f)

    # Create output directories
    os.makedirs(out_dir, exist_ok=True)
    labels_dir = os.path.join(out_dir, "labels")
    os.makedirs(labels_dir, exist_ok=True)
    images_dir = os.path.join(out_dir, "images")
    os.makedirs(images_dir, exist_ok=True)

    category_ids = [cat['id'] for cat in data['categories']]
    category_names = [cat['name'] for cat in data['categories']]

    keypoint_num = 0
    for cat in data['categories']:
        if 'keypoints' in cat:
            if keypoint_num < len(cat['keypoints']):
                keypoint_num = len(cat['keypoints'])

    for tmp_img in data['images']:
        image_id = tmp_img['id']
        image_filename = tmp_img['file_name']
        width = tmp_img['width']
        height = tmp_img['height']
        image_path = os.path.join(DATASET_DIR, image_filename)

        # Copy image to output images directory
        if not os.path.exists(image_path):
            logging.warning(f"Image file {image_path} does not exist. Skipping.")
            continue
        shutil.copy(image_path, images_dir)

        ann_results = []
        for ann in data['annotations']:
            if ann['image_id'] != image_id:
                continue
            if ann['bbox'] == [0, 0, 0, 0]:
                continue
            if ann['category_id'] not in category_ids:
                continue

            box = ann['bbox']
            # Convert bbox to YOLO format
            box = [
                (box[0] + box[2] / 2) / width,
                (box[1] + box[3] / 2) / height,
                box[2] / width,
                box[3] / height
            ]

            # Process keypoints if available
            if keypoint_num != 0:
                new_kpts = [0] * keypoint_num * 3
                if 'keypoints' in ann:
                    kpts = ann['keypoints']
                    for idx in range(len(kpts) // 3):
                        kpt_x = kpts[idx * 3] / width
                        kpt_y = kpts[idx * 3 + 1] / height
                        new_kpts[idx * 3] = kpt_x
                        new_kpts[idx * 3 + 1] = kpt_y
                        new_kpts[idx * 3 + 2] = kpts[idx * 3 + 2]
                tmp = [ann['category_id'] - 1, *box, *new_kpts]
            else:
                tmp = [ann['category_id'] - 1, *box]

            tmp = [str(i) for i in tmp]
            ann_results.append(tmp)

        # Save annotations to label file
        label_filename = os.path.join(labels_dir, f"{os.path.splitext(image_filename)[0]}.txt")
        with open(label_filename, "w") as f:
            for tmp in ann_results:
                f.write(' '.join(tmp) + '\n')

    # Create data.yaml file
    data_yaml = {
        'path': out_dir,
        'test': 'images',
        'nc': len(category_ids),
        'names': category_names,
        'kp_names': [cat.get('keypoints', []) for cat in data['categories'] if 'keypoints' in cat],
        'kpt_shape': [keypoint_num, 3]
    }
    with open(os.path.join(out_dir, 'data.yaml'), 'w') as f:
        yaml.dump(data_yaml, f)

if __name__ == "__main__":
    main()