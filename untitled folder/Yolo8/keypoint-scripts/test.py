import os
import sys
import logging
import argparse
from io import BytesIO
import tarfile

import boto3
import pandas as pd
from ultralytics import YOLO
from PIL import Image

# Setup logging
logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)
logger.addHandler(logging.StreamHandler(sys.stdout))

# Initialize S3 client
s3_client = boto3.client('s3')

def parse_args():
    parser = argparse.ArgumentParser(description="Model Testing Script")
    parser.add_argument('--model_s3_path', type=str, required=True, help='S3 path to the model.tar.gz file')
    parser.add_argument('--test_data_s3_path', type=str, required=True, help='S3 path to the test images')
    parser.add_argument('--output_s3_path', type=str, required=True, help='S3 path to save predictions')
    return parser.parse_args()

def parse_s3_path(s3_path):
    if not s3_path.startswith("s3://"):
        raise ValueError("Invalid S3 path")
    parts = s3_path.replace("s3://", "").split("/", 1)
    bucket = parts[0]
    key = parts[1] if len(parts) > 1 else ""
    return bucket, key

def download_s3_file(s3_path, local_path):
    bucket, key = parse_s3_path(s3_path)
    os.makedirs(os.path.dirname(local_path), exist_ok=True)
    s3_client.download_file(bucket, key, local_path)
    logger.info(f"Downloaded {s3_path} to {local_path}")

def model_fn(local_model_path):
    model = YOLO(local_model_path)
    logger.info(f"Model loaded from {local_model_path}")
    return model

def input_fn(test_data_s3_path):
    bucket, prefix = parse_s3_path(test_data_s3_path)
    response = s3_client.list_objects_v2(Bucket=bucket, Prefix=prefix)
    images = []
    for obj in response.get('Contents', []):
        key = obj['Key']
        if key.lower().endswith(('.png', '.jpg', '.jpeg')):
            response = s3_client.get_object(Bucket=bucket, Key=key)
            image = Image.open(BytesIO(response['Body'].read())).convert('RGB')
            images.append((key, image))
    logger.info(f"Total {len(images)} images loaded for testing.")
    return images

def predict_fn(images, model):
    # 一貫した出力ディレクトリを指定
    output_dir = "runs/pose/predict"
    os.makedirs(output_dir, exist_ok=True)

    results = []
    for key, image in images:
        # S3キーからファイル名を抽出
        filename = os.path.basename(key)
        # ローカルに一時保存するパスを作成
        local_image_path = os.path.join("/tmp", filename)
        # 画像をローカルに保存
        image.save(local_image_path)
        # YOLOで予測を実行
        output = model.predict(
            source=local_image_path,
            save=True,
            save_txt=True,
            save_conf=True,
            conf=0.5,
            project='runs/pose',    # プロジェクトディレクトリを指定
            name='predict',         # 保存ディレクトリ名を指定
            exist_ok=True           # 既存のディレクトリがあれば上書き
        )
        # 画像名と予測結果を記録
        results.append((filename, output))

    logger.info(f"Predictions saved to {output_dir}")

    # 出力ディレクトリの内容を確認
    if not os.path.exists(output_dir):
        logger.error(f"Output directory {output_dir} does not exist!")
    else:
        logger.info(f"Contents of {output_dir}:")
        for root, dirs, files in os.walk(output_dir):
            for file in files:
                logger.info(f"File: {os.path.join(root, file)}")

    return results, output_dir

def upload_directory_to_s3(local_dir, bucket, prefix):
    logger.info(f"Uploading directory contents from {local_dir} to s3://{bucket}/{prefix}")
    for root, dirs, files in os.walk(local_dir):
        for file in files:
            local_path = os.path.join(root, file)
            # 相対パスを取得
            relative_path = os.path.relpath(local_path, local_dir)
            # S3パスを作成
            s3_path = os.path.join(prefix, relative_path).replace("\\", "/")  # Windows対応
            # S3にアップロード
            s3_client.upload_file(local_path, bucket, s3_path)
            logger.info(f"Uploaded {local_path} to s3://{bucket}/{s3_path}")

def save_results_to_excel(results, model_names, output_s3_path):
    bucket, prefix = parse_s3_path(output_s3_path)

    excel_data = []
    for (filename, result) in results:
        boxes = result[0].boxes.data.cpu().numpy().tolist()
        confidences = result[0].boxes.conf.cpu().numpy().tolist()
        labels = result[0].boxes.cls.cpu().numpy().astype(int).tolist()
        
        for box, score, label in zip(boxes, confidences, labels):
            x_center, y_center, width, height = box[:4]
            excel_data.append({
                "Image": filename,          # 画像名を追加
                "Class": model_names[label],
                "x_center": x_center,
                "y_center": y_center,
                "width": width,
                "height": height,
                "confidence": score
            })

    # Pandas DataFrameに変換
    excel_df = pd.DataFrame(excel_data)
    # Excelバッファに保存
    excel_buffer = BytesIO()
    excel_df.to_excel(excel_buffer, index=False)
    excel_buffer.seek(0)
    # S3にアップロード
    s3_client.put_object(Bucket=bucket, Key=f"{prefix}_predictions.xlsx", Body=excel_buffer)
    logger.info(f"Saved Excel predictions to s3://{bucket}/{prefix}_predictions.xlsx")

def main():
    args = parse_args()

    local_model_path = "/tmp/model.tar.gz"
    download_s3_file(args.model_s3_path, local_model_path)

    with tarfile.open(local_model_path, "r:gz") as tar:
        tar.extractall(path="/tmp/")

    model = model_fn("/tmp/train/weights/best.pt")
    images = input_fn(args.test_data_s3_path)

    results, output_dir = predict_fn(images, model)

    output_bucket, output_prefix = parse_s3_path(args.output_s3_path)
    upload_directory_to_s3(output_dir, output_bucket, output_prefix)  # 'output/'フォルダーにアップロード

    save_results_to_excel(results, model.names, args.output_s3_path)

if __name__ == "__main__":
    main()