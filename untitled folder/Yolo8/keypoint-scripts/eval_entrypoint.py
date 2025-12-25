import subprocess
import os

print("Files in model directory:", os.listdir('/opt/ml/processing/model'))
print("Complete model path:", '/opt/ml/processing/model/train/weights/best.pt')

def run_script(script_path, *args):
    """Run a Python script with arguments."""
    result = subprocess.run(
        ['python', script_path] + list(args),
        capture_output=True,
        text=True
    )
    if result.returncode != 0:
        print(f"Error executing {script_path}: {result.stderr}")
    else:
        print(f"{script_path} executed successfully. Output:\n{result.stdout}")

import tarfile

def extract_model(tar_path, extract_path):
    if tarfile.is_tarfile(tar_path):
        with tarfile.open(tar_path, "r:gz") as tar:
            tar.extractall(path=extract_path)
    else:
        print(f"{tar_path} is not a valid tar file.")

def main():
    # Paths to the scripts
    coco_to_yolo_script = 'coco-to-yolo.py'
    eval_script = 'eval.py'
    model_tar_path = '/opt/ml/processing/model/model.tar.gz'
    extract_path = '/opt/ml/processing/model'
    extract_model(model_tar_path, extract_path)
    
    # Ensure scripts are executable
    if not os.path.isfile(coco_to_yolo_script) or not os.path.isfile(eval_script):
        print("Script files are missing.")
        return

    # Execute coco-to-yolo.py
    print("Running coco-to-yolo.py...")
    run_script(coco_to_yolo_script)

    # Execute eval.py
    print("Running eval.py...")
    run_script(eval_script)

if __name__ == "__main__":
    main()