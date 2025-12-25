import os
import json
from ultralytics import YOLO

def main(model_path, eval_data_dir, output_dir):
    # Compose the path to data.yaml that will be used for evaluation
    # data_yaml_path = os.path.join(eval_data_dir, 'data.yaml')
    data_yaml_path = "/opt/ml/input/data/training/data.yaml"

    # Load the trained model
    model = YOLO(model_path)

    # Run evaluation on test data
    results = model.val(
        data="/opt/ml/processing/train_val/data.yaml",  
        imgsz=640,
        split='test',
        save=True,
        save_json=True,
        save_txt=True,
        save_conf=True,
        project=output_dir,
        name='eval_results'
    )

    # Extract metrics
    metrics = results.results_dict

    # Save metrics to JSON
    metrics_path = os.path.join(output_dir, 'evaluation_metrics.json')
    with open(metrics_path, 'w') as f:
        json.dump(metrics, f, indent=4)

    print(f"Evaluation metrics saved to {metrics_path}")

if __name__ == "__main__":
    model_path = '/opt/ml/processing/model/train/weights/best.pt'        
    eval_data_dir = '/opt/ml/input/data/training/test/'    
    output_dir = '/opt/ml/processing/output'     

    main(model_path, eval_data_dir, output_dir)