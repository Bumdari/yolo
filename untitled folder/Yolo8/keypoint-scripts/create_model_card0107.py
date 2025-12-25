import json
import argparse
import os
from datetime import datetime

def create_model_card(eval_path, model_name, model_description, output_dir):
    # Read evaluation metrics
    with open(eval_path) as f:
        eval_metrics = json.load(f)
    
    # Create model card content
    model_card = {
        "model_name": model_name,
        "description": model_description,
        "creation_date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "metrics": eval_metrics,
        "model_type": "YOLOv8 Keypoint Detection",
        "framework": "PyTorch 1.12.0",
        "training_data": "Custom keypoint dataset",
        "intended_use": "Keypoint detection for images",
        "performance_metrics": {
            "map": eval_metrics.get("map", "N/A"),
            "precision": eval_metrics.get("precision", "N/A"),
            "recall": eval_metrics.get("recall", "N/A")
        }
    }
    
    # Save model card
    output_path = os.path.join(output_dir, f"{model_name}_model_card.json")
    with open(output_path, 'w') as f:
        json.dump(model_card, f, indent=2)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-package-group-name", type=str, required=True)
    parser.add_argument("--model-name", type=str, required=True)
    parser.add_argument("--model-description", type=str, required=True)
    parser.add_argument("--eval-path", type=str, required=True)
    
    args = parser.parse_args()
    
    # Create output directory
    os.makedirs("/opt/ml/processing/output", exist_ok=True)
    
    # Create model card
    create_model_card(
        args.eval_path,
        args.model_name,
        args.model_description,
        "/opt/ml/processing/output"
    )

if __name__ == "__main__":
    main()