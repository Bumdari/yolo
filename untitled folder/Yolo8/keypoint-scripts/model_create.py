import torch
import torch.nn as nn
import argparse
import os

# Define a simple model
class SimpleModel(nn.Module):
    def __init__(self):
        super(SimpleModel, self).__init__()
        self.linear = nn.Linear(10, 1)

    def forward(self, x):
        return self.linear(x)

def main(model_output_dir):
    # Create an instance of the model and save it
    model = SimpleModel()
    os.makedirs(model_output_dir, exist_ok=True)
    model_path = os.path.join(model_output_dir, "simple_model.pt")
    torch.save(model.state_dict(), model_path)
    print(f"Model saved at {model_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Model Creation Script')
    parser.add_argument('--model_output_dir', type=str, required=True, help='The output directory for the model')
    
    args = parser.parse_args()
    main(args.model_output_dir)