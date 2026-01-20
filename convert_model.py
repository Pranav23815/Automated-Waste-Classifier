import torch
import torch.nn as nn
from torchvision import models
import os

# --- 1. SETUP AND MODEL LOADING ---
# This script will convert your trained PyTorch model to the ONNX format.

# Define the path to your saved PyTorch model
model_path = "ewaste_finetuned_model.pth"

# Define the number of classes, which must match the model you trained
num_classes = 8 

# Define the output path for the ONNX model
onnx_model_path = "ewaste_model.onnx"

# Set the device to CPU for the conversion, as it's often more reliable
device = torch.device("cpu")
print(f"Using device for conversion: {device}")

# Rebuild the model architecture. This must be the exact same architecture as the one you trained.
model_ft = models.resnet18(weights=None)
num_ftrs = model_ft.fc.in_features
model_ft.fc = nn.Linear(num_ftrs, num_classes)

# Load the fine-tuned weights from your .pth file
try:
    model_ft.load_state_dict(torch.load(model_path, map_location=device))
    model_ft.eval() # Set the model to evaluation mode
    print("PyTorch model loaded successfully.")
except FileNotFoundError:
    print(f"Error: Model file '{model_path}' not found.")
    exit()

# --- 2. EXPORT THE MODEL TO ONNX ---

# Create a dummy input tensor with the same shape as your training images (1, 3, 224, 224)
dummy_input = torch.randn(1, 3, 224, 224, device=device)

# Export the model using torch.onnx.export
torch.onnx.export(
    model_ft,
    dummy_input,
    onnx_model_path,
    export_params=True,
    opset_version=11,
    do_constant_folding=True,
    input_names=['input'],
    output_names=['output'],
    dynamic_axes={
        'input': {0: 'batch_size'},
        'output': {0: 'batch_size'}
    }
)

print(f"\nModel successfully exported to '{onnx_model_path}'")