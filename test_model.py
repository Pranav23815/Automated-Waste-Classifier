import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
import os
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt

# --- 1. SET UP THE ENVIRONMENT ---

# Define the path to your processed TrashNet data
data_dir = "data/processed/TrashNet" 
# Define the path to your trained model
model_path = "model_v1_6_classes.pth" 
# Define the number of classes for the TrashNet dataset
num_classes = 6 

# Check if a GPU is available and set the device accordingly
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")


# --- 2. PREPARE THE DATA ---

# Define data transformations for the test set
# These should be the same as the validation transformations used during training
test_transforms = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# Create a dataset for the 'test' folder
test_dataset = datasets.ImageFolder(os.path.join(data_dir, 'test'), test_transforms)

# Create a data loader for the test set
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False, num_workers=0)

# Get the size of the test dataset and class names
test_size = len(test_dataset)
class_names = test_dataset.classes
print(f"Testing images: {test_size}")
print(f"Classes: {class_names}")

# --- 3. BUILD AND LOAD THE MODEL ---

# Use the same ResNet-18 architecture you trained with
model_ft = models.resnet18(weights=None)
num_ftrs = model_ft.fc.in_features
model_ft.fc = nn.Linear(num_ftrs, num_classes)

# Load the fine-tuned model weights
try:
    model_ft.load_state_dict(torch.load(model_path, map_location=device))
    print("Fine-tuned model file loaded successfully.")
except FileNotFoundError:
    print(f"Error: Model file '{model_path}' not found in the current directory.")
    exit()

model_ft = model_ft.to(device)

# Set the model to evaluation mode
model_ft.eval()

# --- 4. TEST THE MODEL AND GATHER PREDICTIONS ---

correct = 0
total = 0
all_preds = []
all_labels = []

# Disable gradient calculations for evaluation
with torch.no_grad():
    for inputs, labels in test_loader:
        inputs = inputs.to(device)
        labels = labels.to(device)
        
        # Forward pass to get outputs
        outputs = model_ft(inputs)
        # Get the predicted class from the max value in the output
        _, predicted = torch.max(outputs.data, 1)
        
        # Update total and correct counts for accuracy calculation
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
        
        # Append batch predictions and labels to the lists
        all_preds.extend(predicted.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

# --- 5. CALCULATE AND DISPLAY METRICS ---

# Calculate overall accuracy
accuracy = 100 * correct / total
print(f'\nAccuracy on the test set: {accuracy:.2f}%\n')

# Generate the classification report (Precision, Recall, F1-Score)
print("Classification Report:")
print(classification_report(all_labels, all_preds, target_names=class_names))

# Generate the confusion matrix
cm = confusion_matrix(all_labels, all_preds)

# Visualize the confusion matrix as a heatmap
plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)

plt.title('Confusion Matrix for TrashNet Classification')
plt.ylabel('Actual Class')
plt.xlabel('Predicted Class')
plt.show()
