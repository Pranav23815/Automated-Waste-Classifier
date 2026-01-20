import os
import shutil
import random

# --- User configuration ---
# Path to your raw downloaded data
raw_data_dir = "data/raw/ewaste"  # Changed from "trashnet" to "ewaste"
# Path to the directory where the processed data will be saved
processed_data_dir = "data/processed/ewaste"  # Changed to a new directory
# Define the split ratios for train, validation, and test sets
split_ratios = {"train": 0.7, "val": 0.15, "test": 0.15}

# --- Script logic ---
if not os.path.exists(raw_data_dir):
    print(f"Error: Raw data directory not found at {raw_data_dir}")
else:
    # Get a list of all class folders (e.g., 'camera', 'laptop')
    classes = [d for d in os.listdir(raw_data_dir) if os.path.isdir(os.path.join(raw_data_dir, d))]

    # Create the train, val, and test subdirectories inside the processed directory
    for split_type in split_ratios.keys():
        for cls in classes:
            os.makedirs(os.path.join(processed_data_dir, split_type, cls), exist_ok=True)

    # Process each class
    for cls in classes:
        print(f"Processing class: {cls}")
        class_path = os.path.join(raw_data_dir, cls)
        # Get a list of all image files for this class
        image_files = [f for f in os.listdir(class_path) if os.path.isfile(os.path.join(class_path, f))]
        # Randomly shuffle the list of image files
        random.shuffle(image_files)
        
        # Calculate the number of images for each split
        train_count = int(len(image_files) * split_ratios["train"])
        val_count = int(len(image_files) * split_ratios["val"])
        
        # Split the files based on the calculated counts
        train_files = image_files[:train_count]
        val_files = image_files[train_count : train_count + val_count]
        test_files = image_files[train_count + val_count :]

        # Copy files to the respective destination folders
        for filename in train_files:
            shutil.copy(os.path.join(class_path, filename), os.path.join(processed_data_dir, "train", cls, filename))
        for filename in val_files:
            shutil.copy(os.path.join(class_path, filename), os.path.join(processed_data_dir, "val", cls, filename))
        for filename in test_files:
            shutil.copy(os.path.join(class_path, filename), os.path.join(processed_data_dir, "test", cls, filename))
            
    print("\nData splitting and copying complete for e-waste!")