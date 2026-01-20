from huggingface_hub import HfApi
import os

# --- 1. CONFIGURATION ---

# Your Hugging Face username
hf_username = "pranav2123"

# The name of your NEW repository for the e-waste model
# This prevents overwriting your previous model.
repo_id = f"{hf_username}/ewaste-finetuned-model" 

# Path to the NEW ONNX model file
local_file_path = "ewaste_model.onnx"



# --- 2. UPLOAD LOGIC ---

# Create a client with the token
api = HfApi(token=hf_token)

try:
    # Check if the repository exists and create it if it doesn't
    if not api.repo_exists(repo_id=repo_id, repo_type="model"):
        print(f"Repository '{repo_id}' not found. Creating it now...")
        api.create_repo(repo_id=repo_id, private=False, repo_type="model")
        print(f"Repository '{repo_id}' created successfully.")

    # Upload the file
    api.upload_file(
        path_or_fileobj=local_file_path,
        path_in_repo=os.path.basename(local_file_path),
        repo_id=repo_id,
        repo_type="model",
    )
    print(f"Model '{local_file_path}' uploaded to Hugging Face Hub successfully.")
except Exception as e:
    print(f"Error uploading model: {e}")