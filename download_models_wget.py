"""
Script to download CLIP models using wget and save them locally
"""
import os
import subprocess

def download_with_wget(url, output_path):
    """Download a file using wget"""
    try:
        subprocess.run(["wget", "-O", output_path, url], check=True)
        return True
    except subprocess.CalledProcessError as e:
        print(f"Failed to download {url}: {e}")
        return False

def download_clip_models():
    """Download CLIP models and save them locally using wget"""
    # Create directory for saving models
    save_dir = "local_models"
    os.makedirs(save_dir, exist_ok=True)
    
    print("Downloading CLIP models using wget...")
    
    # Create directories for models
    vision_model_dir = os.path.join(save_dir, "clip-vit-base-patch32")
    text_model_dir = os.path.join(save_dir, "clip-text-vit-base-patch32")
    os.makedirs(vision_model_dir, exist_ok=True)
    os.makedirs(text_model_dir, exist_ok=True)
    
    # Base URL for mirror
    base_url = "https://hf-mirror.com/models/openai/clip-vit-base-patch32/resolve/main/"
    
    # Files needed for CLIP models
    model_files = [
        "config.json",
        "pytorch_model.bin",
        "preprocessor_config.json"
    ]
    
    # Download vision model files
    print("Downloading CLIP vision model files...")
    for file in model_files:
        url = base_url + file
        output_path = os.path.join(vision_model_dir, file)
        print(f"Downloading {file} for vision model...")
        if not download_with_wget(url, output_path):
            print(f"Failed to download {file} for vision model")
    
    # Download text model files
    print("Downloading CLIP text model files...")
    for file in model_files:
        url = base_url + file
        output_path = os.path.join(text_model_dir, file)
        print(f"Downloading {file} for text model...")
        if not download_with_wget(url, output_path):
            print(f"Failed to download {file} for text model")
    
    print(f"Models downloaded and saved to {save_dir}/")
    return True

if __name__ == "__main__":
    success = download_clip_models()
    if success:
        print("All models downloaded successfully!")
    else:
        print("Failed to download some models. Please check the errors above.")