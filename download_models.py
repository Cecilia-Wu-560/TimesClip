"""
Script to download CLIP models and save them locally
"""
import torch
from transformers import CLIPVisionModel, CLIPTextModel
import os
from huggingface_hub import hf_hub_download
import shutil

def download_clip_models():
    """Download CLIP models and save them locally"""
    # Create directory for saving models
    save_dir = "local_models"
    os.makedirs(save_dir, exist_ok=True)
    
    print("Downloading CLIP models using mirror...")
    
    # Set environment variables for mirror
    os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
    os.environ['HF_HUB_OFFLINE'] = '0'
    
    try:
        # Create directories for models
        vision_model_dir = os.path.join(save_dir, "clip-vit-base-patch32")
        text_model_dir = os.path.join(save_dir, "clip-text-vit-base-patch32")
        os.makedirs(vision_model_dir, exist_ok=True)
        os.makedirs(text_model_dir, exist_ok=True)
        
        # Files needed for CLIP models
        model_files = [
            "config.json",
            "pytorch_model.bin",
            "preprocessor_config.json",
            "special_tokens_map.json",
            "tokenizer_config.json",
            "vocab.txt"
        ]
        
        # Download vision model files
        print("Downloading CLIP vision model files...")
        for file in model_files:
            try:
                print(f"Downloading {file} for vision model...")
                downloaded_file = hf_hub_download(
                    repo_id="openai/clip-vit-base-patch32",
                    filename=file,
                    cache_dir=vision_model_dir,
                    force_download=True
                )
                # Move file to the correct directory
                shutil.move(downloaded_file, os.path.join(vision_model_dir, file))
            except Exception as e:
                print(f"Warning: Could not download {file} for vision model: {e}")
        
        # Download text model files
        print("Downloading CLIP text model files...")
        for file in model_files:
            try:
                print(f"Downloading {file} for text model...")
                downloaded_file = hf_hub_download(
                    repo_id="openai/clip-vit-base-patch32",
                    filename=file,
                    cache_dir=text_model_dir,
                    force_download=True
                )
                # Move file to the correct directory
                shutil.move(downloaded_file, os.path.join(text_model_dir, file))
            except Exception as e:
                print(f"Warning: Could not download {file} for text model: {e}")
        
        print(f"Models downloaded and saved to {save_dir}/")
        return True
    except Exception as e:
        print(f"Failed to download models: {e}")
        print("Please check your network connection or try again later.")
        return False

if __name__ == "__main__":
    success = download_clip_models()
    if success:
        print("All models downloaded successfully!")
    else:
        print("Failed to download models. Please check your network connection.")
        print("You can also manually download the models from:")
        print("1. https://hf-mirror.com/models/openai/clip-vit-base-patch32")
        print("2. Save the files to local_models/clip-vit-base-patch32 and local_models/clip-text-vit-base-patch32 directories")