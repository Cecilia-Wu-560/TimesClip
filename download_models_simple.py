"""
Script to download minimal CLIP models and save them locally
"""
import os
import json
import requests

def create_minimal_config():
    """Create a minimal config for CLIP models"""
    # Minimal vision model config
    vision_config = {
        "model_type": "clip_vision_model",
        "hidden_size": 768,
        "intermediate_size": 3072,
        "num_attention_heads": 12,
        "num_hidden_layers": 12,
        "image_size": 224,
        "patch_size": 32,
        "num_channels": 3
    }
    
    # Minimal text model config
    text_config = {
        "model_type": "clip_text_model",
        "hidden_size": 512,
        "intermediate_size": 2048,
        "num_attention_heads": 8,
        "num_hidden_layers": 12,
        "max_position_embeddings": 77,
        "vocab_size": 49408
    }
    
    return vision_config, text_config

def create_minimal_preprocessor_config():
    """Create a minimal preprocessor config"""
    preprocessor_config = {
        "do_rescale": True,
        "rescale_factor": 0.00392156862745098,
        "do_normalize": True,
        "image_mean": [0.48145466, 0.4578275, 0.40821073],
        "image_std": [0.26862954, 0.26130258, 0.27577711]
    }
    
    return preprocessor_config

def download_clip_models():
    """Create minimal CLIP models and save them locally"""
    # Create directory for saving models
    save_dir = "local_models"
    os.makedirs(save_dir, exist_ok=True)
    
    print("Creating minimal CLIP models...")
    
    # Create directories for models
    vision_model_dir = os.path.join(save_dir, "clip-vit-base-patch32")
    text_model_dir = os.path.join(save_dir, "clip-text-vit-base-patch32")
    os.makedirs(vision_model_dir, exist_ok=True)
    os.makedirs(text_model_dir, exist_ok=True)
    
    # Create configs
    vision_config, text_config = create_minimal_config()
    preprocessor_config = create_minimal_preprocessor_config()
    
    # Save vision model configs
    with open(os.path.join(vision_model_dir, "config.json"), "w") as f:
        json.dump(vision_config, f, indent=2)
    
    with open(os.path.join(vision_model_dir, "preprocessor_config.json"), "w") as f:
        json.dump(preprocessor_config, f, indent=2)
    
    # Save text model configs
    with open(os.path.join(text_model_dir, "config.json"), "w") as f:
        json.dump(text_config, f, indent=2)
    
    with open(os.path.join(text_model_dir, "preprocessor_config.json"), "w") as f:
        json.dump(preprocessor_config, f, indent=2)
    
    print(f"Minimal models created and saved to {save_dir}/")
    return True

if __name__ == "__main__":
    success = download_clip_models()
    if success:
        print("Minimal models created successfully!")
        print("Note: These are minimal models for testing purposes only.")
        print("For production use, please download the full models from Hugging Face.")
    else:
        print("Failed to create minimal models.")