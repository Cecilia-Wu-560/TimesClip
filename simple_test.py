import torch
import sys
import os
sys.path.append('/root/wll/TimesClip_code/src')
from models.language_encoder import LanguageEncoder

def test_language_encoder():
    print("Testing LanguageEncoder...")
    try:
        # Create a simple LanguageEncoder with a smaller model if possible
        # Use local model instead of downloading from Hugging Face
        local_model_path = "/root/wll/TimesClip_code/local_models/clip-text-vit-base-patch32"
        encoder = LanguageEncoder(
            model_name=local_model_path,
            projector_dim=512,
            patch_len=16,
            fine_tune_layers=2
        )
        print("LanguageEncoder created successfully!")
        
        # Create sample input
        B, M, patch_len = 1, 4, 16
        patches = torch.randn(B, M, patch_len)
        print(f"Input shape: {patches.shape}")
        
        # Test forward pass
        cls_features, all_features = encoder(patches)
        print(f"CLS features shape: {cls_features.shape}")
        print(f"All features shape: {all_features.shape}")
        print("LanguageEncoder test passed!")
        return True
    except Exception as e:
        print(f"LanguageEncoder test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = test_language_encoder()
    if success:
        print("\nTest passed!")
        exit(0)
    else:
        print("\nTest failed!")
        exit(1)