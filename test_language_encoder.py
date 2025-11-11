import torch
import sys
sys.path.append('/root/wll/TimesClip_code/src')
from models.language_encoder import LanguageEncoder, MultiVariateLanguageEncoder

def test_language_encoder():
    print("Testing LanguageEncoder...")
    # Create a simple LanguageEncoder
    encoder = LanguageEncoder(
        model_name="openai/clip-vit-base-patch32",
        projector_dim=512,
        patch_len=16,
        fine_tune_layers=2
    )
    
    # Create sample input
    B, M, patch_len = 2, 12, 16
    patches = torch.randn(B, M, patch_len)
    
    # Test forward pass
    try:
        cls_features, all_features = encoder(patches)
        print(f"Input shape: {patches.shape}")
        print(f"CLS features shape: {cls_features.shape}")
        print(f"All features shape: {all_features.shape}")
        print("LanguageEncoder test passed!")
        return True
    except Exception as e:
        print(f"LanguageEncoder test failed: {e}")
        return False

def test_multivariate_language_encoder():
    print("\nTesting MultiVariateLanguageEncoder...")
    # Create a MultiVariateLanguageEncoder
    encoder = MultiVariateLanguageEncoder(
        model_name="openai/clip-vit-base-patch32",
        projector_dim=512,
        patch_len=16,
        fine_tune_layers=2
    )
    
    # Create sample input
    B, N, M, patch_len = 2, 3, 12, 16
    patches = torch.randn(B, N, M, patch_len)
    
    # Test forward pass
    try:
        cls_features, all_features = encoder(patches)
        print(f"Input shape: {patches.shape}")
        print(f"CLS features shape: {cls_features.shape}")
        print(f"All features shape: {all_features.shape}")
        print("MultiVariateLanguageEncoder test passed!")
        return True
    except Exception as e:
        print(f"MultiVariateLanguageEncoder test failed: {e}")
        return False

if __name__ == "__main__":
    success1 = test_language_encoder()
    success2 = test_multivariate_language_encoder()
    
    if success1 and success2:
        print("\nAll tests passed!")
        exit(0)
    else:
        print("\nSome tests failed!")
        exit(1)