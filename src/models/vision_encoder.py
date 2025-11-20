"""
Vision Encoder for TimesCLIP based on CLIP Vision Model
"""
import torch
import torch.nn as nn
import os
from transformers import CLIPVisionModel, CLIPVisionConfig
from typing import Optional, Tuple
from ..utils.model_manager import get_cached_vision_model


class VisionEncoder(nn.Module):
    """
    Vision Encoder that converts time series to images and processes them with ViT
    """
    def __init__(self, 
                 model_name: str = "openai/clip-vit-base-patch32",
                 projector_dim: int = 512,
                 freeze_vit: bool = True,
                 device: Optional[torch.device] = None):
        """
        Args:
            model_name: Name of the CLIP vision model
            projector_dim: Dimension of the projection layer
            freeze_vit: Whether to freeze the ViT backbone
            device: Target device for the model
        """
        super().__init__()
        
        # Load pre-trained CLIP vision model using cache manager
        self.vit = get_cached_vision_model(model_name, freeze_vit, device)
        
        # Freeze ViT backbone if specified
        if freeze_vit:
            for param in self.vit.parameters():
                param.requires_grad = False
        
        # Set to evaluation mode if frozen
        if freeze_vit:
            self.vit.eval()
        
        # Projection layer to align with text encoder dimension
        vit_hidden_size = self.vit.config.hidden_size  # Usually 768 for ViT-Base
        self.projector = nn.Linear(vit_hidden_size, projector_dim)
        
        # Store dimensions
        self.vit_hidden_size = vit_hidden_size
        self.projector_dim = projector_dim
    
    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the vision encoder
        
        Args:
            images: Input images of shape [B, 3, H, W]
            
        Returns:
            Projected CLS token of shape [B, projector_dim]
        """
        # Ensure input is on the same device as the model
        device = next(self.parameters()).device
        images = images.to(device)
        
        # Process with ViT
        with torch.set_grad_enabled(not self.vit.training):
            vit_outputs = self.vit(images, output_hidden_states=False)
        
        # Get CLS token (first token)
        cls_token = vit_outputs.last_hidden_state[:, 0, :]  # [B, vit_hidden_size]
        
        # Ensure cls_token is on the same device as projector
        cls_token = cls_token.to(next(self.projector.parameters()).device)
        
        # Project to target dimension
        projected_cls = self.projector(cls_token)  # [B, projector_dim]
        
        return projected_cls


class MultiVariateVisionEncoder(nn.Module):
    """
    Vision Encoder for multiple variate time series
    """
    def __init__(self,
                 model_name: str = "openai/clip-vit-base-patch32",
                 projector_dim: int = 512,
                 freeze_vit: bool = True,
                 device: Optional[torch.device] = None):
        """
        Args:
            model_name: Name of the CLIP vision model
            projector_dim: Dimension of the projection layer
            freeze_vit: Whether to freeze the ViT backbone
            device: Target device for the model
        """
        super().__init__()
        
        # Single vision encoder for processing individual series
        self.vision_encoder = VisionEncoder(model_name, projector_dim, freeze_vit, device)
        
        # Store dimensions
        self.projector_dim = projector_dim
    
    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """
        Forward pass for multiple variate time series
        
        Args:
            images: Input images of shape [B, N, 3, H, W]
                where N is the number of variables
            
        Returns:
            Vision features of shape [B, N, projector_dim]
        """
        # Ensure input is on the same device as the model
        device = next(self.parameters()).device
        images = images.to(device)
        
        B, N, C, H, W = images.shape
        
        # Reshape to process all images at once
        images_reshaped = images.view(B * N, C, H, W)  # [B*N, 3, H, W]
        
        # Process with vision encoder
        features = self.vision_encoder(images_reshaped)  # [B*N, projector_dim]
        
        # Reshape back
        features = features.view(B, N, self.projector_dim)  # [B, N, projector_dim]
        
        return features


if __name__ == "__main__":
    # Example usage
    B, N, H, W = 2, 3, 224, 224
    projector_dim = 512
    
    # Create sample images
    images = torch.randn(B, N, 3, H, W)
    
    # Create multi-variate vision encoder
    encoder = MultiVariateVisionEncoder(
        model_name="openai/clip-vit-base-patch32",
        projector_dim=projector_dim,
        freeze_vit=True
    )
    
    # Forward pass
    with torch.no_grad():
        features = encoder(images)
    
    print(f"Input shape: {images.shape}")
    print(f"Output shape: {features.shape}")