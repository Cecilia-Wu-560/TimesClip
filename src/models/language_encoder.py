"""
Language Encoder for TimesCLIP based on CLIP Text Model
"""
import torch
import torch.nn as nn
import os
from transformers import CLIPTextModel, CLIPTextConfig
from typing import Optional, Tuple
from ..utils.model_manager import get_cached_text_model


class LanguageEncoder(nn.Module):
    """
    Language Encoder that processes time series patches with a text-like encoder
    """
    def __init__(self,
                 model_name: str = "openai/clip-vit-base-patch32",
                 projector_dim: int = 512,
                 patch_len: int = 16,
                 fine_tune_layers: int = 2,
                 freeze_text: bool = True):
        """
        Args:
            model_name: Name of the CLIP text model
            projector_dim: Dimension of the token embedding layer
            patch_len: Length of each time series patch
            fine_tune_layers: Number of final layers to fine-tune
            freeze_text: Whether to freeze the text encoder
        """
        super().__init__()
        
        # Load pre-trained CLIP text model using cache manager
        self.text_encoder = get_cached_text_model(model_name, freeze_text, device=None)
        
        # Replace token embedding layer with a linear layer for continuous embeddings
        self.text_encoder.text_model.embeddings.token_embedding = nn.Linear(patch_len, projector_dim)
        
        # Add learnable CLS token embedding
        self.cls_token = nn.Parameter(torch.randn(1, 1, projector_dim) * 0.02)
        
        # Add learnable positional embeddings
        # We need to determine the maximum sequence length
        max_seq_len = 512  # This should be enough for most cases
        self.positional_embedding = nn.Parameter(torch.randn(1, max_seq_len, projector_dim))
        
        # Freeze all parameters except the last few layers
        self._freeze_except_last_layers(fine_tune_layers)
        
        # Store dimensions
        self.projector_dim = projector_dim
        self.patch_len = patch_len
        self.fine_tune_layers = fine_tune_layers
    
    def _freeze_except_last_layers(self, fine_tune_layers: int):
        """
        Freeze all parameters except the last few layers
        
        Args:
            fine_tune_layers: Number of final layers to fine-tune
        """
        # Freeze all parameters first
        for param in self.text_encoder.parameters():
            param.requires_grad = False
        
        # Unfreeze the last few layers
        if fine_tune_layers > 0:
            # Get the total number of layers
            total_layers = len(self.text_encoder.text_model.encoder.layers)
            
            # Unfreeze the last fine_tune_layers
            for i in range(total_layers - fine_tune_layers, total_layers):
                for param in self.text_encoder.text_model.encoder.layers[i].parameters():
                    param.requires_grad = True
    
    def forward(self, patches: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass through the language encoder
        
        Args:
            patches: Input patches of shape [B, M, patch_len]
                where M is the number of patches
            
        Returns:
            Tuple of:
                - CLS token features of shape [B, projector_dim]
                - All token features of shape [B, M+1, projector_dim]
        """
        # Ensure input is on the same device as the model
        device = next(self.parameters()).device
        patches = patches.to(device)
        
        B, M, _ = patches.shape
        
        # Convert patches to embeddings
        token_embeddings = self.text_encoder.text_model.embeddings.token_embedding(patches)  # [B, M, projector_dim]
        
        # Add CLS token
        cls_tokens = self.cls_token.expand(B, -1, -1)  # [B, 1, projector_dim]
        embeddings = torch.cat([cls_tokens, token_embeddings], dim=1)  # [B, M+1, projector_dim]
        
        # Add positional embeddings
        embeddings = embeddings + self.positional_embedding[:, :M+1, :]  # [B, M+1, projector_dim]
        
        # Process with text encoder
        # Directly call the text model components since CLIPTextModel doesn't accept inputs_embeds directly
        encoder_outputs = self.text_encoder.text_model.encoder(
            inputs_embeds=embeddings,
            output_attentions=False,
            output_hidden_states=False,
            return_dict=True
        )
        hidden_states = encoder_outputs.last_hidden_state  # [B, M+1, projector_dim]
        
        # Apply final layer norm
        hidden_states = self.text_encoder.text_model.final_layer_norm(hidden_states)
        
        # Get CLS token (first token)
        cls_features = hidden_states[:, 0, :]  # [B, projector_dim]
        
        return cls_features, hidden_states


class MultiVariateLanguageEncoder(nn.Module):
    """
    Language Encoder for multiple variate time series
    """
    def __init__(self,
                 model_name: str = "openai/clip-vit-base-patch32",
                 projector_dim: int = 512,
                 patch_len: int = 16,
                 fine_tune_layers: int = 2,
                 freeze_text: bool = True):
        """
        Args:
            model_name: Name of the CLIP text model
            projector_dim: Dimension of the token embedding layer
            patch_len: Length of each time series patch
            fine_tune_layers: Number of final layers to fine-tune
            freeze_text: Whether to freeze the text encoder
        """
        super().__init__()
        
        # Single language encoder for processing individual series
        self.language_encoder = LanguageEncoder(
            model_name, projector_dim, patch_len, fine_tune_layers, freeze_text
        )
        
        # Store dimensions
        self.projector_dim = projector_dim
    
    def forward(self, patches: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass for multiple variate time series
        
        Args:
            patches: Input patches of shape [B, N, M, patch_len]
                where N is the number of variables and M is the number of patches
            
        Returns:
            Tuple of:
                - CLS token features of shape [B, N, projector_dim]
                - All token features of shape [B, N, M+1, projector_dim]
        """
        # Ensure input is on the same device as the model
        device = next(self.parameters()).device
        patches = patches.to(device)
        
        B, N, M, patch_len = patches.shape
        
        # Reshape to process all series at once
        patches_reshaped = patches.view(B * N, M, patch_len)  # [B*N, M, patch_len]
        
        # Process with language encoder
        cls_features, all_features = self.language_encoder(patches_reshaped)
        # cls_features: [B*N, projector_dim]
        # all_features: [B*N, M+1, projector_dim]
        
        # Reshape back
        cls_features = cls_features.view(B, N, self.projector_dim)  # [B, N, projector_dim]
        all_features = all_features.view(B, N, M+1, self.projector_dim)  # [B, N, M+1, projector_dim]
        
        return cls_features, all_features


if __name__ == "__main__":
    # Example usage
    B, N, M, patch_len = 2, 3, 12, 16
    projector_dim = 512
    
    # Create sample patches
    patches = torch.randn(B, N, M, patch_len)
    
    # Create multi-variate language encoder
    encoder = MultiVariateLanguageEncoder(
        model_name="openai/clip-vit-base-patch32",
        projector_dim=projector_dim,
        patch_len=patch_len,
        fine_tune_layers=2
    )
    
    # Forward pass
    cls_features, all_features = encoder(patches)
    
    print(f"Input shape: {patches.shape}")
    print(f"CLS features shape: {cls_features.shape}")
    print(f"All features shape: {all_features.shape}")