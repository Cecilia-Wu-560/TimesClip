"""
TimesCLIP: Teaching Time Series to See and Speak
Complete Model Implementation
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from typing import Optional, Tuple

# Import all modules
from .vision_encoder import MultiVariateVisionEncoder
from .language_encoder import MultiVariateLanguageEncoder
from .variate_selector import create_variate_selector
from .generator import create_forecast_generator
from ..losses.contrastive import compute_info_nce_loss
from ..preprocess.visualize import time_series_to_image


class TimesCLIP(nn.Module):
    """
    Complete TimesCLIP model implementation
    """
    def __init__(
        self,
        seq_len: int,
        pred_len: int,
        patch_len: int,
        d_model: int = 512,
        nhead: int = 8,
        num_layers: int = 6,
        dropout: float = 0.1,
        use_variate_selector: bool = True,
        variate_selector_type: str = "cross_attention",
        generator_type: str = "transformer",
        contrastive_loss_mode: str = "bidirectional",
        vit_model_name: str = "openai/clip-vit-base-patch32",
        text_model_name: str = "openai/clip-vit-base-patch32",
        device: Optional[torch.device] = None
    ):
        """
        Args:
            seq_len: Input sequence length
            pred_len: Prediction horizon
            patch_len: Length of each patch
            d_model: Dimension of the model
            nhead: Number of attention heads
            num_layers: Number of transformer layers
            dropout: Dropout rate
            use_variate_selector: Whether to use variate selector
            variate_selector_type: Type of variate selector
            generator_type: Type of forecast generator
            contrastive_loss_mode: Mode for contrastive loss
        """
        super().__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.patch_len = patch_len
        self.d_model = d_model
        self.use_variate_selector = use_variate_selector
        self.contrastive_loss_mode = contrastive_loss_mode
        
        # Vision encoder
        self.vision_encoder = MultiVariateVisionEncoder(
            model_name=vit_model_name,
            projector_dim=d_model,
            freeze_vit=False,  # Allow training of vision encoder for contrastive learning
            device=device
        )
        
        # Language encoder
        self.language_encoder = MultiVariateLanguageEncoder(
            model_name=text_model_name,
            projector_dim=d_model,
            patch_len=patch_len,
            fine_tune_layers=2,
            freeze_text=False  # Allow training of language encoder for contrastive learning
        )
        
        # Variate selector
        if use_variate_selector:
            if variate_selector_type == "cross_attention":
                self.variate_selector = create_variate_selector(
                    "cross_attention",
                    d_model=d_model,
                    nhead=nhead,
                    num_layers=2,
                    dropout=dropout
                )
            elif variate_selector_type == "gated":
                self.variate_selector = create_variate_selector(
                    "gated",
                    d_model=d_model
                )
            else:
                raise ValueError(f"Unknown variate selector type: {variate_selector_type}")
        
        # Forecast generator
        # Prepare generator kwargs based on generator type
        generator_kwargs = {
            "d_model": d_model,
            "pred_len": pred_len
        }
        
        # Add n_vars only for multivariate generator
        # Note: n_vars should be the actual number of variables in the data, not patches
        # This will be set dynamically during forward pass based on input shape
        if generator_type == "multivariate":
            # We'll set n_vars dynamically based on input data
            # For now, use a placeholder that will be updated
            generator_kwargs["n_vars"] = 10  # Reasonable default, will be updated
            
        self.forecast_generator = create_forecast_generator(
            generator_type,
            **generator_kwargs
        )
        
        # Feature fusion layer
        self.fusion_layer = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.LayerNorm(d_model)
        )
        
    def forward(
        self, 
        x: torch.Tensor,
        return_features: bool = False
    ) -> dict:
        """
        Forward pass of TimesCLIP
        
        Args:
            x: Input time series of shape [B, N, L] where B is batch size, 
               N is number of variables, L is sequence length
            return_features: Whether to return intermediate features
            
        Returns:
            Dictionary containing predictions and optionally features
        """
        # Ensure input is on the same device as the model
        device = next(self.parameters()).device
        x = x.to(device)
        
        B, N, L = x.shape
        
        # Convert time series to images for vision encoder
        # Reshape to [B*N, L] for processing
        x_reshaped = x.view(B * N, L)
        
        # Convert to images
        images = time_series_to_image(x_reshaped, color=0, window=64, size=(224, 224))  # [B*N, 3, 224, 224]
        
        # Ensure images are on the same device as the model
        images = images.to(device)
        
        # Reshape images to [B, N, 3, 224, 224] for multi-variate vision encoder
        images = images.view(B, N, 3, 224, 224)
        
        # Encode with vision encoder
        vision_features = self.vision_encoder(images)  # [B, N, D]
        
        # Convert time series to patches for language encoder
        # x shape: [B, N, L]
        B, N, L = x.shape
        patch_len = self.patch_len
        
        # Reshape to [B, N, M, patch_len] where M = L // patch_len
        M = L // patch_len
        x_patches = x[:, :, :M * patch_len].view(B, N, M, patch_len)
        
        # Encode with language encoder
        text_features, _ = self.language_encoder(x_patches)  # [B, N, D]
        
        # Apply variate selector if enabled
        if self.use_variate_selector:
            selected_vision, selected_text, selection_weights = self.variate_selector(
                vision_features, text_features
            )
        else:
            selected_vision, selected_text = vision_features, text_features
            selection_weights = None
            
        # Fuse features
        fused_features = self.fusion_layer(
            torch.cat([selected_vision, selected_text], dim=-1)
        )  # [B, N, D]
        
        # Generate forecasts
        predictions = self.forecast_generator(fused_features)  # [B, N, pred_len]
        
        # Prepare output
        output = {
            "predictions": predictions,
            "vision_features": vision_features,
            "text_features": text_features,
            "fused_features": fused_features
        }
        
        if self.use_variate_selector:
            output["selection_weights"] = selection_weights
            
        if return_features:
            output["all_features"] = {
                "vision": vision_features,
                "text": text_features,
                "fused": fused_features
            }
            
        return output
    
    def compute_loss(
        self,
        x: torch.Tensor,
        targets: torch.Tensor,
        contrastive_weight: float = 0.1
    ) -> dict:
        """
        Compute all losses for TimesCLIP
        
        Args:
            x: Input time series of shape [B, N, L]
            targets: Target time series of shape [B, N, pred_len]
            contrastive_weight: Weight for contrastive loss
            
        Returns:
            Dictionary containing all losses
        """
        # Forward pass
        output = self.forward(x)
        predictions = output["predictions"]
        vision_features = output["vision_features"]
        text_features = output["text_features"]
        
        # Compute forecasting loss (MSE)
        forecast_loss = F.mse_loss(predictions, targets)
        
        # Compute contrastive loss
        contrastive_loss = compute_info_nce_loss(
            vision_features, 
            text_features, 
            mode=self.contrastive_loss_mode
        )
        
        # Apply contrastive weight
        weighted_contrastive_loss = contrastive_loss * contrastive_weight
        
        # Total loss
        total_loss = forecast_loss + weighted_contrastive_loss
        
        return {
            "total_loss": total_loss,
            "forecast_loss": forecast_loss,
            "contrastive_loss": weighted_contrastive_loss,  # Return weighted contrastive loss
            "unweighted_contrastive_loss": contrastive_loss  # Keep unweighted for debugging
        }


def create_timesclip_model(config: dict) -> TimesCLIP:
    """
    Factory function to create TimesCLIP model from config
    
    Args:
        config: Configuration dictionary
        
    Returns:
        TimesCLIP model
    """
    # Get data config
    data_config = config.get("data", {})
    
    # Get model config
    model_config = config.get("model", {})
    
    model = TimesCLIP(
        seq_len=data_config.get("seq_len", 512),
        pred_len=data_config.get("pred_len", 96),
        patch_len=data_config.get("patch_len", 16),
        d_model=model_config.get("d_model", 512),
        nhead=model_config.get("n_heads", 8),  # Note: n_heads in config, nhead in model
        num_layers=model_config.get("num_layers", 6),
        dropout=model_config.get("dropout", 0.1),
        use_variate_selector=model_config.get("use_variate_selector", True),
        variate_selector_type=model_config.get("variate_selector_type", "cross_attention"),
        generator_type=model_config.get("generator_type", "transformer"),
        contrastive_loss_mode=model_config.get("contrastive_loss_mode", "bidirectional"),
        vit_model_name=model_config.get("vit_model", "openai/clip-vit-base-patch32"),
        text_model_name=model_config.get("text_model", "openai/clip-vit-base-patch32")
    )
    
    return model


if __name__ == "__main__":
    # Example usage
    B, N, L, pred_len = 4, 3, 512, 96
    
    # Create sample data
    x = torch.randn(B, N, L)
    targets = torch.randn(B, N, pred_len)
    
    # Create model
    model = TimesCLIP(
        seq_len=L,
        pred_len=pred_len,
        patch_len=16,
        d_model=512,
        nhead=8,
        num_layers=6
    )
    
    # Forward pass
    output = model(x, return_features=True)
    print(f"Predictions shape: {output['predictions'].shape}")
    print(f"Vision features shape: {output['vision_features'].shape}")
    print(f"Text features shape: {output['text_features'].shape}")
    
    # Compute loss
    losses = model.compute_loss(x, targets)
    print(f"Total loss: {losses['total_loss'].item():.4f}")
    print(f"Forecast loss: {losses['forecast_loss'].item():.4f}")
    print(f"Contrastive loss: {losses['contrastive_loss'].item():.4f}")