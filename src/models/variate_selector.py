"""
Variate Selector for TimesCLIP
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

#交叉注意力变量选择器
class CrossAttentionVariateSelector(nn.Module):
    """
    Variate Selector using Cross-Attention mechanism
    """
    def __init__(self, d_model: int, nhead: int, num_layers: int = 1, dropout: float = 0.1):
        """
        Args:
            d_model: Dimension of the model
            nhead: Number of attention heads
            num_layers: Number of attention layers
            dropout: Dropout rate
        """
        super().__init__()
        self.d_model = d_model
        self.nhead = nhead
        
        # Cross-attention layers
        self.cross_attention_layers = nn.ModuleList([
            nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
            for _ in range(num_layers)
        ])
        
        # Layer normalization
        self.layer_norms = nn.ModuleList([
            nn.LayerNorm(d_model) for _ in range(num_layers)
        ])
        
        # Final projection to compute selection weights
        self.weight_projection = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.ReLU(),
            nn.Linear(d_model // 2, 1),
            nn.Softmax(dim=1)  # Softmax over variables
        )
        
    def forward(self, vision_features: torch.Tensor, text_features: torch.Tensor) -> tuple:
        """
        Select important variables using cross-attention
        
        Args:
            vision_features: Vision features of shape [B, N, D]
            text_features: Text features of shape [B, N, D]
            
        Returns:
            Tuple of (selected_vision_features, selected_text_features, selection_weights)
        """
        B, N, D = vision_features.shape
        
        # Apply cross-attention layers
        vision_attn = vision_features
        text_attn = text_features
        
        for cross_attn, layer_norm in zip(self.cross_attention_layers, self.layer_norms):
            # Vision attends to text
            vision_updated, _ = cross_attn(vision_attn, text_attn, text_attn)
            vision_attn = layer_norm(vision_attn + vision_updated)
            
            # Text attends to vision
            text_updated, _ = cross_attn(text_attn, vision_attn, vision_attn)
            text_attn = layer_norm(text_attn + text_updated)
        
        # Compute selection weights
        # We can use either vision or text features, or their combination
        combined_features = vision_attn + text_attn  # [B, N, D]
        selection_weights = self.weight_projection(combined_features)  # [B, N, 1]
        
        # Apply selection weights
        selected_vision = vision_features * selection_weights  # [B, N, D]
        selected_text = text_features * selection_weights    # [B, N, D]
        
        return selected_vision, selected_text, selection_weights


class GatedVariateSelector(nn.Module):
    """
    Variate Selector using Gated mechanism
    """
    def __init__(self, d_model: int, hidden_dim: int = None):
        """
        Args:
            d_model: Dimension of the model
            hidden_dim: Hidden dimension for gating network
        """
        super().__init__()
        self.d_model = d_model
        if hidden_dim is None:
            hidden_dim = d_model // 2
            
        # Gating network
        self.gate_network = nn.Sequential(
            nn.Linear(d_model * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, d_model),
            nn.Sigmoid()
        )
        
        # Weight computation for variable selection
        self.weight_projection = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.ReLU(),
            nn.Linear(d_model // 2, 1),
            nn.Softmax(dim=1)  # Softmax over variables
        )
        
    def forward(self, vision_features: torch.Tensor, text_features: torch.Tensor) -> tuple:
        """
        Select important variables using gated mechanism
        
        Args:
            vision_features: Vision features of shape [B, N, D]
            text_features: Text features of shape [B, N, D]
            
        Returns:
            Tuple of (selected_vision_features, selected_text_features, selection_weights)
        """
        B, N, D = vision_features.shape
        
        # Concatenate features for gating
        concat_features = torch.cat([vision_features, text_features], dim=-1)  # [B, N, 2*D]
        
        # Compute gate values
        gates = self.gate_network(concat_features)  # [B, N, D]
        
        # Apply gating to features
        gated_vision = vision_features * gates
        gated_text = text_features * gates
        
        # Compute selection weights
        combined_features = gated_vision + gated_text  # [B, N, D]
        selection_weights = self.weight_projection(combined_features)  # [B, N, 1]
        
        # Apply selection weights
        selected_vision = vision_features * selection_weights  # [B, N, D]
        selected_text = text_features * selection_weights    # [B, N, D]
        
        return selected_vision, selected_text, selection_weights


def create_variate_selector(selector_type: str, **kwargs) -> nn.Module:
    """
    Factory function to create variate selector
    
    Args:
        selector_type: Type of selector ("cross_attention" or "gated")
        **kwargs: Arguments for the selector constructor
        
    Returns:
        Variate selector module
    """
    if selector_type == "cross_attention":
        return CrossAttentionVariateSelector(**kwargs)
    elif selector_type == "gated":
        return GatedVariateSelector(**kwargs)
    else:
        raise ValueError(f"Unknown selector type: {selector_type}")


if __name__ == "__main__":
    # Example usage
    B, N, D = 4, 3, 512
    
    # Create sample features
    vision_features = torch.randn(B, N, D)
    text_features = torch.randn(B, N, D)
    
    # Test Cross-Attention selector
    selector = CrossAttentionVariateSelector(d_model=D, nhead=8, num_layers=2)
    selected_vision, selected_text, weights = selector(vision_features, text_features)
    
    print(f"Original vision features shape: {vision_features.shape}")
    print(f"Selected vision features shape: {selected_vision.shape}")
    print(f"Selection weights shape: {weights.shape}")
    print(f"Selection weights sum: {weights.sum(dim=1)}")  # Should sum to 1 along variable dimension
    
    # Test Gated selector
    gated_selector = GatedVariateSelector(d_model=D)
    g_selected_vision, g_selected_text, g_weights = gated_selector(vision_features, text_features)
    
    print(f"Gated selector - Selected vision features shape: {g_selected_vision.shape}")
    print(f"Gated selector - Selection weights shape: {g_weights.shape}")