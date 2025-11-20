"""
Forecasting Generator for TimesCLIP
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class ForecastGenerator(nn.Module):
    """
    Forecasting Generator that predicts future time series values
    """
    def __init__(self, d_model: int, pred_len: int, dropout: float = 0.1):
        """
        Args:
            d_model: Dimension of the model
            pred_len: Length of prediction horizon
            dropout: Dropout rate
        """
        super().__init__()
        self.d_model = d_model
        self.pred_len = pred_len
        
        # Transformer decoder layers for forecasting
        self.decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=8,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            batch_first=True
        )
        self.transformer_decoder = nn.TransformerDecoder(self.decoder_layer, num_layers=2)
        
        # Positional encoding for prediction steps
        self.pos_encoding = nn.Parameter(torch.randn(pred_len, d_model))
        
        # Output projection to predict time series values
        self.output_projection = nn.Linear(d_model, 1)
        
    def forward(self, encoded_features: torch.Tensor, memory: torch.Tensor = None) -> torch.Tensor:
        """
        Generate future time series predictions
        
        Args:
            encoded_features: Encoded features from the multimodal encoder of shape [B, N, D]
            memory: Optional memory for transformer decoder of shape [B, S, D]
            
        Returns:
            Predictions of shape [B, N, pred_len]
        """
        B, N, D = encoded_features.shape
        
        # If no memory provided, use encoded features as memory
        if memory is None:
            memory = encoded_features
            
        # Create target sequence with positional encoding
        # Initialize with zeros or learned embeddings
        tgt = torch.zeros(B, self.pred_len, D, device=encoded_features.device)
        tgt = tgt + self.pos_encoding.unsqueeze(0)  # [1, pred_len, D]
        
        # Apply transformer decoder
        # Memory: [B, N, D], tgt: [B, pred_len, D]
        decoded = self.transformer_decoder(tgt, memory)  # [B, pred_len, D]
        
        # Project to prediction space
        predictions = self.output_projection(decoded)  # [B, pred_len, 1]
        
        # Reshape to [B, N, pred_len]
        predictions = predictions.squeeze(-1).unsqueeze(1).repeat(1, N, 1)
        
        return predictions


class MultivariateForecastGenerator(nn.Module):
    """
    Forecasting Generator for multivariate time series
    """
    def __init__(self, d_model: int, pred_len: int, n_vars: int = 10, dropout: float = 0.1):
        """
        Args:
            d_model: Dimension of the model
            pred_len: Length of prediction horizon
            n_vars: Maximum number of variables (default 10, will adapt to input)
            dropout: Dropout rate
        """
        super().__init__()
        self.d_model = d_model
        self.pred_len = pred_len
        self.n_vars = n_vars
        
        # Use a single generator that can handle any number of variables
        # This is more flexible than separate generators for each variable
        self.generator = ForecastGenerator(d_model, pred_len, dropout)
        
        # Cross-variable attention to capture dependencies
        self.cross_var_attention = nn.MultiheadAttention(
            d_model, 
            num_heads=8, 
            dropout=dropout, 
            batch_first=True
        )
        
        # Layer normalization
        self.layer_norm = nn.LayerNorm(d_model)
        
    def forward(self, encoded_features: torch.Tensor) -> torch.Tensor:
        """
        Generate future multivariate time series predictions
        
        Args:
            encoded_features: Encoded features of shape [B, N, D]
            
        Returns:
            Predictions of shape [B, N, pred_len]
        """
        B, N, D = encoded_features.shape
        
        # Apply cross-variable attention
        attended_features, _ = self.cross_var_attention(
            encoded_features, encoded_features, encoded_features
        )
        attended_features = self.layer_norm(encoded_features + attended_features)
        
        # Generate predictions for each variable using the same generator
        predictions = []
        for i in range(N):
            # Apply generator to each variable
            var_pred = self.generator(attended_features[:, i:i+1, :])  # [B, 1, pred_len]
            predictions.append(var_pred)
        
        # Combine predictions
        predictions = torch.cat(predictions, dim=1)  # [B, N, pred_len]
        
        return predictions


class DirectForecastGenerator(nn.Module):
    """
    Direct forecasting generator that directly maps encoded features to predictions
    """
    def __init__(self, d_model: int, pred_len: int, hidden_dim: int = None):
        """
        Args:
            d_model: Dimension of the model
            pred_len: Length of prediction horizon
            hidden_dim: Hidden dimension for MLP
        """
        super().__init__()
        self.d_model = d_model
        self.pred_len = pred_len
        
        if hidden_dim is None:
            hidden_dim = d_model * 4  # 增加隐藏层维度以增强表达能力
            
        # 增强的MLP架构，增加层数和表达能力
        self.mlp = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.2),
            
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.2),
            
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(0.1),
            
            nn.Linear(hidden_dim // 2, hidden_dim // 4),
            nn.LayerNorm(hidden_dim // 4),
            nn.GELU(),
            nn.Dropout(0.1),
            
            nn.Linear(hidden_dim // 4, pred_len)
        )
        
        # 初始化权重以增加输出范围
        self._initialize_weights()
        
    def _initialize_weights(self):
        """初始化权重以增加输出范围"""
        for module in self.mlp:
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight, gain=2.0)  # 增加增益以扩大输出范围
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
        
    def forward(self, encoded_features: torch.Tensor) -> torch.Tensor:
        """
        Directly generate future time series predictions
        
        Args:
            encoded_features: Encoded features of shape [B, N, D]
            
        Returns:
            Predictions of shape [B, N, pred_len]
        """
        B, N, D = encoded_features.shape
        
        # Apply MLP to each variable
        predictions = self.mlp(encoded_features)  # [B, N, pred_len]
        
        return predictions


def create_forecast_generator(generator_type: str, **kwargs) -> nn.Module:
    """
    Factory function to create forecast generator
    
    Args:
        generator_type: Type of generator ("transformer", "multivariate", "direct")
        **kwargs: Arguments for the generator constructor
        
    Returns:
        Forecast generator module
    """
    if generator_type == "transformer":
        return ForecastGenerator(**kwargs)
    elif generator_type == "multivariate":
        return MultivariateForecastGenerator(**kwargs)
    elif generator_type == "direct":
        return DirectForecastGenerator(**kwargs)
    else:
        raise ValueError(f"Unknown generator type: {generator_type}")


if __name__ == "__main__":
    # Example usage
    B, N, D, pred_len = 4, 3, 512, 10
    
    # Create sample encoded features
    encoded_features = torch.randn(B, N, D)
    
    # Test Transformer generator
    transformer_gen = ForecastGenerator(d_model=D, pred_len=pred_len)
    predictions = transformer_gen(encoded_features)
    print(f"Transformer generator predictions shape: {predictions.shape}")
    
    # Test Multivariate generator
    multivariate_gen = MultivariateForecastGenerator(d_model=D, pred_len=pred_len, n_vars=N)
    mv_predictions = multivariate_gen(encoded_features)
    print(f"Multivariate generator predictions shape: {mv_predictions.shape}")
    
    # Test Direct generator
    direct_gen = DirectForecastGenerator(d_model=D, pred_len=pred_len)
    direct_predictions = direct_gen(encoded_features)
    print(f"Direct generator predictions shape: {direct_predictions.shape}")