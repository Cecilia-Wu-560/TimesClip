"""
Contrastive Losses for TimesCLIP
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

#双向InfoNCE损失
class BidirectionalInfoNCE(nn.Module):
    """
    Bidirectional InfoNCE loss for aligning vision and text features
    """
    def __init__(self, temperature: float = 0.07):
        """
        Args:
            temperature: Temperature parameter for the InfoNCE loss
        """
        super().__init__()
        self.temperature = temperature
    
    def forward(self, vision_features: torch.Tensor, text_features: torch.Tensor) -> torch.Tensor:
        """
        Compute bidirectional InfoNCE loss
        
        Args:
            vision_features: Vision features of shape [B, N, D]
            text_features: Text features of shape [B, N, D]
            
        Returns:
            Scalar loss value
        """
        B, N, D = vision_features.shape
        
        # Normalize features
        vision_features = F.normalize(vision_features, dim=-1)
        text_features = F.normalize(text_features, dim=-1)
        
        # Reshape to [B*N, D] for batch-wise contrastive learning
        vision_flat = vision_features.view(B * N, D)  # [B*N, D]
        text_flat = text_features.view(B * N, D)     # [B*N, D]
        
        # Compute similarity matrix
        logits = torch.matmul(vision_flat, text_flat.t()) / self.temperature  # [B*N, B*N]
        
        # Create labels: each vision feature should match its corresponding text feature
        labels = torch.arange(B * N, device=logits.device)
        
        # Compute loss in both directions
        loss_v2t = F.cross_entropy(logits, labels)
        loss_t2v = F.cross_entropy(logits.t(), labels)
        
        # Average the two directions
        total_loss = (loss_v2t + loss_t2v) / 2.0
        
        return total_loss

#变量对齐InfoNCE损失
class VariableAlignedInfoNCE(nn.Module):
    """
    InfoNCE loss that aligns features across variables
    """
    def __init__(self, temperature: float = 0.07):
        """
        Args:
            temperature: Temperature parameter for the InfoNCE loss
        """
        super().__init__()
        self.temperature = temperature
    
    def forward(self, vision_features: torch.Tensor, text_features: torch.Tensor) -> torch.Tensor:
        """
        Compute InfoNCE loss aligning features across variables
        
        Args:
            vision_features: Vision features of shape [B, N, D]
            text_features: Text features of shape [B, N, D]
            
        Returns:
            Scalar loss value
        """
        B, N, D = vision_features.shape
        
        # Normalize features
        vision_features = F.normalize(vision_features, dim=-1)
        text_features = F.normalize(text_features, dim=-1)
        
        # Reshape to [B*N, D]
        vision_flat = vision_features.view(B * N, D)
        text_flat = text_features.view(B * N, D)
        
        # Compute similarity matrix
        logits = torch.matmul(vision_flat, text_flat.t()) / self.temperature  # [B*N, B*N]
        
        # Create labels: each feature should match its corresponding feature
        labels = torch.arange(B * N, device=logits.device)
        
        # Compute loss in both directions using cross_entropy (more stable)
        loss_v2t = F.cross_entropy(logits, labels)
        loss_t2v = F.cross_entropy(logits.t(), labels)
        
        # Return average
        total_loss = (loss_v2t + loss_t2v) / 2.0
        
        return total_loss


def compute_info_nce_loss(vision_features: torch.Tensor, 
                         text_features: torch.Tensor, 
                         temperature: float = 0.07,
                         mode: str = "bidirectional") -> torch.Tensor:
    """
    Compute InfoNCE loss for aligning vision and text features
    
    Args:
        vision_features: Vision features of shape [B, N, D]
        text_features: Text features of shape [B, N, D]
        temperature: Temperature parameter for the InfoNCE loss
        mode: Loss computation mode ("bidirectional" or "variable_aligned")
        
    Returns:
        Scalar loss value
    """
    if mode == "bidirectional":
        loss_fn = BidirectionalInfoNCE(temperature)
    elif mode == "variable_aligned":
        loss_fn = VariableAlignedInfoNCE(temperature)
    else:
        raise ValueError(f"Unknown mode: {mode}")
    
    return loss_fn(vision_features, text_features)


if __name__ == "__main__":
    # Example usage
    B, N, D = 4, 3, 512
    
    # Create sample features
    vision_features = torch.randn(B, N, D)
    text_features = torch.randn(B, N, D)
    
    # Compute bidirectional InfoNCE loss
    loss_fn = BidirectionalInfoNCE(temperature=0.07)
    loss = loss_fn(vision_features, text_features)
    print(f"Bidirectional InfoNCE loss: {loss.item():.4f}")
    
    # Compute variable-aligned InfoNCE loss
    loss_fn2 = VariableAlignedInfoNCE(temperature=0.07)
    loss2 = loss_fn2(vision_features, text_features)
    print(f"Variable-aligned InfoNCE loss: {loss2.item():.4f}")
    
    # Using the functional interface
    loss3 = compute_info_nce_loss(vision_features, text_features, mode="bidirectional")
    print(f"Functional interface loss: {loss3.item():.4f}")