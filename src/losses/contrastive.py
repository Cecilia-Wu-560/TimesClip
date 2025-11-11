"""
Contrastive Losses for TimesCLIP
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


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
        
        # Compute loss for each variable
        total_loss = 0.0
        for i in range(N):
            vi = vision_features[:, i, :]  # [B, D]
            ti = text_features[:, i, :]    # [B, D]
            
            # Compute logits
            logits = torch.matmul(vi, ti.t()) / self.temperature  # [B, B]
            
            # Labels for positive pairs
            labels = torch.arange(B, device=logits.device)
            
            # Compute InfoNCE loss in both directions
            loss_v2t = F.cross_entropy(logits, labels)
            loss_t2v = F.cross_entropy(logits.t(), labels)
            
            # Add to total loss
            total_loss += (loss_v2t + loss_t2v) / 2.0
        
        # Average over variables
        total_loss = total_loss / N
        
        return total_loss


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
        
        # Compute logits
        logits = torch.matmul(vision_flat, text_flat.t()) / self.temperature  # [B*N, B*N]
        
        # Labels for positive pairs
        labels = torch.arange(B * N, device=logits.device)
        
        # Compute InfoNCE loss in both directions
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