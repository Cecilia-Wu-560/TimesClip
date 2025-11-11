"""
Training and Evaluation Engine for TimesCLIP
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
from typing import Dict, Any, Optional
from tqdm import tqdm
import logging
import os

from ..models.timesclip import create_timesclip_model
from ..utils.metrics import mse, mae, smape


class TimesCLIPTrainer:
    """
    Training and evaluation engine for TimesCLIP model
    """
    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        test_loader: DataLoader,
        config: Dict[str, Any],
        device: torch.device
    ):
        """
        Args:
            model: TimesCLIP model
            train_loader: Training data loader
            val_loader: Validation data loader
            test_loader: Test data loader
            config: Configuration dictionary
            device: Device to run training on
        """
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader
        self.config = config
        self.device = device
        
        # Training parameters
        self.learning_rate = config.get("learning_rate", 1e-4)
        self.weight_decay = config.get("weight_decay", 1e-5)
        self.num_epochs = config.get("num_epochs", 100)
        self.patience = config.get("patience", 10)
        self.save_dir = config.get("save_dir", "./checkpoints")
        
        # Setup optimizer
        self.optimizer = optim.AdamW(
            self.model.parameters(),
            lr=self.learning_rate,
            weight_decay=self.weight_decay
        )
        
        # Setup scheduler
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode='min',
            patience=3,
            factor=0.5,
            verbose=True
        )
        
        # Setup logging
        self.logger = self._setup_logger()
        
        # Create save directory
        os.makedirs(self.save_dir, exist_ok=True)
        
        # Best metrics tracking
        self.best_val_loss = float('inf')
        self.best_epoch = 0
        self.patience_counter = 0
        
    def _setup_logger(self) -> logging.Logger:
        """Setup logger for training"""
        logger = logging.getLogger("TimesCLIPTrainer")
        logger.setLevel(logging.INFO)
        
        # Create console handler
        ch = logging.StreamHandler()
        ch.setLevel(logging.INFO)
        
        # Create formatter
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
        ch.setFormatter(formatter)
        
        # Add handler to logger
        if not logger.handlers:
            logger.addHandler(ch)
            
        return logger
    
    def train_epoch(self) -> Dict[str, float]:
        """
        Train for one epoch
        
        Returns:
            Dictionary containing epoch metrics
        """
        self.model.train()
        total_loss = 0.0
        total_forecast_loss = 0.0
        total_contrastive_loss = 0.0
        num_batches = len(self.train_loader)
        
        progress_bar = tqdm(self.train_loader, desc="Training")
        
        for batch_idx, batch in enumerate(progress_bar):
            # Extract data and targets from batch dictionary
            if isinstance(batch, dict):
                # For TimesCLIP, we need to pass the original data (not normalized) to the model
                # The model will handle normalization internally
                data = batch['x'].to(self.device)       # [B, N, L] or [N, L] - Original data
                data_norm = batch['x_norm'].to(self.device)  # [B, N, L] or [N, L] - Normalized data
                targets = batch['y'].to(self.device)    # [B, N, pred_len] or [N, pred_len]
            else:
                # Original format
                data, targets = batch
                data = data.to(self.device)
                targets = targets.to(self.device)
                data_norm = data  # Fallback to using data as normalized data
            
            # Zero gradients
            self.optimizer.zero_grad()
            
            # Forward pass - TimesCLIP expects original data, not normalized data
            loss_dict = self.model.compute_loss(data, targets)
            loss = loss_dict["total_loss"]
            forecast_loss = loss_dict["forecast_loss"]
            contrastive_loss = loss_dict["contrastive_loss"]
            
            # Backward pass
            loss.backward()
            
            # Clip gradients
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            
            # Update weights
            self.optimizer.step()
            
            # Accumulate losses
            total_loss += loss.item()
            total_forecast_loss += forecast_loss.item()
            total_contrastive_loss += contrastive_loss.item()
            
            # Update progress bar
            progress_bar.set_postfix({
                'Loss': f'{loss.item():.4f}',
                'F-Loss': f'{forecast_loss.item():.4f}',
                'C-Loss': f'{contrastive_loss.item():.4f}'
            })
        
        # Calculate average losses
        avg_loss = total_loss / num_batches
        avg_forecast_loss = total_forecast_loss / num_batches
        avg_contrastive_loss = total_contrastive_loss / num_batches
        
        return {
            "loss": avg_loss,
            "forecast_loss": avg_forecast_loss,
            "contrastive_loss": avg_contrastive_loss
        }
    
    @torch.no_grad()
    def evaluate(self, data_loader: DataLoader) -> Dict[str, float]:
        """
        Evaluate model on given data loader
        
        Args:
            data_loader: Data loader for evaluation
            
        Returns:
            Dictionary containing evaluation metrics
        """
        self.model.eval()
        total_loss = 0.0
        total_forecast_loss = 0.0
        total_contrastive_loss = 0.0
        all_predictions = []
        all_targets = []
        
        num_batches = len(data_loader)
        
        for batch in tqdm(data_loader, desc="Evaluating"):
            # Extract data and targets from batch dictionary
            if isinstance(batch, dict):
                # For TimesCLIP, we need to pass the original data (not normalized) to the model
                # The model will handle normalization internally
                data = batch['x'].to(self.device)       # [B, N, L] or [N, L] - Original data
                data_norm = batch['x_norm'].to(self.device)  # [B, N, L] or [N, L] - Normalized data
                targets = batch['y'].to(self.device)    # [B, N, pred_len] or [N, pred_len]
            else:
                # Original format
                data, targets = batch
                data = data.to(self.device)
                targets = targets.to(self.device)
                data_norm = data  # Fallback to using data as normalized data
            
            # Forward pass - TimesCLIP expects original data, not normalized data
            loss_dict = self.model.compute_loss(data, targets)
            loss = loss_dict["total_loss"]
            forecast_loss = loss_dict["forecast_loss"]
            contrastive_loss = loss_dict["contrastive_loss"]
            
            # Accumulate losses
            total_loss += loss.item()
            total_forecast_loss += forecast_loss.item()
            total_contrastive_loss += contrastive_loss.item()
            
            # Get predictions for metric calculation
            output = self.model(data)
            predictions = output["predictions"]
            
            # Store predictions and targets
            all_predictions.append(predictions.cpu())
            all_targets.append(targets.cpu())
        
        # Calculate average losses
        avg_loss = total_loss / num_batches
        avg_forecast_loss = total_forecast_loss / num_batches
        avg_contrastive_loss = total_contrastive_loss / num_batches
        
        # Concatenate all predictions and targets
        all_predictions = torch.cat(all_predictions, dim=0)  # [Total, N, pred_len]
        all_targets = torch.cat(all_targets, dim=0)         # [Total, N, pred_len]
        
        # Calculate metrics
        mse_score = mse(all_predictions, all_targets)
        mae_score = mae(all_predictions, all_targets)
        smape_score = smape(all_predictions, all_targets)
        
        return {
            "loss": avg_loss,
            "forecast_loss": avg_forecast_loss,
            "contrastive_loss": avg_contrastive_loss,
            "mse": mse_score,
            "mae": mae_score,
            "smape": smape_score
        }
    
    def train(self) -> Dict[str, Any]:
        """
        Train the model for specified number of epochs
        
        Returns:
            Dictionary containing training history and best model path
        """
        self.logger.info("Starting training...")
        
        history = {
            "train_losses": [],
            "val_losses": [],
            "val_metrics": []
        }
        
        for epoch in range(self.num_epochs):
            self.logger.info(f"Epoch {epoch+1}/{self.num_epochs}")
            
            # Train for one epoch
            train_metrics = self.train_epoch()
            history["train_losses"].append(train_metrics["loss"])
            
            # Validate
            val_metrics = self.evaluate(self.val_loader)
            history["val_losses"].append(val_metrics["loss"])
            history["val_metrics"].append(val_metrics)
            
            # Log metrics
            self.logger.info(
                f"Train Loss: {train_metrics['loss']:.4f}, "
                f"Val Loss: {val_metrics['loss']:.4f}, "
                f"MSE: {val_metrics['mse']:.4f}, "
                f"MAE: {val_metrics['mae']:.4f}"
            )
            
            # Step scheduler
            self.scheduler.step(val_metrics["loss"])
            
            # Check for improvement
            if val_metrics["loss"] < self.best_val_loss:
                self.best_val_loss = val_metrics["loss"]
                self.best_epoch = epoch
                self.patience_counter = 0
                
                # Save best model
                best_model_path = os.path.join(
                    self.save_dir, 
                    f"timesclip_best_epoch_{epoch+1}.pth"
                )
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'val_loss': val_metrics["loss"],
                }, best_model_path)
                
                self.logger.info(f"Saved best model to {best_model_path}")
            else:
                self.patience_counter += 1
                
            # Early stopping
            if self.patience_counter >= self.patience:
                self.logger.info(f"Early stopping at epoch {epoch+1}")
                break
        
        # Load best model for final evaluation
        self.logger.info("Training completed. Evaluating on test set...")
        test_metrics = self.evaluate(self.test_loader)
        
        self.logger.info(
            f"Test Metrics - Loss: {test_metrics['loss']:.4f}, "
            f"MSE: {test_metrics['mse']:.4f}, "
            f"MAE: {test_metrics['mae']:.4f}, "
            f"SMAPE: {test_metrics['smape']:.4f}"
        )
        
        return {
            "history": history,
            "test_metrics": test_metrics,
            "best_model_path": os.path.join(
                self.save_dir, 
                f"timesclip_best_epoch_{self.best_epoch+1}.pth"
            )
        }
    
    def load_checkpoint(self, checkpoint_path: str):
        """
        Load model checkpoint
        
        Args:
            checkpoint_path: Path to checkpoint file
        """
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.logger.info(f"Loaded checkpoint from {checkpoint_path}")


def create_trainer(
    config: Dict[str, Any],
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
    device: torch.device
) -> TimesCLIPTrainer:
    """
    Factory function to create TimesCLIP trainer
    
    Args:
        config: Configuration dictionary
        train_loader: Training data loader
        val_loader: Validation data loader
        test_loader: Test data loader
        device: Device to run training on
        
    Returns:
        TimesCLIPTrainer instance
    """
    # Create model
    model = create_timesclip_model(config)
    
    # Create trainer
    trainer = TimesCLIPTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        config=config,
        device=device
    )
    
    return trainer


if __name__ == "__main__":
    # This is just an example of how to use the trainer
    # Actual usage would require proper data loaders
    print("TimesCLIP Trainer module created successfully.")
    print("To use this trainer, you need to:")
    print("1. Create data loaders for train/val/test sets")
    print("2. Configure the model parameters")
    print("3. Create the trainer using create_trainer()")
    print("4. Call trainer.train() to start training")