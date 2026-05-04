"""
Training loop and utilities for CNN models.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from typing import Dict, Tuple, List
import time
import os
from pathlib import Path
import json
from tqdm import tqdm
import numpy as np


class ModelTrainer:
    """Handles model training, validation, and checkpoint saving."""

    def __init__(self, model: nn.Module, device: str = 'cuda',
                 checkpoint_dir: str = 'results/models',
                 log_dir: str = 'results/logs'):
        """
        Args:
            model: PyTorch model
            device: Device to train on
            checkpoint_dir: Directory to save checkpoints
            log_dir: Directory to save logs
        """
        self.model = model
        self.device = device
        self.checkpoint_dir = Path(checkpoint_dir)
        self.log_dir = Path(log_dir)

        # Create directories
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.log_dir.mkdir(parents=True, exist_ok=True)

        # Initialize tracking
        self.history = {
            'train_loss': [],
            'train_acc': [],
            'val_loss': [],
            'val_acc': [],
            'learning_rates': []
        }
        self.best_val_acc = 0.0
        self.start_time = None

    def train_epoch(self, train_loader: DataLoader, criterion: nn.Module,
                   optimizer: optim.Optimizer, epoch: int,
                   log_every: int = 10) -> Dict:
        """
        Train for one epoch.

        Args:
            train_loader: Training dataloader
            criterion: Loss function
            optimizer: Optimizer
            epoch: Current epoch number
            log_every: Log frequency

        Returns:
            Dictionary with epoch metrics
        """
        self.model.train()
        total_loss = 0.0
        correct = 0
        total = 0

        pbar = tqdm(train_loader, desc=f'Epoch {epoch} [Train]')

        for batch_idx, (images, labels) in enumerate(pbar):
            images = images.to(self.device)
            labels = labels.to(self.device)

            # Forward pass
            optimizer.zero_grad()
            outputs = self.model(images)
            loss = criterion(outputs, labels)

            # Backward pass
            loss.backward()
            optimizer.step()

            # Update metrics
            total_loss += loss.item()
            _, predicted = outputs.max(1)
            correct += predicted.eq(labels).sum().item()
            total += labels.size(0)

            # Update progress bar
            if (batch_idx + 1) % log_every == 0:
                avg_loss = total_loss / (batch_idx + 1)
                acc = 100.0 * correct / total
                pbar.set_postfix({
                    'loss': f'{avg_loss:.4f}',
                    'acc': f'{acc:.2f}%'
                })

        # Epoch metrics
        avg_loss = total_loss / len(train_loader)
        accuracy = 100.0 * correct / total

        return {
            'loss': avg_loss,
            'accuracy': accuracy,
            'time': time.time() - (self.start_time if self.start_time else time.time())
        }

    def validate(self, val_loader: DataLoader, criterion: nn.Module,
                epoch: int) -> Dict:
        """
        Validate on validation set.

        Args:
            val_loader: Validation dataloader
            criterion: Loss function
            epoch: Current epoch number

        Returns:
            Dictionary with validation metrics
        """
        self.model.eval()
        total_loss = 0.0
        correct = 0
        total = 0

        with torch.no_grad():
            pbar = tqdm(val_loader, desc=f'Epoch {epoch} [Val]')
            for images, labels in pbar:
                images = images.to(self.device)
                labels = labels.to(self.device)

                outputs = self.model(images)
                loss = criterion(outputs, labels)

                total_loss += loss.item()
                _, predicted = outputs.max(1)
                correct += predicted.eq(labels).sum().item()
                total += labels.size(0)

                acc = 100.0 * correct / total
                pbar.set_postfix({'acc': f'{acc:.2f}%'})

        avg_loss = total_loss / len(val_loader)
        accuracy = 100.0 * correct / total

        return {
            'loss': avg_loss,
            'accuracy': accuracy
        }

    def train(self, train_loader: DataLoader, val_loader: DataLoader,
              criterion: nn.Module, optimizer: optim.Optimizer,
              num_epochs: int, early_stopping_patience: int = 10,
              model_name: str = 'model') -> Dict:
        """
        Train model for multiple epochs with early stopping.

        Args:
            train_loader: Training dataloader
            val_loader: Validation dataloader
            criterion: Loss function
            optimizer: Optimizer
            num_epochs: Number of epochs to train
            early_stopping_patience: Patience for early stopping
            model_name: Name for saving checkpoints

        Returns:
            Dictionary with training history
        """
        self.start_time = time.time()
        patience_counter = 0
        best_checkpoint_path = None

        print("\n" + "="*80)
        print(f"Starting training: {model_name}")
        print("="*80)

        for epoch in range(1, num_epochs + 1):
            # Train
            train_metrics = self.train_epoch(train_loader, criterion, optimizer, epoch)
            self.history['train_loss'].append(train_metrics['loss'])
            self.history['train_acc'].append(train_metrics['accuracy'])

            # Validate
            val_metrics = self.validate(val_loader, criterion, epoch)
            self.history['val_loss'].append(val_metrics['loss'])
            self.history['val_acc'].append(val_metrics['accuracy'])

            # Log current learning rate
            current_lr = optimizer.param_groups[0]['lr']
            self.history['learning_rates'].append(current_lr)

            # Print epoch summary
            print(f"\nEpoch {epoch}/{num_epochs}")
            print(f"  Train Loss: {train_metrics['loss']:.4f}, Acc: {train_metrics['accuracy']:.2f}%")
            print(f"  Val Loss: {val_metrics['loss']:.4f}, Acc: {val_metrics['accuracy']:.2f}%")
            print(f"  Learning Rate: {current_lr:.6f}")

            # Save checkpoint if validation improves
            if val_metrics['accuracy'] > self.best_val_acc:
                self.best_val_acc = val_metrics['accuracy']
                patience_counter = 0

                checkpoint_path = self.save_checkpoint(
                    epoch=epoch,
                    model_name=model_name,
                    metrics=val_metrics,
                    is_best=True
                )
                best_checkpoint_path = checkpoint_path
                print(f"  ✓ Saved best checkpoint to {checkpoint_path}")
            else:
                patience_counter += 1
                if patience_counter > 0:
                    print(f"  ⚠ No improvement. Patience: {patience_counter}/{early_stopping_patience}")

            # Early stopping
            if patience_counter >= early_stopping_patience:
                print(f"\nEarly stopping triggered after {epoch} epochs")
                break

        total_time = time.time() - self.start_time

        # Final summary
        print("\n" + "="*80)
        print("Training Complete")
        print("="*80)
        print(f"Total Training Time: {total_time/60:.2f} minutes")
        print(f"Best Validation Accuracy: {self.best_val_acc:.2f}%")
        if best_checkpoint_path:
            print(f"Best Checkpoint: {best_checkpoint_path}")
        print("="*80 + "\n")

        return {
            'history': self.history,
            'best_val_acc': self.best_val_acc,
            'total_time': total_time,
            'best_checkpoint': best_checkpoint_path
        }

    def save_checkpoint(self, epoch: int, model_name: str, metrics: Dict,
                       is_best: bool = False) -> str:
        """
        Save model checkpoint.

        Args:
            epoch: Current epoch
            model_name: Name of model
            metrics: Validation metrics
            is_best: Whether this is the best checkpoint so far

        Returns:
            Path to saved checkpoint
        """
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'metrics': metrics
        }

        if is_best:
            filename = f"{model_name}_best.pt"
        else:
            filename = f"{model_name}_epoch_{epoch}.pt"

        filepath = self.checkpoint_dir / filename
        torch.save(checkpoint, filepath)

        return str(filepath)

    def load_checkpoint(self, checkpoint_path: str):
        """
        Load model from checkpoint.

        Args:
            checkpoint_path: Path to checkpoint file
        """
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        print(f"Loaded checkpoint from {checkpoint_path}")

        return checkpoint

    def get_convergence_info(self) -> Dict:
        """
        Analyze convergence speed.

        Returns:
            Dictionary with convergence metrics
        """
        if len(self.history['val_acc']) == 0:
            return {}

        val_accs = np.array(self.history['val_acc'])
        best_acc = val_accs.max()

        # Find epoch to reach 95% of best accuracy
        threshold = best_acc * 0.95
        reached_95 = np.where(val_accs >= threshold)[0]
        epochs_to_95 = reached_95[0] + 1 if len(reached_95) > 0 else -1

        # Find epoch to reach 90% of best accuracy
        threshold_90 = best_acc * 0.90
        reached_90 = np.where(val_accs >= threshold_90)[0]
        epochs_to_90 = reached_90[0] + 1 if len(reached_90) > 0 else -1

        return {
            'best_accuracy': best_acc,
            'epochs_to_90_percent': epochs_to_90,
            'epochs_to_95_percent': epochs_to_95,
            'total_epochs': len(val_accs),
            'final_accuracy': val_accs[-1]
        }

    def plot_training_curves(self, save_path: str = None):
        """
        Plot training and validation curves.

        Args:
            save_path: Path to save plot
        """
        import matplotlib.pyplot as plt

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

        epochs = range(1, len(self.history['train_loss']) + 1)

        # Loss curve
        ax1.plot(epochs, self.history['train_loss'], 'b-', label='Train Loss', linewidth=2)
        ax1.plot(epochs, self.history['val_loss'], 'r-', label='Val Loss', linewidth=2)
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.set_title('Training and Validation Loss')
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # Accuracy curve
        ax2.plot(epochs, self.history['train_acc'], 'b-', label='Train Acc', linewidth=2)
        ax2.plot(epochs, self.history['val_acc'], 'r-', label='Val Acc', linewidth=2)
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Accuracy (%)')
        ax2.set_title('Training and Validation Accuracy')
        ax2.legend()
        ax2.grid(True, alpha=0.3)

        plt.tight_layout()

        if save_path:
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Saved training curves to {save_path}")
        else:
            plt.show()

        plt.close()

    def save_history(self, save_path: str):
        """
        Save training history to JSON.

        Args:
            save_path: Path to save JSON file
        """
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        with open(save_path, 'w') as f:
            json.dump(self.history, f, indent=2)
        print(f"Saved training history to {save_path}")


if __name__ == "__main__":
    print("Training module loaded successfully")
    print("Use ModelTrainer class to handle training loops")
