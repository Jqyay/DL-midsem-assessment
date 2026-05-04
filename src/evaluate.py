"""
Evaluation metrics and testing utilities.
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from typing import Dict, Tuple, List
import numpy as np
from pathlib import Path
import json

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)
import matplotlib.pyplot as plt
import seaborn as sns


class ModelEvaluator:
    """Evaluates model performance on test set."""

    def __init__(self, model: nn.Module, device: str = 'cuda',
                 class_names: List[str] = None):
        """
        Args:
            model: PyTorch model
            device: Device to evaluate on
            class_names: List of class names
        """
        self.model = model
        self.device = device
        self.class_names = class_names or [f'Class_{i}' for i in range(5)]

    def evaluate(self, test_loader: DataLoader, criterion: nn.Module = None) -> Dict:
        """
        Evaluate model on test set.

        Args:
            test_loader: Test dataloader
            criterion: Loss function (optional)

        Returns:
            Dictionary with evaluation metrics
        """
        self.model.eval()

        all_predictions = []
        all_labels = []
        total_loss = 0.0

        with torch.no_grad():
            for images, labels in test_loader:
                images = images.to(self.device)
                labels = labels.to(self.device)

                outputs = self.model(images)
                _, predicted = outputs.max(1)

                if criterion is not None:
                    loss = criterion(outputs, labels)
                    total_loss += loss.item()

                all_predictions.extend(predicted.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())

        all_predictions = np.array(all_predictions)
        all_labels = np.array(all_labels)

        # Compute metrics
        metrics = {
            'accuracy': accuracy_score(all_labels, all_predictions),
            'precision': precision_score(all_labels, all_predictions, average='weighted', zero_division=0),
            'recall': recall_score(all_labels, all_predictions, average='weighted', zero_division=0),
            'f1': f1_score(all_labels, all_predictions, average='weighted', zero_division=0),
        }

        if criterion is not None:
            metrics['loss'] = total_loss / len(test_loader)

        # Per-class metrics
        metrics['per_class'] = self.compute_per_class_metrics(all_labels, all_predictions)

        # Confusion matrix
        metrics['confusion_matrix'] = confusion_matrix(all_labels, all_predictions)

        # Predictions and labels for analysis
        metrics['predictions'] = all_predictions
        metrics['labels'] = all_labels

        return metrics

    def compute_per_class_metrics(self, labels: np.ndarray,
                                  predictions: np.ndarray) -> Dict:
        """
        Compute per-class metrics.

        Args:
            labels: True labels
            predictions: Predicted labels

        Returns:
            Dictionary with per-class metrics
        """
        per_class = {}

        for class_idx in range(len(self.class_names)):
            class_mask = labels == class_idx
            class_predictions = predictions[class_mask]

            tp = np.sum((class_predictions == class_idx) & (labels[class_mask] == class_idx))
            fp = np.sum((predictions == class_idx) & (labels != class_idx))
            fn = np.sum((predictions != class_idx) & (labels == class_idx))

            precision = tp / (tp + fp) if (tp + fp) > 0 else 0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0
            f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0

            per_class[self.class_names[class_idx]] = {
                'precision': precision,
                'recall': recall,
                'f1': f1,
                'support': np.sum(class_mask)
            }

        return per_class

    def get_misclassified_samples(self, test_loader: DataLoader,
                                  num_samples: int = 10) -> List[Dict]:
        """
        Get misclassified samples.

        Args:
            test_loader: Test dataloader
            num_samples: Number of misclassified samples to retrieve

        Returns:
            List of dictionaries with misclassified sample info
        """
        self.model.eval()
        misclassified = []

        with torch.no_grad():
            for batch_idx, (images, labels) in enumerate(test_loader):
                if len(misclassified) >= num_samples:
                    break

                images = images.to(self.device)
                labels = labels.to(self.device)

                outputs = self.model(images)
                _, predicted = outputs.max(1)
                probabilities = torch.softmax(outputs, dim=1)

                for i in range(len(labels)):
                    if predicted[i] != labels[i]:
                        misclassified.append({
                            'batch_idx': batch_idx,
                            'sample_idx': i,
                            'true_label': labels[i].item(),
                            'predicted_label': predicted[i].item(),
                            'true_class': self.class_names[labels[i].item()],
                            'predicted_class': self.class_names[predicted[i].item()],
                            'confidence': probabilities[i, predicted[i]].item(),
                            'true_probability': probabilities[i, labels[i]].item(),
                            'image': images[i].cpu()
                        })

                        if len(misclassified) >= num_samples:
                            break

        return misclassified

    def print_evaluation_report(self, metrics: Dict):
        """
        Print detailed evaluation report.

        Args:
            metrics: Metrics dictionary from evaluate()
        """
        print("\n" + "="*80)
        print("TEST SET EVALUATION REPORT")
        print("="*80)

        print(f"\nOverall Metrics:")
        print(f"  Accuracy:  {metrics['accuracy']*100:.2f}%")
        print(f"  Precision: {metrics['precision']:.4f}")
        print(f"  Recall:    {metrics['recall']:.4f}")
        print(f"  F1-Score:  {metrics['f1']:.4f}")

        if 'loss' in metrics:
            print(f"  Loss:      {metrics['loss']:.4f}")

        print(f"\nPer-Class Metrics:")
        print(f"{'Class':<20} {'Precision':<12} {'Recall':<12} {'F1-Score':<12} {'Support':<10}")
        print("-" * 66)

        for class_name, class_metrics in metrics['per_class'].items():
            print(f"{class_name:<20} {class_metrics['precision']:<12.4f} " +
                  f"{class_metrics['recall']:<12.4f} {class_metrics['f1']:<12.4f} " +
                  f"{class_metrics['support']:<10}")

        print("\n" + "="*80 + "\n")

    def plot_confusion_matrix(self, metrics: Dict, save_path: str = None, normalize: bool = True):
        """
        Plot confusion matrix.

        Args:
            metrics: Metrics dictionary
            save_path: Path to save plot
            normalize: Whether to normalize confusion matrix
        """
        cm = metrics['confusion_matrix']

        if normalize:
            cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
            title = 'Normalized Confusion Matrix'
            fmt = '.2f'
        else:
            title = 'Confusion Matrix'
            fmt = 'd'

        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt=fmt, cmap='Blues',
                   xticklabels=self.class_names,
                   yticklabels=self.class_names,
                   cbar_kws={'label': 'Count' if not normalize else 'Proportion'})
        plt.title(title, fontsize=14, fontweight='bold')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)
        plt.tight_layout()

        if save_path:
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Saved confusion matrix to {save_path}")
        else:
            plt.show()

        plt.close()

    def plot_misclassified_samples(self, misclassified: List[Dict],
                                   num_display: int = 8, save_path: str = None):
        """
        Plot misclassified samples.

        Args:
            misclassified: List of misclassified samples
            num_display: Number of samples to display
            save_path: Path to save plot
        """
        num_to_show = min(num_display, len(misclassified))
        grid_size = int(np.ceil(np.sqrt(num_to_show)))

        fig, axes = plt.subplots(grid_size, grid_size, figsize=(12, 12))
        axes = axes.flatten()

        # Denormalization parameters
        mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

        for idx in range(num_to_show):
            sample = misclassified[idx]

            # Denormalize image
            img = sample['image'] * std + mean
            img = torch.clamp(img, 0, 1)

            axes[idx].imshow(img.permute(1, 2, 0).numpy())
            axes[idx].set_title(
                f"True: {sample['true_class']}\n" +
                f"Pred: {sample['predicted_class']} ({sample['confidence']*100:.1f}%)",
                fontsize=10
            )
            axes[idx].axis('off')

        # Hide unused subplots
        for idx in range(num_to_show, len(axes)):
            axes[idx].axis('off')

        plt.tight_layout()

        if save_path:
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Saved misclassified samples to {save_path}")
        else:
            plt.show()

        plt.close()

    def save_metrics(self, metrics: Dict, save_path: str):
        """
        Save metrics to JSON (excluding non-serializable items).

        Args:
            metrics: Metrics dictionary
            save_path: Path to save
        """
        # Create a clean copy without non-serializable items
        metrics_to_save = {
            'accuracy': float(metrics['accuracy']),
            'precision': float(metrics['precision']),
            'recall': float(metrics['recall']),
            'f1': float(metrics['f1']),
        }

        if 'loss' in metrics:
            metrics_to_save['loss'] = float(metrics['loss'])

        metrics_to_save['confusion_matrix'] = metrics['confusion_matrix'].tolist()

        per_class_clean = {}
        for class_name, class_metrics in metrics['per_class'].items():
            per_class_clean[class_name] = {
                'precision': float(class_metrics['precision']),
                'recall': float(class_metrics['recall']),
                'f1': float(class_metrics['f1']),
                'support': int(class_metrics['support'])
            }

        metrics_to_save['per_class'] = per_class_clean

        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        with open(save_path, 'w') as f:
            json.dump(metrics_to_save, f, indent=2)

        print(f"Saved metrics to {save_path}")


if __name__ == "__main__":
    print("Evaluation module loaded successfully")
    print("Use ModelEvaluator class to evaluate trained models")
