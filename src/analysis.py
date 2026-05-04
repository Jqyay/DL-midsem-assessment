"""
Misclassification analysis and error pattern discovery.
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from typing import Dict, List, Tuple
import numpy as np
from pathlib import Path
import json
from collections import Counter

import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image


class MisclassificationAnalyzer:
    """Analyzes model errors and proposes improvements."""

    def __init__(self, class_names: List[str] = None):
        """
        Args:
            class_names: List of class names
        """
        self.class_names = class_names or [f'Class_{i}' for i in range(5)]

    def analyze_confusion_patterns(self, predictions: np.ndarray,
                                   labels: np.ndarray) -> Dict:
        """
        Analyze confusion patterns between classes.

        Args:
            predictions: Predicted labels
            labels: True labels

        Returns:
            Dictionary with confusion patterns
        """
        num_classes = len(self.class_names)
        confusion = np.zeros((num_classes, num_classes))

        for true_label, pred_label in zip(labels, predictions):
            confusion[true_label, pred_label] += 1

        # Find most common confusions
        confusions = []
        for i in range(num_classes):
            for j in range(num_classes):
                if i != j and confusion[i, j] > 0:
                    confusions.append({
                        'true_class': self.class_names[i],
                        'pred_class': self.class_names[j],
                        'count': int(confusion[i, j]),
                        'proportion': float(confusion[i, j] / confusion[i].sum())
                    })

        # Sort by frequency
        confusions = sorted(confusions, key=lambda x: x['count'], reverse=True)

        return {
            'confusion_matrix': confusion,
            'top_confusions': confusions[:10]  # Top 10 confusions
        }

    def compute_class_difficulties(self, predictions: np.ndarray,
                                   labels: np.ndarray) -> Dict:
        """
        Identify which classes are hardest to predict.

        Args:
            predictions: Predicted labels
            labels: True labels

        Returns:
            Dictionary with per-class error rates
        """
        class_errors = {}

        for class_idx, class_name in enumerate(self.class_names):
            class_mask = labels == class_idx
            class_predictions = predictions[class_mask]

            if np.sum(class_mask) == 0:
                continue

            accuracy = np.sum(class_predictions == class_idx) / np.sum(class_mask)
            error_rate = 1.0 - accuracy

            class_errors[class_name] = {
                'accuracy': float(accuracy),
                'error_rate': float(error_rate),
                'total_samples': int(np.sum(class_mask)),
                'misclassified': int(np.sum(class_predictions != class_idx))
            }

        # Sort by error rate
        class_errors = dict(sorted(
            class_errors.items(),
            key=lambda x: x[1]['error_rate'],
            reverse=True
        ))

        return class_errors

    def print_analysis_report(self, confusion_analysis: Dict, class_difficulties: Dict):
        """
        Print detailed analysis report.

        Args:
            confusion_analysis: Confusion pattern analysis
            class_difficulties: Per-class difficulty metrics
        """
        print("\n" + "="*80)
        print("MISCLASSIFICATION ANALYSIS REPORT")
        print("="*80)

        print("\n[1] TOP 10 MOST COMMON CONFUSIONS")
        print("-"*80)
        for i, confusion in enumerate(confusion_analysis['top_confusions'][:10], 1):
            print(f"{i}. {confusion['true_class']} → {confusion['pred_class']}: " +
                  f"{confusion['count']} times ({confusion['proportion']*100:.1f}% of {confusion['true_class']} errors)")

        print("\n[2] HARDEST AND EASIEST CLASSES")
        print("-"*80)
        sorted_classes = sorted(
            class_difficulties.items(),
            key=lambda x: x[1]['error_rate'],
            reverse=True
        )

        print("\nHardest (Highest Error Rate):")
        for class_name, metrics in sorted_classes[:3]:
            print(f"  {class_name}: {metrics['error_rate']*100:.1f}% error rate " +
                  f"({metrics['misclassified']}/{metrics['total_samples']})")

        print("\nEasiest (Lowest Error Rate):")
        for class_name, metrics in sorted_classes[-3:]:
            print(f"  {class_name}: {metrics['error_rate']*100:.1f}% error rate " +
                  f"({metrics['misclassified']}/{metrics['total_samples']})")

        print("\n" + "="*80 + "\n")

    def save_analysis(self, confusion_analysis: Dict, class_difficulties: Dict, save_dir: str = 'results/analysis'):
        """
        Save analysis results to JSON files.

        Args:
            confusion_analysis: Confusion analysis
            class_difficulties: Class difficulties
            save_dir: Directory to save files
        """
        save_path = Path(save_dir)
        save_path.mkdir(parents=True, exist_ok=True)

        # Save confusion analysis
        confusion_to_save = {
            'confusion_matrix': confusion_analysis['confusion_matrix'].tolist(),
            'top_confusions': confusion_analysis['top_confusions']
        }
        with open(save_path / 'confusion_analysis.json', 'w') as f:
            json.dump(confusion_to_save, f, indent=2)

        # Save class difficulties
        with open(save_path / 'class_difficulties.json', 'w') as f:
            json.dump(class_difficulties, f, indent=2)

        print(f"Saved analysis to {save_path}")

    def plot_error_distribution(self, class_difficulties: Dict, save_path: str = None):
        """
        Plot error rate distribution across classes.

        Args:
            class_difficulties: Per-class difficulty metrics
            save_path: Path to save plot
        """
        classes = list(class_difficulties.keys())
        error_rates = [class_difficulties[c]['error_rate'] * 100 for c in classes]

        plt.figure(figsize=(10, 6))
        bars = plt.bar(classes, error_rates, color='coral', alpha=0.7, edgecolor='black')

        # Color bars by error rate
        for bar, rate in zip(bars, error_rates):
            if rate > 20:
                bar.set_color('red')
            elif rate > 10:
                bar.set_color('orange')
            else:
                bar.set_color('green')

        plt.ylabel('Error Rate (%)', fontsize=12)
        plt.title('Per-Class Error Rates', fontsize=14, fontweight='bold')
        plt.xticks(rotation=45, ha='right')
        plt.grid(axis='y', alpha=0.3)

        # Add value labels on bars
        for bar, rate in zip(bars, error_rates):
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2., height,
                    f'{rate:.1f}%', ha='center', va='bottom', fontsize=10)

        plt.tight_layout()

        if save_path:
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Saved error distribution plot to {save_path}")
        else:
            plt.show()

        plt.close()

    def plot_confusion_heatmap(self, confusion_analysis: Dict, save_path: str = None):
        """
        Plot confusion pattern heatmap (top confusions).

        Args:
            confusion_analysis: Confusion analysis
            save_path: Path to save plot
        """
        top_confusions = confusion_analysis['top_confusions']

        # Create data for heatmap
        confusion_pairs = [(c['true_class'], c['pred_class']) for c in top_confusions]
        counts = [c['count'] for c in top_confusions]

        if len(confusion_pairs) == 0:
            print("No confusions to plot")
            return

        # Create labels
        labels = [f"{p[0]} → {p[1]}" for p in confusion_pairs]

        plt.figure(figsize=(12, 6))
        bars = plt.barh(labels, counts, color='steelblue', alpha=0.7, edgecolor='black')

        plt.xlabel('Number of Confusions', fontsize=12)
        plt.title('Top 10 Most Common Misclassifications', fontsize=14, fontweight='bold')
        plt.grid(axis='x', alpha=0.3)

        # Add value labels
        for bar, count in zip(bars, counts):
            width = bar.get_width()
            plt.text(width, bar.get_y() + bar.get_height()/2.,
                    f' {int(count)}', ha='left', va='center', fontsize=10)

        plt.tight_layout()

        if save_path:
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Saved confusion heatmap to {save_path}")
        else:
            plt.show()

        plt.close()

if __name__ == "__main__":
    print("Analysis module loaded successfully")
    print("Use MisclassificationAnalyzer class")
