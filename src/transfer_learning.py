"""
Transfer learning module using ResNet-50 for Malaysian product classification.
Implements fine-tuning with selective layer unfreezing.
"""

import torch
import torch.nn as nn
from torchvision import models
from typing import Dict, List, Tuple
import numpy as np


class ResNet50FineTuner:
    """
    Fine-tunes a pre-trained ResNet-50 model for product classification.

    Strategy:
    1. Load pretrained ResNet-50 on ImageNet
    2. Freeze early layers (layer1-layer2)
    3. Unfreeze layer3-layer4 and final FC
    4. Use lower learning rate for unfrozen layers
    """

    def __init__(self, num_classes: int = 5, freeze_backbone: bool = True,
                 unfreeze_layers: List[str] = None, device: str = 'cuda'):
        """
        Args:
            num_classes: Number of output classes
            freeze_backbone: Whether to freeze early layers
            unfreeze_layers: List of layer names to unfreeze (layer3, layer4, etc.)
            device: Device to load model on
        """
        self.num_classes = num_classes
        self.device = device

        if unfreeze_layers is None:
            unfreeze_layers = ['layer3', 'layer4']

        self.unfreeze_layers = unfreeze_layers

        # Load pretrained ResNet-50
        self.model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)

        # Replace final classification layer
        num_features = self.model.fc.in_features
        self.model.fc = nn.Linear(num_features, num_classes)

        # Move to device
        self.model = self.model.to(device)

        # Freeze/unfreeze layers
        if freeze_backbone:
            self._setup_layer_freezing()

    def _setup_layer_freezing(self):
        """Freeze early layers and unfreeze specified layers."""
        # Freeze all parameters initially
        for param in self.model.parameters():
            param.requires_grad = False

        # Unfreeze early convolution layers (layer1, layer2 are frozen by default)
        # Unfreeze specified layers
        for layer_name in self.unfreeze_layers:
            if hasattr(self.model, layer_name):
                for param in getattr(self.model, layer_name).parameters():
                    param.requires_grad = True

        # Always unfreeze final FC layer
        for param in self.model.fc.parameters():
            param.requires_grad = True

    def get_trainable_parameters(self) -> List[Dict]:
        """
        Get list of trainable parameters with their names.

        Returns:
            List of dictionaries with parameter names and requires_grad status
        """
        trainable_params = []
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                trainable_params.append({
                    'name': name,
                    'size': param.shape,
                    'num_params': param.numel()
                })

        return trainable_params

    def get_parameter_groups(self, base_lr: float = 1e-4,
                            fc_lr: float = 1e-3) -> List[Dict]:
        """
        Create parameter groups with different learning rates.

        Backbone: lower learning rate (base_lr)
        FC layer: higher learning rate (fc_lr)

        Args:
            base_lr: Learning rate for backbone layers
            fc_lr: Learning rate for FC layer

        Returns:
            List of parameter groups for optimizer
        """
        param_groups = []

        # Backbone layers with lower LR
        backbone_params = []
        for name, param in self.model.named_parameters():
            if 'fc' not in name and param.requires_grad:
                backbone_params.append(param)

        if backbone_params:
            param_groups.append({
                'params': backbone_params,
                'lr': base_lr,
                'name': 'backbone'
            })

        # FC layer with higher LR
        fc_params = self.model.fc.parameters()
        param_groups.append({
            'params': fc_params,
            'lr': fc_lr,
            'name': 'fc_layer'
        })

        return param_groups

    def get_architecture_report(self) -> Dict:
        """
        Generate detailed architecture report for ResNet-50.

        Returns:
            Dictionary containing architecture details
        """
        report = {
            'model_name': 'ResNet-50 (Fine-tuned)',
            'pretrained': True,
            'num_classes': self.num_classes,
            'unfreeze_layers': self.unfreeze_layers
        }

        # Count parameters
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        frozen_params = total_params - trainable_params

        report['parameters'] = {
            'total': total_params,
            'trainable': trainable_params,
            'frozen': frozen_params,
            'model_size_mb': total_params * 4 / (1024 * 1024)
        }

        # Get trainable parameters detail
        report['trainable_param_details'] = self.get_trainable_parameters()

        # Get layer freeze status
        report['layer_freeze_status'] = self._get_layer_freeze_status()

        return report

    def _get_layer_freeze_status(self) -> Dict:
        """Get freeze status of each major layer."""
        status = {}

        layer_names = ['layer1', 'layer2', 'layer3', 'layer4', 'fc']
        for layer_name in layer_names:
            if hasattr(self.model, layer_name):
                layer = getattr(self.model, layer_name)
                layer_params = list(layer.parameters())
                if layer_params:
                    frozen = all(not p.requires_grad for p in layer_params)
                    trainable = any(p.requires_grad for p in layer_params)
                    status[layer_name] = {
                        'frozen': frozen,
                        'trainable': trainable,
                        'num_params': sum(p.numel() for p in layer_params)
                    }

        return status

    def print_architecture_summary(self):
        """Print detailed summary of ResNet-50 fine-tuning setup."""
        print("\n" + "="*80)
        print("RESNET-50 FINE-TUNING SUMMARY")
        print("="*80)

        report = self.get_architecture_report()

        print(f"\nModel: {report['model_name']}")
        print(f"Pretrained: {report['pretrained']}")
        print(f"Number of Classes: {report['num_classes']}")
        print(f"Unfreeze Layers: {', '.join(report['unfreeze_layers'])}")

        print("\n" + "-"*80)
        print("PARAMETER STATISTICS")
        print("-"*80)
        params = report['parameters']
        print(f"Total Parameters: {params['total']:,}")
        print(f"Trainable Parameters: {params['trainable']:,} ({params['trainable']/params['total']*100:.1f}%)")
        print(f"Frozen Parameters: {params['frozen']:,} ({params['frozen']/params['total']*100:.1f}%)")
        print(f"Model Size (float32): {params['model_size_mb']:.2f} MB")

        print("\n" + "-"*80)
        print("LAYER FREEZE STATUS")
        print("-"*80)
        layer_status = report['layer_freeze_status']
        for layer_name, status in layer_status.items():
            freeze_str = "FROZEN" if status['frozen'] else ("TRAINABLE" if status['trainable'] else "N/A")
            print(f"{layer_name}: {freeze_str} ({status['num_params']:,} params)")

        print("\n" + "-"*80)
        print("TRAINABLE PARAMETER GROUPS")
        print("-"*80)
        trainable_details = report['trainable_param_details']
        if trainable_details:
            for i, param_info in enumerate(trainable_details[:10]):  # Show first 10
                print(f"{i+1}. {param_info['name']}: {param_info['size']} " +
                      f"({param_info['num_params']:,} params)")
            if len(trainable_details) > 10:
                print(f"... and {len(trainable_details) - 10} more")
        else:
            print("No trainable parameters")

        print("\n" + "-"*80)
        print("PARAMETER GROUPS FOR OPTIMIZER")
        print("-"*80)
        param_groups = self.get_parameter_groups(base_lr=1e-4, fc_lr=1e-3)
        for group in param_groups:
            num_params = sum(p.numel() for p in group['params'])
            print(f"{group['name']}: LR={group['lr']}, Params={num_params:,}")

        print("\n" + "="*80 + "\n")


def create_resnet50_finetuner(num_classes: int = 5, freeze_backbone: bool = True,
                              unfreeze_layers: List[str] = None,
                              device: str = 'cuda') -> Tuple[nn.Module, ResNet50FineTuner]:
    """
    Factory function to create ResNet-50 fine-tuner.

    Args:
        num_classes: Number of output classes
        freeze_backbone: Whether to freeze early layers
        unfreeze_layers: Layers to unfreeze
        device: Device to load on

    Returns:
        Tuple of (model, finetuner_obj)
    """
    if unfreeze_layers is None:
        unfreeze_layers = ['layer3', 'layer4']

    finetuner = ResNet50FineTuner(
        num_classes=num_classes,
        freeze_backbone=freeze_backbone,
        unfreeze_layers=unfreeze_layers,
        device=device
    )

    return finetuner.model, finetuner


if __name__ == "__main__":
    # Create and analyze ResNet-50 finetuner
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")

    model, finetuner = create_resnet50_finetuner(
        num_classes=5,
        freeze_backbone=True,
        unfreeze_layers=['layer3', 'layer4'],
        device=device
    )

    # Print architecture summary
    finetuner.print_architecture_summary()

    # Test forward pass
    print("Testing forward pass...")
    x = torch.randn(2, 3, 224, 224).to(device)
    output = model(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Expected output shape: [2, 5]")

    # Get parameter groups for optimizer
    print("\nCreating optimizer with differential learning rates...")
    param_groups = finetuner.get_parameter_groups(base_lr=1e-4, fc_lr=1e-3)
    optimizer = torch.optim.Adam(param_groups)
    print(f"Optimizer created with {len(param_groups)} parameter groups")
