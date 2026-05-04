"""
Custom CNN architecture for Malaysian product classification.
Includes detailed parameter analysis and receptive field computation.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Tuple
import numpy as np


class MalaysianProductCNN(nn.Module):
    """
    Custom CNN with 4 convolutional blocks for product classification.

    Architecture:
    - Block 1: Conv(3→64) + ReLU + MaxPool    
    - Block 2: Conv(64→128) + ReLU + MaxPool  
    - Block 3: Conv(128→256) + ReLU + MaxPool
    - Block 4: Conv(256→512) + ReLU + MaxPool 
    - Global Average Pooling
    - FC: 512 → 512 → num_classes
    """

    def __init__(self, num_classes: int = 5, input_size: int = 224, dropout_rate: float = 0.5):
        """
        Args:
            num_classes: Number of output classes
            input_size: Input image size (assumed square)
            dropout_rate: Dropout probability
        """
        super(MalaysianProductCNN, self).__init__()

        self.num_classes = num_classes
        self.input_size = input_size
        self.dropout_rate = dropout_rate

        # Block 1: 3 → 64 channels
        self.block1 = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )

        # Block 2: 64 → 128 channels
        self.block2 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )

        # Block 3: 128 → 256 channels
        self.block3 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )

        # Block 4: 256 → 512 channels
        self.block4 = nn.Sequential(
            nn.Conv2d(256, 512, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )

        # Global Average Pooling
        self.global_avg_pool = nn.AdaptiveAvgPool2d((1, 1))

        # Fully connected layers
        self.fc = nn.Sequential(
            nn.Linear(512, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_rate),
            nn.Linear(512, num_classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass."""
        x = self.block1(x)  # [B, 64, H/2, W/2]
        x = self.block2(x)  # [B, 128, H/4, W/4]
        x = self.block3(x)  # [B, 256, H/8, W/8]
        x = self.block4(x)  # [B, 512, H/16, W/16]

        # Global average pooling
        x = self.global_avg_pool(x)  # [B, 512, 1, 1]
        x = x.view(x.size(0), -1)    # [B, 512]

        # Fully connected
        x = self.fc(x)  # [B, num_classes]

        return x

    def get_architecture_report(self) -> Dict:
        """
        Generate detailed architecture report with layer analysis.

        Returns:
            Dictionary containing architecture details
        """
        report = {
            'model_name': 'MalaysianProductCNN',
            'input_size': self.input_size,
            'num_classes': self.num_classes,
            'blocks': []
        }

        # Analyze each block
        blocks = [
            ('Block 1', self.block1, 3, 64, [1, 2]),
            ('Block 2', self.block2, 64, 128, [1, 4]),
            ('Block 3', self.block3, 128, 256, [1, 8]),
            ('Block 4', self.block4, 256, 512, [1, 16])
        ]

        for block_name, block, in_channels, out_channels, spatial_scales in blocks:
            block_info = {
                'name': block_name,
                'input_channels': in_channels,
                'output_channels': out_channels,
                'spatial_reduction': 2,  # MaxPool reduces spatial dims by 2
                'feature_map_sizes': {
                    'input': self.input_size // spatial_scales[0],
                    'output': self.input_size // spatial_scales[1]
                },
                'parameters': self._count_block_parameters(block),
                'layer_details': self._get_block_layer_details(block)
            }
            report['blocks'].append(block_info)

        # Add FC layer info
        fc_params = sum(p.numel() for p in self.fc.parameters())
        report['fc_layers'] = {
            'input_dim': 512,
            'hidden_dim': 512,
            'output_dim': self.num_classes,
            'parameters': fc_params
        }

        # Total parameters
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)

        report['summary'] = {
            'total_parameters': total_params,
            'trainable_parameters': trainable_params,
            'non_trainable_parameters': total_params - trainable_params,
            'model_size_mb': total_params * 4 / (1024 * 1024)  # Assuming float32
        }

        return report

    def _count_block_parameters(self, block: nn.Sequential) -> int:
        """Count parameters in a block."""
        return sum(p.numel() for p in block.parameters())

    def _get_block_layer_details(self, block: nn.Sequential) -> List[Dict]:
        """Get detailed information about layers in a block."""
        details = []
        for i, layer in enumerate(block):
            if isinstance(layer, nn.Conv2d):
                details.append({
                    'type': 'Conv2d',
                    'in_channels': layer.in_channels,
                    'out_channels': layer.out_channels,
                    'kernel_size': layer.kernel_size[0],
                    'padding': layer.padding[0],
                    'parameters': layer.weight.numel() + (layer.bias.numel() if layer.bias is not None else 0)
                })
            elif isinstance(layer, nn.BatchNorm2d):
                details.append({
                    'type': 'BatchNorm2d',
                    'num_features': layer.num_features,
                    'parameters': layer.weight.numel() + layer.bias.numel()
                })
            elif isinstance(layer, nn.ReLU):
                details.append({'type': 'ReLU'})
            elif isinstance(layer, nn.MaxPool2d):
                details.append({
                    'type': 'MaxPool2d',
                    'kernel_size': layer.kernel_size,
                    'stride': layer.stride
                })

        return details

    def calculate_receptive_fields(self) -> Dict[str, int]:
        """
        Calculate receptive field for each convolutional block.

        Returns:
            Dictionary with receptive field sizes
        """
        receptive_fields = {}

        # Block 1: Conv(k=3) → RF = 3
        receptive_fields['Block 1 (after Conv)'] = 3

        # Block 1 → Block 2: Conv(k=3) + prev MaxPool(s=2)
        receptive_fields['Block 2 (after Conv)'] = 7

        # Block 2 → Block 3: Conv(k=3) + prev MaxPool(s=2)
        receptive_fields['Block 3 (after Conv)'] = 15

        # Block 3 → Block 4: Conv(k=3) + prev MaxPool(s=2)
        receptive_fields['Block 4 (after Conv)'] = 31

        return receptive_fields

    def print_architecture_summary(self):
        """Print a detailed summary of the architecture."""
        print("\n" + "="*80)
        print("CUSTOM CNN ARCHITECTURE SUMMARY")
        print("="*80)

        report = self.get_architecture_report()

        print(f"\nModel: {report['model_name']}")
        print(f"Input Size: {report['input_size']}x{report['input_size']}")
        print(f"Number of Classes: {report['num_classes']}")

        print("\n" + "-"*80)
        print("CONVOLUTIONAL BLOCKS")
        print("-"*80)

        for block_info in report['blocks']:
            print(f"\n{block_info['name']}:")
            print(f"  Input Channels: {block_info['input_channels']}")
            print(f"  Output Channels: {block_info['output_channels']}")
            print(f"  Input Feature Map Size: {block_info['feature_map_sizes']['input']}")
            print(f"  Output Feature Map Size: {block_info['feature_map_sizes']['output']}")
            print(f"  Parameters: {block_info['parameters']:,}")

            print(f"  Layer Details:")
            for layer_detail in block_info['layer_details']:
                if layer_detail['type'] == 'Conv2d':
                    print(f"    - Conv2d: in_ch={layer_detail['in_channels']}, " +
                          f"out_ch={layer_detail['out_channels']}, " +
                          f"kernel={layer_detail['kernel_size']}x{layer_detail['kernel_size']}, " +
                          f"params={layer_detail['parameters']:,}")
                elif layer_detail['type'] == 'BatchNorm2d':
                    print(f"    - BatchNorm2d: features={layer_detail['num_features']}, " +
                          f"params={layer_detail['parameters']:,}")
                elif layer_detail['type'] == 'MaxPool2d':
                    print(f"    - MaxPool2d: kernel={layer_detail['kernel_size']}, " +
                          f"stride={layer_detail['stride']}")
                else:
                    print(f"    - {layer_detail['type']}")

        print("\n" + "-"*80)
        print("FULLY CONNECTED LAYERS")
        print("-"*80)
        fc_info = report['fc_layers']
        print(f"FC1: {fc_info['input_dim']} → {fc_info['hidden_dim']} (with ReLU + Dropout)")
        print(f"FC2: {fc_info['hidden_dim']} → {fc_info['output_dim']}")
        print(f"Parameters: {fc_info['parameters']:,}")

        print("\n" + "-"*80)
        print("RECEPTIVE FIELD ANALYSIS")
        print("-"*80)
        rf_info = self.calculate_receptive_fields()
        for block_name, rf in rf_info.items():
            print(f"{block_name}: {rf} pixels")

        print("\n" + "-"*80)
        print("SUMMARY")
        print("-"*80)
        summary = report['summary']
        print(f"Total Parameters: {summary['total_parameters']:,}")
        print(f"Trainable Parameters: {summary['trainable_parameters']:,}")
        print(f"Non-trainable Parameters: {summary['non_trainable_parameters']:,}")
        print(f"Model Size (float32): {summary['model_size_mb']:.2f} MB")

        print("\n" + "="*80 + "\n")


def create_cnn_model(num_classes: int = 5, input_size: int = 224,
                     dropout_rate: float = 0.5, device: str = 'cuda') -> MalaysianProductCNN:
    """
    Factory function to create and initialize CNN model.

    Args:
        num_classes: Number of output classes
        input_size: Input image size
        dropout_rate: Dropout rate
        device: Device to load model on

    Returns:
        Initialized model on specified device
    """
    model = MalaysianProductCNN(
        num_classes=num_classes,
        input_size=input_size,
        dropout_rate=dropout_rate
    )
    model = model.to(device)
    return model


if __name__ == "__main__":
    # Create and analyze model
    model = MalaysianProductCNN(num_classes=5, input_size=224, dropout_rate=0.5)

    # Print architecture summary
    model.print_architecture_summary()

    # Test forward pass
    print("\nTesting forward pass...")
    x = torch.randn(2, 3, 224, 224)
    output = model(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Expected output shape: [2, 5]")

    # Print full architecture using PyTorch's built-in
    print("\n" + "="*80)
    print("PYTORCH MODEL SUMMARY")
    print("="*80)
    try:
        from torchsummary import summary
        summary(model, input_size=(3, 224, 224))
    except ImportError:
        print("Install torchsummary for detailed model summary:")
        print("pip install torchsummary")
