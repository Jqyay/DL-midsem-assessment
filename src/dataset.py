"""
Dataset preparation, augmentation, and DataLoader for Malaysian product recognition.
"""

import os
import yaml
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Tuple, Dict, List
from collections import Counter

import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import transforms
from torchvision.transforms import v2
from PIL import Image
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split


class MalaysianProductDataset(Dataset):
    """Custom PyTorch Dataset for Malaysian product images."""

    def __init__(self, image_paths: List[str], labels: List[int], transform=None):
        """
        Args:
            image_paths: List of image file paths
            labels: List of class labels (0-4 for 5 classes)
            transform: torchvision transforms to apply
        """
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        # Load image
        img_path = self.image_paths[idx]
        image = Image.open(img_path).convert('RGB')

        # Apply transforms
        if self.transform:
            image = self.transform(image)

        label = self.labels[idx]
        return image, label


class DatasetManager:
    """Manages dataset preparation, splitting, and augmentation."""

    # Malaysian product categories
    CATEGORIES = ['Roti Canai', 'Nasi Lemak', 'Teh Tarik', 'Durian', 'Char Kuay Teow', 'Hokkien Mee']
    NUM_CLASSES = len(CATEGORIES)
    MIN_IMAGES_PER_CLASS = 100

    def __init__(self, config_path: str = "config.yaml"):
        """Initialize dataset manager with configuration."""
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)

        self.dataset_config = self.config['dataset']
        self.aug_config = self.config['augmentation']
        self.prep_config = self.config['preprocessing']

        self.raw_path = Path(self.dataset_config['raw_path'])
        self.processed_path = Path(self.dataset_config['processed_path'])
        self.splits_path = Path(self.dataset_config['splits_path'])

    def get_augmentation_transforms(self, augment: bool = True):
        """
        Get data augmentation transforms.

        Args:
            augment: Whether to apply augmentation

        Returns:
            Composed transforms
        """
        if augment:
            transforms_list = [
                transforms.RandomRotation(self.aug_config['rotation_degrees']),
                transforms.RandomHorizontalFlip(p=0.5 if self.aug_config['horizontal_flip'] else 0.0),
                transforms.ColorJitter(
                    brightness=self.aug_config['brightness_factor'],
                    contrast=self.aug_config['contrast_factor']
                ),
                transforms.RandomAffine(
                    degrees=self.aug_config['affine_degrees'],
                    translate=tuple(self.aug_config['affine_translate']),
                    scale=tuple(self.aug_config['affine_scale'])
                ),
            ]
        else:
            transforms_list = []

        transforms_list.extend([
            transforms.Resize((self.prep_config['input_size'], self.prep_config['input_size'])),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=self.prep_config['normalize_mean'],
                std=self.prep_config['normalize_std']
            )
        ])

        return transforms.Compose(transforms_list)

    def organize_dataset(self):
        """
        Organize dataset by class from raw directory.
        Expected structure: raw/class_name/*.jpg

        Returns:
            Dictionary with class -> image paths mapping
        """
        class_images = {}

        for category in self.CATEGORIES:
            category_path = self.raw_path / category
            if not category_path.exists():
                print(f"Warning: {category_path} does not exist. Run data collection first.")
                class_images[category] = []
                continue

            # Collect all image files
            image_files = list(category_path.glob('*.jpg')) + \
                         list(category_path.glob('*.jpeg')) + \
                         list(category_path.glob('*.png'))

            class_images[category] = [str(img_path) for img_path in image_files]

            num_images = len(class_images[category])
            status = "✓" if num_images >= self.MIN_IMAGES_PER_CLASS else "✗"
            print(f"{status} {category}: {num_images} images " +
                  f"({'OK' if num_images >= self.MIN_IMAGES_PER_CLASS else 'NEED MORE'})")

        return class_images

    def create_train_val_test_splits(self, class_images: Dict[str, List[str]]) -> Dict:
        """
        Create stratified train/val/test splits. # fix imbalance by stratify (Random split output an imbalance validation dataset with 3.62x ratio)

        Args:
            class_images: Dictionary mapping class names to image paths

        Returns:
            Dictionary with 'train', 'val', 'test' keys containing (paths, labels)
        """
        all_image_paths = []
        all_labels = []
        label_to_idx = {cat: idx for idx, cat in enumerate(self.CATEGORIES)}

        for category, image_paths in class_images.items():
            label = label_to_idx[category]
            all_image_paths.extend(image_paths)
            all_labels.extend([label] * len(image_paths))

        # Convert to numpy for easier indexing
        all_image_paths = np.array(all_image_paths)
        all_labels = np.array(all_labels)

        # 1. First split: Split off the Test set (e.g., 15%)
        # The 'stratify' parameter ensures each class is represented proportionally
        train_val_paths, test_paths, train_val_labels, test_labels = train_test_split(
            all_image_paths, 
            all_labels, 
            test_size=self.dataset_config['test_split'], 
            stratify=all_labels, 
            random_state=self.config['training']['seed']
        )

        # 2. Second split: Split remaining data into Train and Val
        # We calculate the relative size of val compared to the remaining (train + val)
        relative_val_size = self.dataset_config['val_split'] / (1 - self.dataset_config['test_split'])
        
        train_paths, val_paths, train_labels, val_labels = train_test_split(
            train_val_paths, 
            train_val_labels, 
            test_size=relative_val_size, 
            stratify=train_val_labels, 
            random_state=self.config['training']['seed']
        )

        splits = {
            'train': {'paths': train_paths.tolist(), 'labels': train_labels.tolist()},
            'val': {'paths': val_paths.tolist(), 'labels': val_labels.tolist()},
            'test': {'paths': test_paths.tolist(), 'labels': test_labels.tolist()}
        }

        return splits, label_to_idx

    def analyze_class_imbalance(self, splits: Dict) -> Dict:
        """
        Analyze class imbalance in dataset.

        Args:
            splits: Dictionary with train/val/test splits

        Returns:
            Dictionary with imbalance statistics
        """
        imbalance_analysis = {}

        for split_name, split_data in splits.items():
            labels = split_data['labels']
            label_counts = Counter(labels)

            imbalance_analysis[split_name] = {
                'counts': dict(label_counts),
                'class_names': [self.CATEGORIES[i] for i in range(self.NUM_CLASSES)],
                'distribution': {self.CATEGORIES[i]: label_counts.get(i, 0)
                                for i in range(self.NUM_CLASSES)},
                'imbalance_ratio': max(label_counts.values()) / min(label_counts.values())
                if label_counts else 1.0
            }

        return imbalance_analysis

    def get_weighted_sampler(self, labels: List[int]) -> WeightedRandomSampler:
        """
        Create weighted sampler to handle class imbalance.

        Args:
            labels: List of class labels

        Returns:
            WeightedRandomSampler for balanced sampling
        """
        label_counts = Counter(labels)
        weights = [1.0 / label_counts[label] for label in labels]
        weights = torch.tensor(weights, dtype=torch.float32)

        sampler = WeightedRandomSampler(
            weights=weights,
            num_samples=len(weights),
            replacement=True
        )

        return sampler

    def get_dataloaders(self, splits: Dict, batch_size: int = 32,
                       num_workers: int = 4) -> Tuple[DataLoader, DataLoader, DataLoader]:
        """
        Get training, validation, and test dataloaders.

        Args:
            splits: Dictionary with train/val/test splits
            batch_size: Batch size for dataloaders
            num_workers: Number of worker processes

        Returns:
            Tuple of (train_loader, val_loader, test_loader)
        """
        # Get transforms
        train_transform = self.get_augmentation_transforms(augment=True)
        eval_transform = self.get_augmentation_transforms(augment=False)

        # Create datasets
        train_dataset = MalaysianProductDataset(
            image_paths=splits['train']['paths'],
            labels=splits['train']['labels'],
            transform=train_transform
        )

        val_dataset = MalaysianProductDataset(
            image_paths=splits['val']['paths'],
            labels=splits['val']['labels'],
            transform=eval_transform
        )

        test_dataset = MalaysianProductDataset(
            image_paths=splits['test']['paths'],
            labels=splits['test']['labels'],
            transform=eval_transform
        )

        # Create weighted sampler for training
        train_sampler = self.get_weighted_sampler(splits['train']['labels'])

        # Create dataloaders
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            sampler=train_sampler,
            num_workers=num_workers,
            pin_memory=True
        )

        val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True
        )

        test_loader = DataLoader(
            test_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True
        )

        return train_loader, val_loader, test_loader

    def visualize_dataset_statistics(self, imbalance_analysis: Dict, save_path: str = None):
        """
        Visualize class distribution and imbalance.

        Args:
            imbalance_analysis: Dictionary with imbalance statistics
            save_path: Path to save visualization
        """
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))

        for idx, (split_name, split_data) in enumerate(imbalance_analysis.items()):
            distribution = split_data['distribution']
            classes = list(distribution.keys())
            counts = list(distribution.values())

            axes[idx].bar(range(len(classes)), counts, color='steelblue', alpha=0.7)
            axes[idx].set_xticks(range(len(classes)))
            axes[idx].set_xticklabels(classes, rotation=45, ha='right')
            axes[idx].set_ylabel('Number of Images')
            axes[idx].set_title(f'{split_name.upper()} Set Distribution\n' +
                               f'(Imbalance Ratio: {split_data["imbalance_ratio"]:.2f}x)')
            axes[idx].grid(axis='y', alpha=0.3)

            # Add count labels on bars
            for i, count in enumerate(counts):
                axes[idx].text(i, count + 1, str(count), ha='center', va='bottom')

        plt.tight_layout()

        if save_path:
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Saved visualization to {save_path}")
        else:
            plt.show()

        plt.close()

    def visualize_augmented_samples(self, train_loader: DataLoader,
                                    num_samples: int = 8, save_path: str = None):
        """
        Visualize augmented training samples.

        Args:
            train_loader: Training dataloader
            num_samples: Number of samples to visualize
            save_path: Path to save visualization
        """
        # Get a batch from training loader
        images, labels = next(iter(train_loader))

        # Get first num_samples
        images = images[:num_samples]
        labels = labels[:num_samples]

        # Denormalize images for visualization
        mean = torch.tensor(self.prep_config['normalize_mean']).view(3, 1, 1)
        std = torch.tensor(self.prep_config['normalize_std']).view(3, 1, 1)

        images = images * std + mean
        images = torch.clamp(images, 0, 1)

        # Plot
        fig, axes = plt.subplots(2, 4, figsize=(15, 8))
        axes = axes.flatten()

        for idx in range(num_samples):
            img = images[idx].permute(1, 2, 0).numpy()
            label = labels[idx].item()
            class_name = self.CATEGORIES[label]

            axes[idx].imshow(img)
            axes[idx].set_title(class_name)
            axes[idx].axis('off')

        plt.tight_layout()

        if save_path:
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Saved augmented samples to {save_path}")
        else:
            plt.show()

        plt.close()


if __name__ == "__main__":
    # Example usage
    print("=" * 60)
    print("DATASET PREPARATION - Malaysian Product Recognition")
    print("=" * 60)

    # Initialize dataset manager
    manager = DatasetManager(config_path="config.yaml")

    # Organize dataset
    print("\n[1] Organizing dataset by class...")
    class_images = manager.organize_dataset()

    # Create splits
    print("\n[2] Creating train/val/test splits...")
    splits, label_to_idx = manager.create_train_val_test_splits(class_images)

    for split_name, split_data in splits.items():
        print(f"  {split_name}: {len(split_data['paths'])} images")

    # Analyze class imbalance
    print("\n[3] Analyzing class imbalance...")
    imbalance_analysis = manager.analyze_class_imbalance(splits)

    for split_name, analysis in imbalance_analysis.items():
        print(f"\n  {split_name.upper()}:")
        for class_name, count in analysis['distribution'].items():
            print(f"    {class_name}: {count}")
        print(f"    Imbalance Ratio: {analysis['imbalance_ratio']:.2f}x")

    # Get dataloaders
    print("\n[4] Creating dataloaders...")
    train_loader, val_loader, test_loader = manager.get_dataloaders(
        splits,
        batch_size=32,
        num_workers=0
    )
    print(f"  Train batches: {len(train_loader)}")
    print(f"  Val batches: {len(val_loader)}")
    print(f"  Test batches: {len(test_loader)}")

    # Visualize
    print("\n[5] Generating visualizations...")
    manager.visualize_dataset_statistics(
        imbalance_analysis,
        save_path="results/analysis/dataset_distribution.png"
    )

    print("\n[6] Visualizing augmented samples...")
    manager.visualize_augmented_samples(
        train_loader,
        num_samples=8,
        save_path="results/analysis/augmented_samples.png"
    )

    print("\n" + "=" * 60)
    print("Dataset preparation complete!")
    print("=" * 60)
