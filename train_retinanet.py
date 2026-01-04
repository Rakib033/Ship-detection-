"""
RetinaNet GPU Training Script
Maritime SAR Object Detection Project
Uses torchvision implementation
"""

import argparse
import sys
import os
from pathlib import Path
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision
from torchvision.models.detection import retinanet_resnet50_fpn_v2
from torchvision.models.detection.retinanet import RetinaNetClassificationHead
import json
import yaml
from tqdm import tqdm
import numpy as np

# Add parent directory to path for utils
sys.path.append(str(Path(__file__).parent))
from utils import (
    get_device_info,
    print_device_info,
    create_output_dirs,
    validate_dataset_path,
    log_training_config,
    save_results_summary,
    print_training_header,
    TrainingTimer,
    check_gpu_memory,
    clear_gpu_cache,
)


class YOLODataset(torch.utils.data.Dataset):
    """
    Dataset class to load YOLO format data for RetinaNet training.
    """

    def __init__(self, img_dir, label_dir, transform=None):
        self.img_dir = Path(img_dir)
        self.label_dir = Path(label_dir)
        self.transform = transform
        self.imgs = list(self.img_dir.glob('*.jpg')) + list(self.img_dir.glob('*.png'))

    def __len__(self):
        return len(self.imgs)

    def __getitem__(self, idx):
        # Load image
        img_path = self.imgs[idx]
        img = torchvision.io.read_image(str(img_path))
        img = img.float() / 255.0  # Normalize to [0, 1]

        # Load labels
        label_path = self.label_dir / (img_path.stem + '.txt')
        boxes = []
        labels = []

        if label_path.exists():
            with open(label_path, 'r') as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) == 5:
                        cls, x_center, y_center, width, height = map(float, parts)

                        # Convert YOLO format to Pascal VOC format
                        img_h, img_w = img.shape[1], img.shape[2]
                        x_min = (x_center - width / 2) * img_w
                        y_min = (y_center - height / 2) * img_h
                        x_max = (x_center + width / 2) * img_w
                        y_max = (y_center + height / 2) * img_h

                        boxes.append([x_min, y_min, x_max, y_max])
                        labels.append(int(cls) + 1)  # +1 because 0 is background

        if len(boxes) == 0:
            boxes = torch.zeros((0, 4), dtype=torch.float32)
            labels = torch.zeros((0,), dtype=torch.int64)
        else:
            boxes = torch.as_tensor(boxes, dtype=torch.float32)
            labels = torch.as_tensor(labels, dtype=torch.int64)

        target = {}
        target['boxes'] = boxes
        target['labels'] = labels
        target['image_id'] = torch.tensor([idx])

        if self.transform:
            img, target = self.transform(img, target)

        return img, target


def collate_fn(batch):
    """Custom collate function for DataLoader."""
    return tuple(zip(*batch))


def train_one_epoch(model, optimizer, data_loader, device, epoch):
    """Train for one epoch."""
    model.train()
    total_loss = 0
    pbar = tqdm(data_loader, desc=f"Epoch {epoch}")

    for images, targets in pbar:
        images = [img.to(device) for img in images]
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

        # Forward pass
        loss_dict = model(images, targets)
        losses = sum(loss for loss in loss_dict.values())

        # Backward pass
        optimizer.zero_grad()
        losses.backward()
        optimizer.step()

        total_loss += losses.item()
        pbar.set_postfix({'loss': losses.item()})

    return total_loss / len(data_loader)


def evaluate(model, data_loader, device):
    """Evaluate model on validation set."""
    model.eval()
    all_boxes = []
    all_labels = []
    all_scores = []

    with torch.no_grad():
        for images, targets in tqdm(data_loader, desc="Evaluating"):
            images = [img.to(device) for img in images]
            outputs = model(images)

            for output in outputs:
                all_boxes.append(output['boxes'].cpu().numpy())
                all_labels.append(output['labels'].cpu().numpy())
                all_scores.append(output['scores'].cpu().numpy())

    return all_boxes, all_labels, all_scores


def train_retinanet(
    dataset: str,
    epochs: int = 100,
    batch: int = 4,
    imgsz: int = 640,
    lr: float = 0.001,
    patience: int = 20,
    save_period: int = 10,
    device: str = None,
    project: str = 'model_output_gpu',
):
    """
    Train RetinaNet model on specified dataset.

    Args:
        dataset: Dataset name (hrsid or ssdd)
        epochs: Number of training epochs
        batch: Batch size
        imgsz: Input image size
        lr: Learning rate
        patience: Early stopping patience
        save_period: Save checkpoint every N epochs
        device: Device to use (None for auto)
        project: Project directory
    """
    # Print device info
    print_device_info()

    # Check GPU memory
    has_memory, msg = check_gpu_memory(required_gb=8.0)
    if not has_memory and torch.cuda.is_available():
        print(f"WARNING: {msg}")
        print("Consider reducing batch size.")

    # Validate dataset
    valid, data_path = validate_dataset_path(dataset)
    if not valid:
        print(f"ERROR: {data_path}")
        return False

    print(f"✓ Dataset found: {data_path}")

    # Load data.yaml to get paths
    with open(data_path, 'r') as f:
        data_config = yaml.safe_load(f)

    # Set device
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        # Handle device strings like '0', '1', 'cuda', 'cpu'
        if device in ['0', '1', '2', '3']:
            device = torch.device(f'cuda:{device}')
        elif device == 'cuda':
            device = torch.device('cuda')
        elif device == 'cpu':
            device = torch.device('cpu')
        else:
            device = torch.device(device)

    print(f"Using device: {device}")

    # Use absolute path for project
    project_abs = Path(project).resolve()

    # Print training header
    print_training_header('retinanet', dataset, epochs, batch)

    # Create output directories
    output_dirs = create_output_dirs(str(project_abs), dataset.upper(), 'retinanet')
    print(f"Output directory: {output_dirs['base']}")

    # Training configuration
    train_config = {
        'model': 'retinanet_resnet50_fpn_v2',
        'dataset': dataset,
        'data_path': data_path,
        'epochs': epochs,
        'batch': batch,
        'lr': lr,
        'patience': patience,
        'save_period': save_period,
        'device': str(device),
    }

    # Log configuration
    log_training_config(train_config, output_dirs['base'])

    # Load datasets
    print("\nPreparing datasets...")
    base_path = Path(data_path).parent

    train_dataset = YOLODataset(
        img_dir=base_path / 'images' / 'train',
        label_dir=base_path / 'labels' / 'train',
    )

    val_dataset = YOLODataset(
        img_dir=base_path / 'images' / 'val',
        label_dir=base_path / 'labels' / 'val',
    )

    print(f"Train set: {len(train_dataset)} images")
    print(f"Val set: {len(val_dataset)} images")

    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch,
        shuffle=True,
        num_workers=4,  # Set to 0 to avoid Windows multiprocessing memory issues
        collate_fn=collate_fn,
        persistent_workers=False,  # Disabled since workers=0
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch,
        shuffle=False,
        num_workers=4,  # Set to 0 to avoid Windows multiprocessing memory issues
        collate_fn=collate_fn,
        persistent_workers=False,  # Disabled since workers=0
    )

    # Load model
    print("\nLoading RetinaNet model...")
    model = retinanet_resnet50_fpn_v2(pretrained=True)

    # Modify head for single class (ship) + background
    num_classes = 2  # 1 class + background
    num_anchors = model.head.classification_head.num_anchors

    model.head.classification_head = RetinaNetClassificationHead(
        in_channels=256,
        num_anchors=num_anchors,
        num_classes=num_classes,
    )

    model.to(device)
    print(f"✓ Model loaded and moved to {device}")

    # Optimizer
    optimizer = optim.AdamW(model.parameters(), lr=lr)

    # Learning rate scheduler
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=patience//2
    )

    # Start timer
    timer = TrainingTimer()
    timer.start()

    # Training loop
    print("\nStarting training...\n")
    best_loss = float('inf')
    patience_counter = 0

    try:
        for epoch in range(1, epochs + 1):
            # Train
            train_loss = train_one_epoch(model, optimizer, train_loader, device, epoch)
            print(f"Epoch {epoch}/{epochs} - Train Loss: {train_loss:.4f}")

            # Update learning rate
            scheduler.step(train_loss)

            # Save checkpoint
            if epoch % save_period == 0 or epoch == epochs:
                checkpoint_path = output_dirs['weights'] / f'epoch_{epoch}.pt'
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'loss': train_loss,
                }, checkpoint_path)
                print(f"Checkpoint saved: {checkpoint_path}")

            # Early stopping
            if train_loss < best_loss:
                best_loss = train_loss
                patience_counter = 0
                # Save best model
                best_path = output_dirs['weights'] / 'best.pt'
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'loss': train_loss,
                }, best_path)
                print(f"✓ Best model saved (loss: {best_loss:.4f})")
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    print(f"\nEarly stopping triggered after {epoch} epochs")
                    break

        # Stop timer
        timer.stop()

        print(f"\n✓ Training completed in {timer.formatted()}")

        # Save final model
        final_path = output_dirs['weights'] / 'last.pt'
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'loss': train_loss,
        }, final_path)

        # Prepare results summary
        results_summary = {
            'model': 'retinanet',
            'dataset': dataset,
            'training_time_seconds': timer.elapsed(),
            'training_time_formatted': timer.formatted(),
            'final_metrics': {
                'best_loss': float(best_loss),
                'final_loss': float(train_loss),
            },
            'best_model_path': str(output_dirs['weights'] / 'best.pt'),
            'last_model_path': str(final_path),
            'device': str(device),
        }

        # Save results
        save_results_summary(results_summary, output_dirs['base'])

        print("\n" + "="*60)
        print("TRAINING SUMMARY")
        print("="*60)
        print(f"Model: RetinaNet")
        print(f"Dataset: {dataset.upper()}")
        print(f"Training Time: {timer.formatted()}")
        print(f"Best Loss: {best_loss:.4f}")
        print(f"Best Model: {results_summary['best_model_path']}")
        print("="*60 + "\n")

        # Clear GPU cache
        clear_gpu_cache()

        return True

    except Exception as e:
        timer.stop()
        print(f"\n✗ Training failed after {timer.formatted()}")
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()

        # Clear GPU cache
        clear_gpu_cache()

        return False


def main():
    parser = argparse.ArgumentParser(description='Train RetinaNet on maritime SAR dataset')
    parser.add_argument('--dataset', type=str, required=True, choices=['hrsid', 'ssdd'],
                        help='Dataset to train on')
    parser.add_argument('--epochs', type=int, default=100,
                        help='Number of training epochs (default: 100)')
    parser.add_argument('--batch', type=int, default=4,
                        help='Batch size (default: 4)')
    parser.add_argument('--imgsz', type=int, default=640,
                        help='Input image size (default: 640)')
    parser.add_argument('--lr', type=float, default=0.001,
                        help='Learning rate (default: 0.001)')
    parser.add_argument('--patience', type=int, default=20,
                        help='Early stopping patience (default: 20)')
    parser.add_argument('--save-period', type=int, default=10,
                        help='Save checkpoint every N epochs (default: 10)')
    parser.add_argument('--device', type=str, default=None,
                        help='Device (cuda, cpu). Auto-detected if not specified')
    parser.add_argument('--project', type=str, default='model_output_gpu',
                        help='Project directory (default: model_output_gpu)')

    args = parser.parse_args()

    success = train_retinanet(
        dataset=args.dataset,
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        lr=args.lr,
        patience=args.patience,
        save_period=args.save_period,
        device=args.device,
        project=args.project,
    )

    sys.exit(0 if success else 1)


if __name__ == '__main__':
    main()
