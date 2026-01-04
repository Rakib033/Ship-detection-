"""
Utility functions for GPU training
Maritime SAR Object Detection Project
"""

import os
import json
import csv
import yaml
import time
from datetime import datetime
from pathlib import Path
import torch
import numpy as np
from typing import Dict, List, Tuple, Optional


def get_device_info() -> Dict[str, str]:
    """
    Get detailed device information (GPU/CPU).

    Returns:
        Dictionary with device information
    """
    device_info = {
        'device': 'cuda' if torch.cuda.is_available() else 'cpu',
        'cuda_available': torch.cuda.is_available(),
    }

    if torch.cuda.is_available():
        device_info.update({
            'gpu_count': torch.cuda.device_count(),
            'gpu_name': torch.cuda.get_device_name(0),
            'cuda_version': torch.version.cuda,
            'cudnn_version': torch.backends.cudnn.version(),
            'total_memory_gb': round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 2),
        })

    return device_info


def print_device_info():
    """Print device information in formatted way."""
    info = get_device_info()

    print("\n" + "="*60)
    print("DEVICE INFORMATION")
    print("="*60)

    if info['cuda_available']:
        print(f"[OK] GPU Training Enabled")
        print(f"  Device: {info['device']}")
        print(f"  GPU: {info['gpu_name']}")
        print(f"  GPU Count: {info['gpu_count']}")
        print(f"  VRAM: {info['total_memory_gb']} GB")
        print(f"  CUDA Version: {info['cuda_version']}")
        print(f"  cuDNN Version: {info['cudnn_version']}")
    else:
        print(f"[X] No GPU detected - using CPU")
        print(f"  WARNING: Training will be very slow on CPU!")
        print(f"  Consider using Kaggle or Google Colab for free GPU.")

    print("="*60 + "\n")


def create_output_dirs(base_dir: str, dataset: str, model_name: str) -> Dict[str, Path]:
    """
    Create output directory structure for training.

    Args:
        base_dir: Base output directory
        dataset: Dataset name (hrsid or ssdd)
        model_name: Model name (yolov8, yolo11, rfdetr, retinanet)

    Returns:
        Dictionary with paths to created directories
    """
    base_path = Path(base_dir)
    model_path = base_path / dataset.upper() / model_name

    # Create directories
    dirs = {
        'base': model_path,
        'weights': model_path / 'weights',
        'logs': model_path / 'logs',
        'predictions': model_path / 'predictions',
        'visualizations': model_path / 'visualizations',
    }

    for dir_path in dirs.values():
        dir_path.mkdir(parents=True, exist_ok=True)

    return dirs


def validate_dataset_path(dataset: str) -> Tuple[bool, str]:
    """
    Validate dataset path and return data.yaml path with absolute paths.

    Args:
        dataset: Dataset name (hrsid or ssdd)

    Returns:
        Tuple of (is_valid, data_yaml_path)
    """
    dataset = dataset.lower()
    if dataset not in ['hrsid', 'ssdd']:
        return False, f"Invalid dataset: {dataset}. Must be 'hrsid' or 'ssdd'"

    # Get the directory where this script is located
    script_dir = Path(__file__).resolve().parent
    
    # Build path relative to script directory, going up one level to project root
    project_root = script_dir.parent
    data_dir = project_root / 'data' / dataset
    data_yaml_path = data_dir / 'data.yaml'
    
    # Check if path exists
    if not data_yaml_path.exists():
        return False, f"Dataset not found at: {data_yaml_path}"
    
    # Load the YAML and update paths to be absolute
    with open(data_yaml_path, 'r') as f:
        yaml_content = yaml.safe_load(f)
    
    # Set the path to the absolute data directory
    yaml_content['path'] = str(data_dir.resolve())
    
    # Create a temporary YAML file with absolute paths in a temp location
    temp_yaml_path = Path(data_dir) / 'data_absolute.yaml'
    with open(temp_yaml_path, 'w') as f:
        yaml.dump(yaml_content, f)
    
    return True, str(temp_yaml_path.resolve())


def log_training_config(config: Dict, output_dir: Path):
    """
    Log training configuration to YAML file.

    Args:
        config: Configuration dictionary
        output_dir: Output directory path
    """
    config_path = output_dir / 'config.yaml'

    # Add timestamp
    config['timestamp'] = datetime.now().isoformat()
    config['device_info'] = get_device_info()

    with open(config_path, 'w') as f:
        yaml.dump(config, f, default_flow_style=False)

    print(f"Training configuration saved to: {config_path}")


def save_metrics_csv(metrics: List[Dict], output_dir: Path, filename: str = 'metrics.csv'):
    """
    Save training metrics to CSV file.

    Args:
        metrics: List of metric dictionaries
        output_dir: Output directory path
        filename: Output filename
    """
    if not metrics:
        return

    csv_path = output_dir / filename

    # Get all keys from all metric dicts
    all_keys = set()
    for m in metrics:
        all_keys.update(m.keys())

    fieldnames = sorted(list(all_keys))

    with open(csv_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(metrics)

    print(f"Metrics saved to: {csv_path}")


def save_results_summary(results: Dict, output_dir: Path):
    """
    Save training results summary to JSON and text files.

    Args:
        results: Results dictionary
        output_dir: Output directory path
    """
    # Save JSON
    json_path = output_dir / 'results_summary.json'
    with open(json_path, 'w') as f:
        json.dump(results, f, indent=2)

    # Save text summary
    txt_path = output_dir / 'results_summary.txt'
    with open(txt_path, 'w') as f:
        f.write("="*60 + "\n")
        f.write("TRAINING RESULTS SUMMARY\n")
        f.write("="*60 + "\n\n")

        for key, value in results.items():
            if isinstance(value, dict):
                f.write(f"\n{key}:\n")
                for k, v in value.items():
                    f.write(f"  {k}: {v}\n")
            else:
                f.write(f"{key}: {value}\n")

        f.write("\n" + "="*60 + "\n")

    print(f"Results summary saved to: {json_path} and {txt_path}")


def format_time(seconds: float) -> str:
    """
    Format seconds to human-readable time string.

    Args:
        seconds: Time in seconds

    Returns:
        Formatted time string
    """
    if seconds < 60:
        return f"{seconds:.1f}s"
    elif seconds < 3600:
        minutes = seconds / 60
        return f"{minutes:.1f}m"
    elif seconds < 86400:
        hours = seconds / 3600
        return f"{hours:.1f}h"
    else:
        days = seconds / 86400
        return f"{days:.1f}d"


def estimate_training_time(dataset: str, model: str, epochs: int, batch_size: int) -> Dict[str, float]:
    """
    Estimate training time based on dataset, model, and parameters.

    Args:
        dataset: Dataset name
        model: Model name
        epochs: Number of epochs
        batch_size: Batch size

    Returns:
        Dictionary with time estimates
    """
    # Dataset sizes
    dataset_sizes = {
        'hrsid': 5603,
        'ssdd': 1160,
    }

    # Time per epoch estimates (in seconds) for batch_size=8 on RTX 3060
    time_per_epoch_base = {
        'yolov8': {'hrsid': 180, 'ssdd': 45},
        'yolo11': {'hrsid': 220, 'ssdd': 55},
        'rfdetr': {'hrsid': 600, 'ssdd': 150},
        'rtdetr': {'hrsid': 600, 'ssdd': 150},
        'retinanet': {'hrsid': 300, 'ssdd': 75},
    }

    # Get base time
    base_time = time_per_epoch_base.get(model.lower(), {}).get(dataset.lower(), 300)

    # Adjust for batch size (larger batch = faster per epoch, but less common)
    batch_adjustment = 8 / batch_size
    adjusted_time = base_time * batch_adjustment

    # Total time
    total_seconds = adjusted_time * epochs

    return {
        'seconds_per_epoch': adjusted_time,
        'total_seconds': total_seconds,
        'total_hours': total_seconds / 3600,
        'formatted': format_time(total_seconds),
    }


def check_gpu_memory(required_gb: float = 6.0) -> Tuple[bool, str]:
    """
    Check if GPU has enough memory.

    Args:
        required_gb: Required memory in GB

    Returns:
        Tuple of (has_enough, message)
    """
    if not torch.cuda.is_available():
        return False, "No GPU available"

    total_memory = torch.cuda.get_device_properties(0).total_memory / 1024**3

    if total_memory >= required_gb:
        return True, f"GPU has {total_memory:.1f} GB VRAM (required: {required_gb} GB)"
    else:
        return False, f"GPU has only {total_memory:.1f} GB VRAM (required: {required_gb} GB)"


def get_optimal_batch_size(model: str, dataset: str, vram_gb: float) -> int:
    """
    Get optimal batch size based on model and available VRAM.

    Args:
        model: Model name
        dataset: Dataset name
        vram_gb: Available VRAM in GB

    Returns:
        Recommended batch size
    """
    # Conservative batch size recommendations (reduced for workers=4 with no cache on Windows)
    batch_sizes = {
        'yolov8': {6: 4, 8: 4, 12: 8, 16: 12, 24: 16},
        'yolo11': {6: 4, 8: 4, 12: 8, 16: 12, 24: 16},
        'rfdetr': {6: 2, 8: 2, 12: 4, 16: 6, 24: 8},
        'rtdetr': {6: 2, 8: 2, 12: 4, 16: 6, 24: 8},
        'retinanet': {6: 2, 8: 2, 12: 4, 16: 6, 24: 8},
    }

    model_batches = batch_sizes.get(model.lower(), batch_sizes['yolov8'])

    # Find closest VRAM size
    vram_keys = sorted(model_batches.keys())
    for vram_key in vram_keys:
        if vram_gb <= vram_key:
            return model_batches[vram_key]

    # If VRAM is higher than all keys, return max
    return model_batches[vram_keys[-1]]


def print_training_header(model: str, dataset: str, epochs: int, batch_size: int):
    """
    Print formatted training header.

    Args:
        model: Model name
        dataset: Dataset name
        epochs: Number of epochs
        batch_size: Batch size
    """
    print("\n" + "="*60)
    print(f"TRAINING: {model.upper()} on {dataset.upper()}")
    print("="*60)
    print(f"Model: {model}")
    print(f"Dataset: {dataset}")
    print(f"Epochs: {epochs}")
    print(f"Batch Size: {batch_size}")
    print(f"Start Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    # Estimate time
    time_est = estimate_training_time(dataset, model, epochs, batch_size)
    print(f"Estimated Time: {time_est['formatted']} ({time_est['total_hours']:.1f} hours)")
    print("="*60 + "\n")


class TrainingTimer:
    """Timer for tracking training duration."""

    def __init__(self):
        self.start_time = None
        self.end_time = None

    def start(self):
        """Start the timer."""
        self.start_time = time.time()

    def stop(self):
        """Stop the timer."""
        self.end_time = time.time()

    def elapsed(self) -> float:
        """Get elapsed time in seconds."""
        if self.start_time is None:
            return 0
        end = self.end_time if self.end_time else time.time()
        return end - self.start_time

    def formatted(self) -> str:
        """Get formatted elapsed time."""
        return format_time(self.elapsed())


def clear_gpu_cache():
    """Clear GPU cache to free memory."""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


def set_random_seed(seed: int = 42):
    """
    Set random seed for reproducibility.

    Args:
        seed: Random seed value
    """
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


if __name__ == '__main__':
    # Test utilities
    print_device_info()

    # Test dataset validation
    for dataset in ['hrsid', 'ssdd']:
        valid, path = validate_dataset_path(dataset)
        print(f"{dataset}: {valid} - {path}")

    # Test time estimation
    for model in ['yolov8', 'yolo11', 'rfdetr', 'retinanet']:
        for dataset in ['hrsid', 'ssdd']:
            est = estimate_training_time(dataset, model, 50, 8)
            print(f"{model} on {dataset}: {est['formatted']}")
