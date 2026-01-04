"""
Model Evaluation Script
Maritime SAR Object Detection Project

Evaluate trained models on test dataset
"""

import argparse
import sys
from pathlib import Path
import torch
from ultralytics import YOLO, RTDETR
import json
import yaml

sys.path.append(str(Path(__file__).parent))
from utils import (
    print_device_info,
    validate_dataset_path,
    save_results_summary,
    TrainingTimer,
)


def evaluate_yolo_model(model_path, dataset, device='0'):
    """
    Evaluate YOLO model (YOLOv8, YOLO11, RT-DETR).

    Args:
        model_path: Path to model weights
        dataset: Dataset name
        device: Device to use

    Returns:
        Dictionary with evaluation metrics
    """
    print(f"\nEvaluating YOLO model: {model_path}")

    # Load model
    if 'rtdetr' in str(model_path).lower():
        model = RTDETR(model_path)
    else:
        model = YOLO(model_path)

    # Validate dataset path
    valid, data_path = validate_dataset_path(dataset)
    if not valid:
        print(f"ERROR: {data_path}")
        return None

    # Run evaluation
    print("Running validation...")
    results = model.val(data=data_path, device=device, verbose=True)

    # Extract metrics
    metrics = {
        'mAP50': float(results.box.map50) if hasattr(results.box, 'map50') else None,
        'mAP50-95': float(results.box.map) if hasattr(results.box, 'map') else None,
        'precision': float(results.box.p[0]) if hasattr(results.box, 'p') else None,
        'recall': float(results.box.r[0]) if hasattr(results.box, 'r') else None,
        'f1': None,
    }

    # Calculate F1 score
    if metrics['precision'] and metrics['recall']:
        metrics['f1'] = 2 * (metrics['precision'] * metrics['recall']) / (metrics['precision'] + metrics['recall'])

    return metrics


def evaluate_retinanet_model(model_path, dataset, device='cuda'):
    """
    Evaluate RetinaNet model.

    Args:
        model_path: Path to model checkpoint
        dataset: Dataset name
        device: Device to use

    Returns:
        Dictionary with evaluation metrics
    """
    print(f"\nEvaluating RetinaNet model: {model_path}")
    print("Note: RetinaNet evaluation requires custom implementation.")
    print("For now, returning placeholder metrics.")

    # TODO: Implement proper RetinaNet evaluation
    # This would require loading the model and running inference

    return {
        'mAP50': None,
        'mAP50-95': None,
        'precision': None,
        'recall': None,
        'f1': None,
        'note': 'RetinaNet evaluation not fully implemented',
    }


def main():
    parser = argparse.ArgumentParser(description='Evaluate trained model on dataset')
    parser.add_argument('--model', type=str, required=True,
                        help='Path to model weights')
    parser.add_argument('--dataset', type=str, required=True, choices=['hrsid', 'ssdd'],
                        help='Dataset to evaluate on')
    parser.add_argument('--model-type', type=str, choices=['yolov8', 'yolo11', 'rtdetr', 'retinanet'],
                        help='Model type (auto-detected if not specified)')
    parser.add_argument('--device', type=str, default='0',
                        help='Device (0, 1, cpu, etc.)')
    parser.add_argument('--output', type=str, default=None,
                        help='Output file for results (JSON)')

    args = parser.parse_args()

    # Print device info
    print_device_info()

    # Auto-detect model type if not specified
    model_path = Path(args.model)
    if not model_path.exists():
        print(f"ERROR: Model not found: {model_path}")
        sys.exit(1)

    if args.model_type is None:
        # Try to detect from path
        model_path_str = str(model_path).lower()
        if 'yolov8' in model_path_str:
            args.model_type = 'yolov8'
        elif 'yolo11' in model_path_str:
            args.model_type = 'yolo11'
        elif 'rtdetr' in model_path_str or 'rfdetr' in model_path_str:
            args.model_type = 'rtdetr'
        elif 'retinanet' in model_path_str:
            args.model_type = 'retinanet'
        else:
            print("ERROR: Could not auto-detect model type. Please specify --model-type")
            sys.exit(1)

    print(f"Model type: {args.model_type.upper()}")

    # Start timer
    timer = TrainingTimer()
    timer.start()

    # Run evaluation
    if args.model_type in ['yolov8', 'yolo11', 'rtdetr']:
        metrics = evaluate_yolo_model(args.model, args.dataset, args.device)
    else:  # retinanet
        metrics = evaluate_retinanet_model(args.model, args.dataset, args.device)

    timer.stop()

    if metrics is None:
        print("Evaluation failed.")
        sys.exit(1)

    # Prepare results
    results = {
        'model_path': str(model_path),
        'model_type': args.model_type,
        'dataset': args.dataset,
        'metrics': metrics,
        'evaluation_time': timer.formatted(),
    }

    # Print results
    print("\n" + "="*60)
    print("EVALUATION RESULTS")
    print("="*60)
    print(f"Model: {args.model_type.upper()}")
    print(f"Dataset: {args.dataset.upper()}")
    print(f"Evaluation Time: {timer.formatted()}")
    print("-" * 60)
    print("Metrics:")
    for key, value in metrics.items():
        if value is not None:
            if isinstance(value, float):
                print(f"  {key}: {value:.4f}")
            else:
                print(f"  {key}: {value}")
        else:
            print(f"  {key}: N/A")
    print("="*60 + "\n")

    # Save to file if specified
    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"Results saved to: {output_path}")

    sys.exit(0)


if __name__ == '__main__':
    main()
