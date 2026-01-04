"""
Inference Script
Maritime SAR Object Detection Project

Run inference on images using trained models
"""

import argparse
import sys
from pathlib import Path
import torch
from ultralytics import YOLO, RTDETR
import cv2
import numpy as np
from tqdm import tqdm

sys.path.append(str(Path(__file__).parent))
from utils import print_device_info


def predict_yolo(model_path, source, output_dir, conf=0.25, device='0', save=True, show=False):
    """
    Run inference using YOLO model (YOLOv8, YOLO11, RT-DETR).

    Args:
        model_path: Path to model weights
        source: Input source (image, directory, or video)
        output_dir: Output directory for predictions
        conf: Confidence threshold
        device: Device to use
        save: Save annotated images
        show: Display results
    """
    print(f"\nLoading model: {model_path}")

    # Load model
    if 'rtdetr' in str(model_path).lower():
        model = RTDETR(model_path)
    else:
        model = YOLO(model_path)

    print(f"✓ Model loaded")

    # Create output directory
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    print(f"Output directory: {output_path}")

    # Run prediction
    print(f"\nRunning inference on: {source}")
    results = model.predict(
        source=source,
        conf=conf,
        device=device,
        save=save,
        project=str(output_path.parent),
        name=output_path.name,
        exist_ok=True,
        show=show,
        verbose=True,
    )

    print(f"\n✓ Inference complete")
    print(f"Results saved to: {output_path}")

    return results


def predict_retinanet(model_path, source, output_dir, conf=0.25, device='cuda'):
    """
    Run inference using RetinaNet model.

    Args:
        model_path: Path to model checkpoint
        source: Input source (image or directory)
        output_dir: Output directory for predictions
        conf: Confidence threshold
        device: Device to use
    """
    print(f"\nLoading RetinaNet model: {model_path}")
    print("Note: RetinaNet inference requires custom implementation.")
    print("For full functionality, use YOLO models.")

    # TODO: Implement proper RetinaNet inference
    # This would require loading the model and processing images

    print("RetinaNet inference not fully implemented yet.")
    return None


def main():
    parser = argparse.ArgumentParser(description='Run inference on images using trained model')
    parser.add_argument('--model', type=str, required=True,
                        help='Path to model weights')
    parser.add_argument('--source', type=str, required=True,
                        help='Input source (image file, directory, or video)')
    parser.add_argument('--output', type=str, default='predictions',
                        help='Output directory (default: predictions)')
    parser.add_argument('--model-type', type=str, choices=['yolov8', 'yolo11', 'rtdetr', 'retinanet'],
                        help='Model type (auto-detected if not specified)')
    parser.add_argument('--conf', type=float, default=0.25,
                        help='Confidence threshold (default: 0.25)')
    parser.add_argument('--device', type=str, default='0',
                        help='Device (0, 1, cpu, etc.)')
    parser.add_argument('--no-save', action='store_true',
                        help='Do not save annotated images')
    parser.add_argument('--show', action='store_true',
                        help='Display results')

    args = parser.parse_args()

    # Print device info
    print_device_info()

    # Check if model exists
    model_path = Path(args.model)
    if not model_path.exists():
        print(f"ERROR: Model not found: {model_path}")
        sys.exit(1)

    # Check if source exists
    source_path = Path(args.source)
    if not source_path.exists():
        print(f"ERROR: Source not found: {source_path}")
        sys.exit(1)

    # Auto-detect model type if not specified
    if args.model_type is None:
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

    # Run prediction
    if args.model_type in ['yolov8', 'yolo11', 'rtdetr']:
        results = predict_yolo(
            model_path=args.model,
            source=args.source,
            output_dir=args.output,
            conf=args.conf,
            device=args.device,
            save=not args.no_save,
            show=args.show,
        )
    else:  # retinanet
        results = predict_retinanet(
            model_path=args.model,
            source=args.source,
            output_dir=args.output,
            conf=args.conf,
            device=args.device,
        )

    if results is None:
        print("Inference failed.")
        sys.exit(1)

    # Count detections
    if args.model_type in ['yolov8', 'yolo11', 'rtdetr']:
        total_detections = sum(len(r.boxes) for r in results)
        print(f"\nTotal detections: {total_detections}")

    print("\n✓ Done!")
    sys.exit(0)


if __name__ == '__main__':
    main()
