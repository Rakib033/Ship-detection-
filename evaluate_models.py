#!/usr/bin/env python3
"""
Maritime SAR Object Detection - Model Evaluation Script
Evaluates YOLO models (YOLO11, YOLOv8, RT-DETR, RetinaNet) on SSDD and HRSID datasets
Generates comprehensive statistics and comparison metrics
"""

import os
import sys
import json
import time
import argparse
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional

try:
    from ultralytics import YOLO
    import torch
    import pandas as pd
except ImportError as e:
    print(f"Error: Missing required package - {e}")
    print("Please install: pip install -r requirements_inference_py311.txt")
    sys.exit(1)


class ModelEvaluator:
    """Evaluate YOLO models and generate statistics"""

    def __init__(self, output_dir: str = "evaluation_results"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        self.results = []

    def find_models(self, base_path: str = ".", patterns: List[str] = None) -> Dict[str, List[Path]]:
        """
        Discover trained model files in directory structure

        Args:
            base_path: Root directory to search
            patterns: List of model file patterns (default: ["best.pt", "last.pt"])

        Returns:
            Dictionary mapping dataset/model type to model paths
        """
        if patterns is None:
            patterns = ["best.pt", "last.pt"]

        models = {}
        base = Path(base_path)

        print(f"🔍 Searching for models in: {base.absolute()}")
        print(f"   Patterns: {patterns}")

        # Search for .pt files
        for pattern in patterns:
            for model_path in base.rglob(pattern):
                # Extract dataset and model type from path
                parts = model_path.parts

                # Try to identify dataset (SSDD, HRSID, etc.)
                dataset = "unknown"
                model_type = "unknown"

                for i, part in enumerate(parts):
                    part_upper = part.upper()
                    if "SSDD" in part_upper:
                        dataset = "SSDD"
                    elif "HRSID" in part_upper:
                        dataset = "HRSID"

                    # Identify model type
                    part_lower = part.lower()
                    if "yolo11" in part_lower:
                        model_type = "YOLO11"
                    elif "yolov8" in part_lower or "yolov8" in part_lower:
                        model_type = "YOLOv8"
                    elif "rtdetr" in part_lower or "rt-detr" in part_lower:
                        model_type = "RT-DETR"
                    elif "retinanet" in part_lower:
                        model_type = "RetinaNet"

                key = f"{dataset}_{model_type}_{pattern.replace('.pt', '')}"
                if key not in models:
                    models[key] = []
                models[key].append(model_path)

        # Print discovered models
        print(f"\n✅ Found {sum(len(v) for v in models.values())} model files:")
        for key, paths in sorted(models.items()):
            print(f"   {key}: {len(paths)} files")
            for p in paths:
                print(f"      - {p}")

        return models

    def evaluate_model(
        self,
        model_path: Path,
        data_yaml: str,
        dataset_name: str,
        model_name: str,
        device: str = "cpu",
        batch_size: int = 1,
        imgsz: int = 640
    ) -> Dict:
        """
        Evaluate a single model on a dataset

        Args:
            model_path: Path to model weights (.pt file)
            data_yaml: Path to dataset YAML configuration
            dataset_name: Name of dataset (SSDD, HRSID)
            model_name: Name of model architecture
            device: Device to use ('cpu' or 'cuda')
            batch_size: Batch size for evaluation
            imgsz: Image size for inference

        Returns:
            Dictionary containing evaluation metrics
        """
        print(f"\n{'='*70}")
        print(f"📊 Evaluating: {model_name} on {dataset_name}")
        print(f"   Model: {model_path}")
        print(f"   Data:  {data_yaml}")
        print(f"   Device: {device}")
        print(f"{'='*70}")

        try:
            # Load model
            print("Loading model...")
            start_load = time.time()
            model = YOLO(str(model_path))
            load_time = time.time() - start_load
            print(f"✅ Model loaded in {load_time:.2f}s")

            # Run validation
            print("Running validation...")
            start_val = time.time()

            results = model.val(
                data=data_yaml,
                batch=batch_size,
                imgsz=imgsz,
                device=device,
                verbose=True,
                save_json=True,
                plots=True
            )

            val_time = time.time() - start_val
            print(f"✅ Validation completed in {val_time:.2f}s")

            # Extract metrics
            metrics = {
                'timestamp': datetime.now().isoformat(),
                'dataset': dataset_name,
                'model_name': model_name,
                'model_path': str(model_path),
                'data_yaml': data_yaml,
                'device': device,
                'batch_size': batch_size,
                'image_size': imgsz,
                'load_time_s': round(load_time, 2),
                'validation_time_s': round(val_time, 2),
            }

            # Extract metrics from results
            if hasattr(results, 'results_dict'):
                res_dict = results.results_dict
            else:
                # Try to access metrics directly
                res_dict = {}
                if hasattr(results, 'box'):
                    box = results.box
                    if hasattr(box, 'map'):
                        res_dict['metrics/mAP50(B)'] = float(box.map50)
                    if hasattr(box, 'map'):
                        res_dict['metrics/mAP50-95(B)'] = float(box.map)
                    if hasattr(box, 'mp'):
                        res_dict['metrics/precision(B)'] = float(box.mp)
                    if hasattr(box, 'mr'):
                        res_dict['metrics/recall(B)'] = float(box.mr)

            # Add standard metrics
            metrics.update({
                'mAP50': res_dict.get('metrics/mAP50(B)', 0.0),
                'mAP50_95': res_dict.get('metrics/mAP50-95(B)', 0.0),
                'precision': res_dict.get('metrics/precision(B)', 0.0),
                'recall': res_dict.get('metrics/recall(B)', 0.0),
            })

            # Calculate F1 score
            if metrics['precision'] > 0 or metrics['recall'] > 0:
                metrics['f1_score'] = 2 * (metrics['precision'] * metrics['recall']) / \
                                     (metrics['precision'] + metrics['recall'] + 1e-6)
            else:
                metrics['f1_score'] = 0.0

            # Speed metrics (if available)
            if hasattr(results, 'speed'):
                speed = results.speed
                if isinstance(speed, dict):
                    metrics['preprocess_ms'] = speed.get('preprocess', 0)
                    metrics['inference_ms'] = speed.get('inference', 0)
                    metrics['postprocess_ms'] = speed.get('postprocess', 0)
                    metrics['total_ms'] = sum([
                        speed.get('preprocess', 0),
                        speed.get('inference', 0),
                        speed.get('postprocess', 0)
                    ])

            print(f"\n📈 Results:")
            print(f"   mAP50:     {metrics['mAP50']:.4f}")
            print(f"   mAP50-95:  {metrics['mAP50_95']:.4f}")
            print(f"   Precision: {metrics['precision']:.4f}")
            print(f"   Recall:    {metrics['recall']:.4f}")
            print(f"   F1 Score:  {metrics['f1_score']:.4f}")

            if 'total_ms' in metrics:
                print(f"   Speed:     {metrics['total_ms']:.2f}ms per image")

            self.results.append(metrics)
            return metrics

        except Exception as e:
            print(f"❌ Error evaluating model: {e}")
            import traceback
            traceback.print_exc()

            # Return error metrics
            error_metrics = {
                'timestamp': datetime.now().isoformat(),
                'dataset': dataset_name,
                'model_name': model_name,
                'model_path': str(model_path),
                'error': str(e),
                'status': 'failed'
            }
            self.results.append(error_metrics)
            return error_metrics

    def evaluate_all_models(
        self,
        models_dict: Dict[str, List[Path]],
        datasets: Dict[str, str],
        device: str = "cpu",
        batch_size: int = 1
    ):
        """
        Evaluate all discovered models on their respective datasets

        Args:
            models_dict: Dictionary of discovered models
            datasets: Dictionary mapping dataset names to YAML paths
            device: Device to use for evaluation
            batch_size: Batch size for evaluation
        """
        print(f"\n{'='*70}")
        print(f"🚀 Starting Batch Evaluation")
        print(f"{'='*70}")

        total_models = sum(len(v) for v in models_dict.values())
        current = 0

        for key, model_paths in sorted(models_dict.items()):
            for model_path in model_paths:
                current += 1

                # Extract dataset name
                dataset_name = "SSDD" if "SSDD" in key.upper() else \
                              "HRSID" if "HRSID" in key.upper() else "unknown"

                # Get corresponding data.yaml
                if dataset_name in datasets:
                    data_yaml = datasets[dataset_name]
                else:
                    print(f"⚠️  No data.yaml found for {dataset_name}, skipping...")
                    continue

                print(f"\n[{current}/{total_models}] Evaluating: {key}")

                self.evaluate_model(
                    model_path=model_path,
                    data_yaml=data_yaml,
                    dataset_name=dataset_name,
                    model_name=key,
                    device=device,
                    batch_size=batch_size
                )

    def save_results(self, format: str = "all"):
        """
        Save evaluation results to files

        Args:
            format: Output format ('json', 'csv', 'all')
        """
        if not self.results:
            print("⚠️  No results to save")
            return

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        # Save as JSON
        if format in ["json", "all"]:
            json_path = self.output_dir / f"evaluation_results_{timestamp}.json"
            with open(json_path, 'w') as f:
                json.dump(self.results, f, indent=2)
            print(f"✅ Saved JSON results: {json_path}")

        # Save as CSV
        if format in ["csv", "all"]:
            csv_path = self.output_dir / f"evaluation_results_{timestamp}.csv"
            df = pd.DataFrame(self.results)
            df.to_csv(csv_path, index=False)
            print(f"✅ Saved CSV results: {csv_path}")

        # Generate summary
        self.generate_summary()

    def generate_summary(self):
        """Generate and display summary statistics"""
        if not self.results:
            return

        print(f"\n{'='*70}")
        print("📊 EVALUATION SUMMARY")
        print(f"{'='*70}\n")

        # Filter successful results
        successful = [r for r in self.results if r.get('status') != 'failed']
        failed = [r for r in self.results if r.get('status') == 'failed']

        print(f"Total Models Evaluated: {len(self.results)}")
        print(f"   Successful: {len(successful)}")
        print(f"   Failed:     {len(failed)}\n")

        if not successful:
            print("No successful evaluations to summarize.")
            return

        # Group by dataset
        datasets = {}
        for result in successful:
            dataset = result.get('dataset', 'unknown')
            if dataset not in datasets:
                datasets[dataset] = []
            datasets[dataset].append(result)

        # Print summary for each dataset
        for dataset, results in sorted(datasets.items()):
            print(f"\n{dataset} Dataset:")
            print("-" * 70)

            # Sort by mAP50-95
            results_sorted = sorted(results, key=lambda x: x.get('mAP50_95', 0), reverse=True)

            print(f"{'Model':<25} {'mAP50':>8} {'mAP50-95':>10} {'Precision':>10} {'Recall':>8} {'F1':>8}")
            print("-" * 70)

            for r in results_sorted:
                model_name = r.get('model_name', 'unknown')[:24]
                print(f"{model_name:<25} "
                      f"{r.get('mAP50', 0):>8.4f} "
                      f"{r.get('mAP50_95', 0):>10.4f} "
                      f"{r.get('precision', 0):>10.4f} "
                      f"{r.get('recall', 0):>8.4f} "
                      f"{r.get('f1_score', 0):>8.4f}")

            # Best model
            best = results_sorted[0]
            print(f"\n🏆 Best Model: {best.get('model_name')}")
            print(f"   mAP50-95: {best.get('mAP50_95', 0):.4f}")

        print(f"\n{'='*70}\n")


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate Maritime SAR Object Detection Models",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Auto-discover and evaluate all models
  python evaluate_models.py --auto

  # Evaluate specific model
  python evaluate_models.py --model path/to/best.pt --data data/ssdd/data.yaml --dataset SSDD

  # Search in specific directory
  python evaluate_models.py --search-path model_output_gpu --auto

  # Use GPU if available
  python evaluate_models.py --auto --device cuda
        """
    )

    parser.add_argument('--model', type=str, help='Path to specific model to evaluate')
    parser.add_argument('--data', type=str, help='Path to data.yaml file')
    parser.add_argument('--dataset', type=str, help='Dataset name (SSDD, HRSID)')
    parser.add_argument('--auto', action='store_true', help='Auto-discover and evaluate all models')
    parser.add_argument('--search-path', type=str, default='.', help='Base path to search for models')
    parser.add_argument('--device', type=str, default='cpu', choices=['cpu', 'cuda'], help='Device to use')
    parser.add_argument('--batch-size', type=int, default=1, help='Batch size for evaluation')
    parser.add_argument('--output-dir', type=str, default='evaluation_results', help='Output directory')
    parser.add_argument('--format', type=str, default='all', choices=['json', 'csv', 'all'],
                       help='Output format')

    args = parser.parse_args()

    # Create evaluator
    evaluator = ModelEvaluator(output_dir=args.output_dir)

    # Check device
    if args.device == 'cuda' and not torch.cuda.is_available():
        print("⚠️  CUDA not available, falling back to CPU")
        args.device = 'cpu'

    print(f"🖥️  Using device: {args.device}")

    if args.auto:
        # Auto-discover models
        models = evaluator.find_models(base_path=args.search_path)

        if not models:
            print("❌ No models found. Please check the search path.")
            return

        # Discover datasets
        datasets = {}
        for dataset_name in ['SSDD', 'HRSID']:
            yaml_path = Path(f"data/{dataset_name.lower()}/data.yaml")
            if yaml_path.exists():
                datasets[dataset_name] = str(yaml_path)
            else:
                print(f"⚠️  Dataset YAML not found: {yaml_path}")

        if not datasets:
            print("❌ No dataset configurations found.")
            return

        # Evaluate all models
        evaluator.evaluate_all_models(
            models_dict=models,
            datasets=datasets,
            device=args.device,
            batch_size=args.batch_size
        )

    else:
        # Evaluate specific model
        if not args.model or not args.data or not args.dataset:
            print("❌ For manual evaluation, --model, --data, and --dataset are required")
            parser.print_help()
            return

        evaluator.evaluate_model(
            model_path=Path(args.model),
            data_yaml=args.data,
            dataset_name=args.dataset,
            model_name=Path(args.model).stem,
            device=args.device,
            batch_size=args.batch_size
        )

    # Save results
    evaluator.save_results(format=args.format)


if __name__ == "__main__":
    main()
