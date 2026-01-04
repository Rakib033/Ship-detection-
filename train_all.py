"""
Master Training Script for All Models (GPU)
Maritime SAR Object Detection Project

Trains all models (YOLOv8, YOLO11, RT-DETR, RetinaNet) on all datasets (HRSID, SSDD)
"""

import argparse
import sys
import subprocess
from pathlib import Path
from datetime import datetime
import json

# Add parent directory to path for utils
sys.path.append(str(Path(__file__).parent))
from utils import (
    print_device_info,
    estimate_training_time,
    format_time,
    TrainingTimer,
    get_device_info,
)


# Training configurations for each model
MODEL_CONFIGS = {
    'yolov8': {
        'script': 'train_yolov8.py',
        'default_epochs': 100,
        'description': 'YOLOv8n - Fast and accurate',
    },
    'yolo11': {
        'script': 'train_yolo11.py',
        'default_epochs': 100,
        'description': 'YOLO11n - Latest YOLO version',
    },
    'rtdetr': {
        'script': 'train_rtdetr.py',
        'default_epochs': 100,
        'description': 'RT-DETR - Transformer-based detector',
    },
    'retinanet': {
        'script': 'train_retinanet.py',
        'default_epochs': 100,
        'description': 'RetinaNet - Two-stage detector',
    },
}

DATASETS = {
    'hrsid': 'HRSID - 5,603 images',
    'ssdd': 'SSDD - 1,160 images',
}


def print_banner():
    """Print training banner."""
    print("\n" + "="*70)
    print(" "*15 + "MARITIME SAR OBJECT DETECTION")
    print(" "*20 + "GPU TRAINING PIPELINE")
    print("="*70 + "\n")


def estimate_total_time(models, datasets, epochs):
    """Estimate total training time for all models and datasets."""
    total_seconds = 0

    for model in models:
        for dataset in datasets:
            estimate = estimate_training_time(dataset, model, epochs, batch_size=8)
            total_seconds += estimate['total_seconds']

    return total_seconds


def print_training_plan(models, datasets, epochs, skip_existing, project):
    """Print the training plan."""
    print("TRAINING PLAN")
    print("-" * 70)
    print(f"Models to train: {', '.join([m.upper() for m in models])}")
    print(f"Datasets: {', '.join([d.upper() for d in datasets])}")
    print(f"Epochs per training: {epochs}")
    print(f"Skip existing: {skip_existing}")
    print(f"Output directory: {project}")
    print("-" * 70)

    # Show detailed breakdown
    print("\nDetailed Training Breakdown:")
    print(f"{'Model':<12} {'Dataset':<8} {'Estimated Time':<15}")
    print("-" * 70)

    for model in models:
        for dataset in datasets:
            estimate = estimate_training_time(dataset, model, epochs, batch_size=8)
            print(f"{model.upper():<12} {dataset.upper():<8} {estimate['formatted']:<15}")

    total_seconds = estimate_total_time(models, datasets, epochs)
    print("-" * 70)
    print(f"{'TOTAL':<21} {format_time(total_seconds):<15}")
    print(f"                      (~{total_seconds/3600:.1f} hours)")
    print("="*70 + "\n")


def check_training_exists(project, dataset, model):
    """Check if training output already exists."""
    output_dir = Path(project) / dataset.upper() / model
    best_weights = output_dir / 'weights' / 'best.pt'
    return best_weights.exists()


def run_training(model, dataset, epochs, device, project, skip_existing):
    """
    Run training for a specific model and dataset.

    Returns:
        Tuple of (success, elapsed_time)
    """
    # Check if already trained
    if skip_existing and check_training_exists(project, dataset, model):
        print(f"\n{'='*70}")
        print(f"SKIPPING: {model.upper()} on {dataset.upper()} (already trained)")
        print(f"{'='*70}\n")
        return True, 0

    print(f"\n{'='*70}")
    print(f"STARTING: {model.upper()} on {dataset.upper()}")
    print(f"{'='*70}\n")

    # Prepare command
    script_path = Path(__file__).parent / MODEL_CONFIGS[model]['script']
    # Convert project path to absolute path
    project_path = Path(project).resolve()
    
    cmd = [
        sys.executable,
        str(script_path),
        '--dataset', dataset,
        '--epochs', str(epochs),
        '--project', str(project_path),
    ]

    if device:
        cmd.extend(['--device', device])

    # Run training
    timer = TrainingTimer()
    timer.start()

    try:
        result = subprocess.run(cmd, check=True)
        timer.stop()

        print(f"\n{'='*70}")
        print(f"COMPLETED: {model.upper()} on {dataset.upper()}")
        print(f"Time taken: {timer.formatted()}")
        print(f"{'='*70}\n")

        return True, timer.elapsed()

    except subprocess.CalledProcessError as e:
        timer.stop()

        print(f"\n{'='*70}")
        print(f"FAILED: {model.upper()} on {dataset.upper()}")
        print(f"Error code: {e.returncode}")
        print(f"Time before failure: {timer.formatted()}")
        print(f"{'='*70}\n")

        return False, timer.elapsed()


def save_training_log(results, output_dir):
    """Save training log to file."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    log_file = output_dir / 'training_log.json'

    with open(log_file, 'w') as f:
        json.dump(results, f, indent=2)

    print(f"\nTraining log saved to: {log_file}")


def main():
    parser = argparse.ArgumentParser(
        description='Train all models on all datasets (GPU)',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Train all models on all datasets
  python train_all.py --epochs 100

  # Train only YOLO models
  python train_all.py --models yolov8 yolo11 --epochs 100

  # Train only on SSDD dataset
  python train_all.py --datasets ssdd --epochs 100

  # Skip existing trainings
  python train_all.py --skip-existing --epochs 100

  # Continue on error
  python train_all.py --continue-on-error --epochs 100
        """
    )

    parser.add_argument('--models', nargs='+', choices=list(MODEL_CONFIGS.keys()),
                        default=list(MODEL_CONFIGS.keys()),
                        help='Models to train (default: all)')
    parser.add_argument('--datasets', nargs='+', choices=list(DATASETS.keys()),
                        default=list(DATASETS.keys()),
                        help='Datasets to use (default: all)')
    parser.add_argument('--epochs', type=int, default=100,
                        help='Number of epochs per training (default: 100)')
    parser.add_argument('--device', type=str, default=None,
                        help='Device (0, 1, cpu, etc.). Auto-detected if not specified')
    parser.add_argument('--project', type=str, default='model_output_gpu',
                        help='Project directory (default: model_output_gpu)')
    parser.add_argument('--skip-existing', action='store_true',
                        help='Skip trainings that already exist')
    parser.add_argument('--continue-on-error', action='store_true',
                        help='Continue training other models if one fails')
    parser.add_argument('--yes', '-y', action='store_true',
                        help='Skip confirmation prompt')

    args = parser.parse_args()

    # Print banner
    print_banner()

    # Print device info
    print_device_info()

    # Print training plan
    print_training_plan(args.models, args.datasets, args.epochs, args.skip_existing, args.project)

    # Confirmation
    if not args.yes:
        response = input("Do you want to proceed with training? [y/N]: ")
        if response.lower() not in ['y', 'yes']:
            print("Training cancelled.")
            return

    # Start overall timer
    overall_timer = TrainingTimer()
    overall_timer.start()

    # Training results
    results = {
        'start_time': datetime.now().isoformat(),
        'models': args.models,
        'datasets': args.datasets,
        'epochs': args.epochs,
        'device': args.device,
        'trainings': [],
    }

    # Run training for each model and dataset
    total_trainings = len(args.models) * len(args.datasets)
    completed_trainings = 0
    failed_trainings = 0

    for model in args.models:
        for dataset in args.datasets:
            success, elapsed = run_training(
                model=model,
                dataset=dataset,
                epochs=args.epochs,
                device=args.device,
                project=args.project,
                skip_existing=args.skip_existing,
            )

            # Record result
            results['trainings'].append({
                'model': model,
                'dataset': dataset,
                'success': success,
                'time_seconds': elapsed,
                'time_formatted': format_time(elapsed),
            })

            if success:
                completed_trainings += 1
            else:
                failed_trainings += 1
                if not args.continue_on_error:
                    print("\nStopping training due to error.")
                    print("Use --continue-on-error to continue despite errors.")
                    break

        # Break outer loop if error and not continuing
        if failed_trainings > 0 and not args.continue_on_error:
            break

    # Stop overall timer
    overall_timer.stop()

    # Add final statistics
    results['end_time'] = datetime.now().isoformat()
    results['total_time_seconds'] = overall_timer.elapsed()
    results['total_time_formatted'] = overall_timer.formatted()
    results['completed_trainings'] = completed_trainings
    results['failed_trainings'] = failed_trainings

    # Save training log
    save_training_log(results, args.project)

    # Print final summary
    print("\n" + "="*70)
    print("FINAL SUMMARY")
    print("="*70)
    print(f"Total trainings: {total_trainings}")
    print(f"Completed: {completed_trainings}")
    print(f"Failed: {failed_trainings}")
    print(f"Total time: {overall_timer.formatted()}")
    print("="*70 + "\n")

    # Print individual results
    print("Individual Training Results:")
    print(f"{'Model':<12} {'Dataset':<8} {'Status':<10} {'Time':<15}")
    print("-" * 70)

    for training in results['trainings']:
        status = "SUCCESS" if training['success'] else "FAILED"
        print(f"{training['model'].upper():<12} {training['dataset'].upper():<8} "
              f"{status:<10} {training['time_formatted']:<15}")

    print("="*70 + "\n")

    # Exit with appropriate code
    sys.exit(0 if failed_trainings == 0 else 1)


if __name__ == '__main__':
    main()
