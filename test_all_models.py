"""
Test Script for All Models (Excluding YOLOv8)
Maritime SAR Object Detection Project

Tests all models (YOLO11, RT-DETR, RetinaNet) for 1 epoch on SSDD dataset
to verify everything works before running full training.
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
    TrainingTimer,
    format_time,
)


# Test configurations for each model (excluding YOLOv8)
TEST_CONFIGS = {
    'yolo11': {
        'script': 'train_yolo11.py',
        'description': 'YOLO11n - Latest YOLO version',
    },
    'rtdetr': {
        'script': 'train_rtdetr.py',
        'description': 'RT-DETR - Transformer-based detector',
    },
    'retinanet': {
        'script': 'train_retinanet.py',
        'description': 'RetinaNet - Two-stage detector',
    },
}


def print_banner():
    """Print test banner."""
    print("\n" + "="*70)
    print(" "*15 + "MARITIME SAR OBJECT DETECTION")
    print(" "*22 + "GPU TRAINING TEST")
    print(" "*15 + "(Excluding YOLOv8)")
    print("="*70 + "\n")


def print_test_plan(models, dataset, epochs, project):
    """Print the test plan."""
    print("TEST PLAN")
    print("-" * 70)
    print(f"Models to test: {', '.join([m.upper() for m in models])}")
    print(f"Dataset: {dataset.upper()}")
    print(f"Epochs: {epochs} (test mode)")
    print(f"Output directory: {project}")
    print("-" * 70)

    print("\nModels to Test:")
    for model in models:
        print(f"  - {model.upper()}: {TEST_CONFIGS[model]['description']}")

    print("\n" + "="*70 + "\n")


def run_training(model, dataset, epochs, device, project):
    """
    Run training for a specific model and dataset.

    Returns:
        Tuple of (success, elapsed_time, error_message)
    """
    print(f"\n{'='*70}")
    print(f"TESTING: {model.upper()} on {dataset.upper()}")
    print(f"{'='*70}\n")

    # Prepare command
    script_path = Path(__file__).parent / TEST_CONFIGS[model]['script']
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
        result = subprocess.run(cmd, check=True, capture_output=True, text=True)
        timer.stop()

        print(f"\n{'='*70}")
        print(f"[OK] COMPLETED: {model.upper()} on {dataset.upper()}")
        print(f"Time taken: {timer.formatted()}")
        print(f"{'='*70}\n")

        return True, timer.elapsed(), None

    except subprocess.CalledProcessError as e:
        timer.stop()

        print(f"\n{'='*70}")
        print(f"[X] FAILED: {model.upper()} on {dataset.upper()}")
        print(f"Error code: {e.returncode}")
        print(f"Time before failure: {timer.formatted()}")

        # Print error output
        if e.stderr:
            print("\nError output:")
            print(e.stderr[-500:])  # Last 500 chars of error

        print(f"{'='*70}\n")

        return False, timer.elapsed(), str(e)


def save_test_log(results, output_dir):
    """Save test log to file."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    log_file = output_dir / 'test_log.json'

    with open(log_file, 'w') as f:
        json.dump(results, f, indent=2)

    print(f"\nTest log saved to: {log_file}")


def main():
    parser = argparse.ArgumentParser(
        description='Test all models (excluding YOLOv8) with 1 epoch on SSDD',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Test all models (YOLO11, RT-DETR, RetinaNet) on SSDD for 1 epoch
  python test_all_models.py

  # Test specific models only
  python test_all_models.py --models yolo11 rtdetr

  # Test on different dataset
  python test_all_models.py --dataset hrsid

  # Test with more epochs
  python test_all_models.py --epochs 3
        """
    )

    parser.add_argument('--models', nargs='+', choices=list(TEST_CONFIGS.keys()),
                        default=list(TEST_CONFIGS.keys()),
                        help='Models to test (default: all except yolov8)')
    parser.add_argument('--dataset', type=str, default='ssdd', choices=['hrsid', 'ssdd'],
                        help='Dataset to use for testing (default: ssdd)')
    parser.add_argument('--epochs', type=int, default=1,
                        help='Number of epochs for testing (default: 1)')
    parser.add_argument('--device', type=str, default='0',
                        help='Device (0, 1, cpu, etc.) (default: 0)')
    parser.add_argument('--project', type=str, default='model_test_output',
                        help='Project directory for test outputs (default: model_test_output)')
    parser.add_argument('--continue-on-error', action='store_true',
                        help='Continue testing other models if one fails')

    args = parser.parse_args()

    # Print banner
    print_banner()

    # Print device info
    print_device_info()

    # Print test plan
    print_test_plan(args.models, args.dataset, args.epochs, args.project)

    # Start overall timer
    overall_timer = TrainingTimer()
    overall_timer.start()

    # Test results
    results = {
        'start_time': datetime.now().isoformat(),
        'test_mode': True,
        'models': args.models,
        'dataset': args.dataset,
        'epochs': args.epochs,
        'device': args.device,
        'tests': [],
    }

    # Run test for each model
    total_tests = len(args.models)
    completed_tests = 0
    failed_tests = 0

    for model in args.models:
        success, elapsed, error = run_training(
            model=model,
            dataset=args.dataset,
            epochs=args.epochs,
            device=args.device,
            project=args.project,
        )

        # Record result
        results['tests'].append({
            'model': model,
            'dataset': args.dataset,
            'success': success,
            'time_seconds': elapsed,
            'time_formatted': format_time(elapsed),
            'error': error,
        })

        if success:
            completed_tests += 1
        else:
            failed_tests += 1
            if not args.continue_on_error:
                print("\n[X] Stopping test due to error.")
                print("Use --continue-on-error to continue despite errors.")
                break

    # Stop overall timer
    overall_timer.stop()

    # Add final statistics
    results['end_time'] = datetime.now().isoformat()
    results['total_time_seconds'] = overall_timer.elapsed()
    results['total_time_formatted'] = overall_timer.formatted()
    results['completed_tests'] = completed_tests
    results['failed_tests'] = failed_tests

    # Save test log
    save_test_log(results, args.project)

    # Print final summary
    print("\n" + "="*70)
    print("TEST SUMMARY")
    print("="*70)
    print(f"Total tests: {total_tests}")
    print(f"Completed: {completed_tests}")
    print(f"Failed: {failed_tests}")
    print(f"Total time: {overall_timer.formatted()}")
    print("="*70 + "\n")

    # Print individual results
    print("Individual Test Results:")
    print(f"{'Model':<12} {'Dataset':<8} {'Status':<10} {'Time':<15}")
    print("-" * 70)

    for test in results['tests']:
        status = "[OK] SUCCESS" if test['success'] else "[X] FAILED"
        print(f"{test['model'].upper():<12} {test['dataset'].upper():<8} "
              f"{status:<10} {test['time_formatted']:<15}")

    print("="*70 + "\n")

    # Print next steps
    if failed_tests == 0:
        print("[OK] ALL TESTS PASSED!")
        print("\nYou can now run full training with:")
        print(f"  python training_scripts_gpu/train_yolo11.py --dataset {args.dataset} --epochs 100")
        print(f"  python training_scripts_gpu/train_rtdetr.py --dataset {args.dataset} --epochs 100")
        print(f"  python training_scripts_gpu/train_retinanet.py --dataset {args.dataset} --epochs 100")
        print("\nOr use train_all.py to run all models:")
        print(f"  python training_scripts_gpu/train_all.py --models yolo11 rtdetr retinanet --epochs 100")
    else:
        print("[X] SOME TESTS FAILED!")
        print("\nPlease review the errors above and fix before running full training.")

    print("\n")

    # Exit with appropriate code
    sys.exit(0 if failed_tests == 0 else 1)


if __name__ == '__main__':
    main()
