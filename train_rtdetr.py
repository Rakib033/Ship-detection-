"""
RT-DETR GPU Training Script
Maritime SAR Object Detection Project
"""

import argparse
import sys
from pathlib import Path
from ultralytics import RTDETR
import torch
import warnings

# Suppress CUDA compatibility warnings
warnings.filterwarnings('ignore', category=UserWarning, module='torch.cuda')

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
    get_optimal_batch_size,
    check_gpu_memory,
    clear_gpu_cache,
)


def train_rtdetr(
    dataset: str,
    epochs: int = 100,
    batch: int = None,
    imgsz: int = 640,
    lr0: float = 0.0001,
    patience: int = 20,
    save_period: int = 10,
    device: str = None,
    project: str = 'model_output_gpu',
    name: str = None,
    resume: bool = False,
):
    """
    Train RT-DETR model on specified dataset.

    Args:
        dataset: Dataset name (hrsid or ssdd)
        epochs: Number of training epochs
        batch: Batch size (auto-determined if None)
        imgsz: Input image size
        lr0: Initial learning rate (lower for transformer)
        patience: Early stopping patience
        save_period: Save checkpoint every N epochs
        device: Device to use (None for auto)
        project: Project directory
        name: Run name
        resume: Resume from last checkpoint
    """
    # Print device info
    print_device_info()

    # Check GPU memory (transformers need more)
    has_memory, msg = check_gpu_memory(required_gb=8.0)
    if not has_memory and torch.cuda.is_available():
        print(f"WARNING: {msg}")
        print("RT-DETR requires at least 8GB VRAM. Consider reducing batch size.")

    # Validate dataset
    valid, data_path = validate_dataset_path(dataset)
    if not valid:
        print(f"ERROR: {data_path}")
        return False

    print(f"✓ Dataset found: {data_path}")

    # Auto-determine batch size if not specified
    if batch is None:
        device_info = get_device_info()
        if device_info['cuda_available']:
            vram_gb = device_info['total_memory_gb']
            batch = get_optimal_batch_size('rtdetr', dataset, vram_gb)
            print(f"Auto-determined batch size: {batch} (VRAM: {vram_gb} GB)")
        else:
            batch = 2
            print("No GPU detected, using batch size: 2")

    # Set device
    if device is None:
        if torch.cuda.is_available():
            device = '0'
            print("Using GPU device: 0")
        else:
            device = 'cpu'
            print("GPU not available, using CPU")
    
    # Force sm_90 compatibility for RTX 5060 Ti (sm_120 not yet supported)
    if device == '0' and torch.cuda.is_available():
        try:
            import os
            os.environ['CUDA_LAUNCH_BLOCKING'] = '1'
            # Test CUDA availability
            test_tensor = torch.zeros(1).cuda()
            del test_tensor
            torch.cuda.empty_cache()
        except RuntimeError as e:
            print(f"⚠ GPU compatibility issue detected: {str(e)[:100]}")
            print("Training will use CPU instead.")
            device = 'cpu'

    # Set run name - use absolute path for project
    project_abs = Path(project).resolve()
    if name is None:
        name = f"{dataset.upper()}/rtdetr"

    # Print training header
    print_training_header('rtdetr', dataset, epochs, batch)

    # Create output directories
    output_dirs = create_output_dirs(str(project_abs), dataset.upper(), 'rtdetr')
    print(f"Output directory: {output_dirs['base']}")

    # Load model
    print("\nLoading RT-DETR-L model...")
    # Get project root and construct model path
    project_root = Path(__file__).resolve().parent.parent
    model_path = project_root / 'models' / 'rtdetr-l.pt'

    # Ensure models directory exists
    model_path.parent.mkdir(parents=True, exist_ok=True)

    if model_path.exists():
        model = RTDETR(str(model_path))
        print(f"[OK] Loaded pretrained model from {model_path}")
    else:
        print(f"Model not found at {model_path}, downloading...")
        # Download to models directory
        import os
        old_dir = os.getcwd()
        os.chdir(str(model_path.parent))
        model = RTDETR('rtdetr-l.pt')  # Will download to current directory (models/)
        os.chdir(old_dir)
        print(f"[OK] Downloaded model to {model_path}")

    # Training configuration
    train_config = {
        'model': 'rtdetr-l',
        'dataset': dataset,
        'data_path': data_path,
        'epochs': epochs,
        'imgsz': imgsz,
        'batch': batch,
        'lr0': lr0,
        'patience': patience,
        'save_period': save_period,
        'device': device,
    }

    # Log configuration
    log_training_config(train_config, output_dirs['base'])

    # Start timer
    timer = TrainingTimer()
    timer.start()

    try:
        # Train model
        print("\nStarting training...\n")
        results = model.train(
            data=data_path,
            epochs=epochs,
            imgsz=imgsz,
            batch=batch,
            lr0=lr0,
            device=device,
            workers=0,  # Set to 0 to avoid Windows multiprocessing memory issues
            patience=patience,
            save=True,
            save_period=save_period,
            project=str(project_abs),
            name=name,
            exist_ok=True,
            pretrained=True,
            optimizer='AdamW',  # Recommended for transformers
            verbose=True,
            seed=42,
            deterministic=False,
            single_cls=True,  # Single class (ship)
            plots=True,
            val=True,
            resume=resume,
            amp=True,  # Automatic Mixed Precision
            fraction=1.0,
            cache=False,  # Disable caching to avoid multiprocessing issues
        )

        # Stop timer
        timer.stop()

        print(f"\n✓ Training completed in {timer.formatted()}")

        # Validate model
        print("\nValidating model...")
        val_results = model.val()

        # Prepare results summary
        results_summary = {
            'model': 'rtdetr',
            'dataset': dataset,
            'training_time_seconds': timer.elapsed(),
            'training_time_formatted': timer.formatted(),
            'final_metrics': {
                'mAP50': float(val_results.box.map50) if hasattr(val_results.box, 'map50') else None,
                'mAP50-95': float(val_results.box.map) if hasattr(val_results.box, 'map') else None,
                'precision': float(val_results.box.p[0]) if hasattr(val_results.box, 'p') else None,
                'recall': float(val_results.box.r[0]) if hasattr(val_results.box, 'r') else None,
            },
            'best_model_path': str(Path(project_abs) / name / 'weights' / 'best.pt'),
            'device': str(device),
        }

        # Save results
        save_results_summary(results_summary, output_dirs['base'])

        print("\n" + "="*60)
        print("TRAINING SUMMARY")
        print("="*60)
        print(f"Model: RT-DETR")
        print(f"Dataset: {dataset.upper()}")
        print(f"Training Time: {timer.formatted()}")
        print(f"mAP@0.5: {results_summary['final_metrics']['mAP50']:.4f}")
        print(f"mAP@0.5:0.95: {results_summary['final_metrics']['mAP50-95']:.4f}")
        print(f"Best Model: {results_summary['best_model_path']}")
        print("="*60 + "\n")

        # Clear GPU cache
        clear_gpu_cache()

        return True

    except RuntimeError as e:
        timer.stop()
        error_msg = str(e)
        
        # Check if it's a CUDA compatibility error
        if 'CUDA error' in error_msg or 'no kernel image' in error_msg:
            print(f"\n✗ GPU compatibility error detected")
            print(f"Error: {error_msg[:200]}")
            print(f"\nAttempting to retry training on CPU...")
            
            # Retry with CPU
            clear_gpu_cache()
            try:
                print("Starting training on CPU (this will be slower)...\n")
                results = model.train(
                    data=data_path,
                    epochs=epochs,
                    imgsz=imgsz,
                    batch=4,  # Reduce batch size for CPU
                    lr0=lr0,
                    device='cpu',
                    workers=2,  # Reduce workers for CPU
                    patience=patience,
                    save=True,
                    save_period=save_period,
                    project=str(project_abs),
                    name=name,
                    exist_ok=True,
                    pretrained=True,
                    optimizer='AdamW',
                    verbose=True,
                    seed=42,
                    deterministic=False,
                    single_cls=True,
                    plots=True,
                    val=True,
                    resume=resume,
                    amp=False,  # Disable AMP on CPU
                    fraction=1.0,
                    cache=False,  # Disable cache on CPU
                )
                timer.stop()
                print(f"\n✓ Training completed on CPU in {timer.formatted()}")
                
                # Validate and save results
                val_results = model.val()
                results_summary = {
                    'model': 'rtdetr',
                    'dataset': dataset,
                    'training_time_seconds': timer.elapsed(),
                    'training_time_formatted': timer.formatted(),
                    'device_fallback': 'CPU (GPU compatibility issue)',
                    'final_metrics': {
                        'mAP50': float(val_results.box.map50) if hasattr(val_results.box, 'map50') else None,
                        'mAP50-95': float(val_results.box.map) if hasattr(val_results.box, 'map') else None,
                        'precision': float(val_results.box.p[0]) if hasattr(val_results.box, 'p') else None,
                        'recall': float(val_results.box.r[0]) if hasattr(val_results.box, 'r') else None,
                    },
                    'best_model_path': str(Path(project_abs) / name / 'weights' / 'best.pt'),
                }
                save_results_summary(results_summary, output_dirs['base'])
                return True
            except Exception as cpu_error:
                print(f"✗ CPU training also failed: {cpu_error}")
                return False
        else:
            # Not a CUDA error, re-raise
            print(f"\n✗ Training failed after {timer.formatted()}")
            print(f"Error: {e}")
            clear_gpu_cache()
            return False

    except Exception as e:
        timer.stop()
        print(f"\n✗ Training failed after {timer.formatted()}")
        print(f"Error: {e}")

        # Clear GPU cache
        clear_gpu_cache()

        return False


def main():
    parser = argparse.ArgumentParser(description='Train RT-DETR on maritime SAR dataset')
    parser.add_argument('--dataset', type=str, required=True, choices=['hrsid', 'ssdd'],
                        help='Dataset to train on')
    parser.add_argument('--epochs', type=int, default=100,
                        help='Number of training epochs (default: 100)')
    parser.add_argument('--batch', type=int, default=None,
                        help='Batch size (auto-determined if not specified)')
    parser.add_argument('--imgsz', type=int, default=640,
                        help='Input image size (default: 640)')
    parser.add_argument('--lr0', type=float, default=0.0001,
                        help='Initial learning rate (default: 0.0001 for transformer)')
    parser.add_argument('--patience', type=int, default=20,
                        help='Early stopping patience (default: 20)')
    parser.add_argument('--save-period', type=int, default=10,
                        help='Save checkpoint every N epochs (default: 10)')
    parser.add_argument('--device', type=str, default=None,
                        help='Device (0, 1, cpu, etc.). Auto-detected if not specified')
    parser.add_argument('--project', type=str, default='model_output_gpu',
                        help='Project directory (default: model_output_gpu)')
    parser.add_argument('--name', type=str, default=None,
                        help='Run name (default: DATASET/rtdetr)')
    parser.add_argument('--resume', action='store_true',
                        help='Resume from last checkpoint')

    args = parser.parse_args()

    success = train_rtdetr(
        dataset=args.dataset,
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        lr0=args.lr0,
        patience=args.patience,
        save_period=args.save_period,
        device=args.device,
        project=args.project,
        name=args.name,
        resume=args.resume,
    )

    sys.exit(0 if success else 1)


if __name__ == '__main__':
    main()
