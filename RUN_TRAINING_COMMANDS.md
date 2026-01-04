# Training Commands Reference
Maritime SAR Object Detection Project

## Quick Test (1 epoch) - Automated Test Script

```bash
# Test all models (YOLO11, RT-DETR, RetinaNet) - Excludes YOLOv8
python training_scripts_gpu/test_all_models.py

# Test specific models only
python training_scripts_gpu/test_all_models.py --models yolo11 rtdetr

# Test on HRSID instead of SSDD
python training_scripts_gpu/test_all_models.py --dataset hrsid

# Test with more epochs
python training_scripts_gpu/test_all_models.py --epochs 3
```

## Quick Test (1 epoch) - Individual Models

### YOLO11 (1 epoch)
```bash
# YOLO11 on SSDD (1 epoch test)
python training_scripts_gpu/train_yolo11.py --dataset ssdd --epochs 1 --device 0

# YOLO11 on HRSID (1 epoch test)
python training_scripts_gpu/train_yolo11.py --dataset hrsid --epochs 1 --device 0
```

### RT-DETR (1 epoch)
```bash
# RT-DETR on SSDD (1 epoch test)
python training_scripts_gpu/train_rtdetr.py --dataset ssdd --epochs 1 --device 0

# RT-DETR on HRSID (1 epoch test)
python training_scripts_gpu/train_rtdetr.py --dataset hrsid --epochs 1 --device 0
```

### RetinaNet (1 epoch)
```bash
# RetinaNet on SSDD (1 epoch test)
python training_scripts_gpu/train_retinanet.py --dataset ssdd --epochs 1 --device 0

# RetinaNet on HRSID (1 epoch test)
python training_scripts_gpu/train_retinanet.py --dataset hrsid --epochs 1 --device 0
```

### YOLOv8 (1 epoch)
```bash
# YOLOv8 on SSDD (1 epoch test)
python training_scripts_gpu/train_yolov8.py --dataset ssdd --epochs 1 --device 0

# YOLOv8 on HRSID (1 epoch test)
python training_scripts_gpu/train_yolov8.py --dataset hrsid --epochs 1 --device 0
```

---

## Full Training (100 epochs) - Individual Models

### YOLO11 (100 epochs)
```bash
# YOLO11 on SSDD (100 epochs)
python training_scripts_gpu/train_yolo11.py --dataset ssdd --epochs 100 --device 0

# YOLO11 on HRSID (100 epochs)
python training_scripts_gpu/train_yolo11.py --dataset hrsid --epochs 100 --device 0
```

### RT-DETR (100 epochs)
```bash
# RT-DETR on SSDD (100 epochs)
python training_scripts_gpu/train_rtdetr.py --dataset ssdd --epochs 100 --device 0

# RT-DETR on HRSID (100 epochs)
python training_scripts_gpu/train_rtdetr.py --dataset hrsid --epochs 100 --device 0
```

### RetinaNet (100 epochs)
```bash
# RetinaNet on SSDD (100 epochs)
python training_scripts_gpu/train_retinanet.py --dataset ssdd --epochs 100 --device 0

# RetinaNet on HRSID (100 epochs)
python training_scripts_gpu/train_retinanet.py --dataset hrsid --epochs 100 --device 0
```

### YOLOv8 (100 epochs)
```bash
# YOLOv8 on SSDD (100 epochs)
python training_scripts_gpu/train_yolov8.py --dataset ssdd --epochs 100 --device 0

# YOLOv8 on HRSID (100 epochs)
python training_scripts_gpu/train_yolov8.py --dataset hrsid --epochs 100 --device 0
```

---

## Batch Training (All Models)

### Using train_all.py (1 epoch test)

```bash
# Test all models (excluding YOLOv8) on SSDD - 1 epoch each
python training_scripts_gpu/train_all.py --models yolo11 rtdetr retinanet --datasets ssdd --epochs 1 -y

# Test all models on both datasets - 1 epoch each
python training_scripts_gpu/train_all.py --models yolo11 rtdetr retinanet --epochs 1 -y

# Test including YOLOv8
python training_scripts_gpu/train_all.py --models yolov8 yolo11 rtdetr retinanet --datasets ssdd --epochs 1 -y
```

### Using train_all.py (100 epochs)

```bash
# Train all models (excluding YOLOv8) on SSDD - 100 epochs
python training_scripts_gpu/train_all.py --models yolo11 rtdetr retinanet --datasets ssdd --epochs 100 -y

# Train all models on HRSID - 100 epochs
python training_scripts_gpu/train_all.py --models yolo11 rtdetr retinanet --datasets hrsid --epochs 100 -y

# Train all models on both datasets - 100 epochs each
python training_scripts_gpu/train_all.py --models yolo11 rtdetr retinanet --epochs 100 -y

# Train including YOLOv8 - 100 epochs
python training_scripts_gpu/train_all.py --models yolov8 yolo11 rtdetr retinanet --datasets ssdd --epochs 100 -y

# With continue-on-error (don't stop if one model fails)
python training_scripts_gpu/train_all.py --models yolo11 rtdetr retinanet --epochs 100 --continue-on-error -y

# Skip already trained models
python training_scripts_gpu/train_all.py --models yolo11 rtdetr retinanet --epochs 100 --skip-existing -y
```

---

## Recommended Workflow

### Option 1: Quick Test → Full Training

**Step 1: Quick Test (1 epoch)**
```bash
# Test all models with 1 epoch to verify everything works
python training_scripts_gpu/test_all_models.py
```

**Step 2: Full Training (100 epochs)**
Once tests pass, run full training for each model:
```bash
# Run these one by one or in separate terminals
python training_scripts_gpu/train_yolo11.py --dataset ssdd --epochs 100 --device 0
python training_scripts_gpu/train_rtdetr.py --dataset ssdd --epochs 100 --device 0
python training_scripts_gpu/train_retinanet.py --dataset ssdd --epochs 100 --device 0
```

### Option 2: Batch Training

**1 Epoch Test (All Models)**
```bash
# Test all models automatically (one after another) - 1 epoch each
python training_scripts_gpu/train_all.py --models yolo11 rtdetr retinanet --datasets ssdd --epochs 1 -y
```

**100 Epochs Training (All Models)**
```bash
# Train all models automatically (one after another) - 100 epochs each
python training_scripts_gpu/train_all.py --models yolo11 rtdetr retinanet --datasets ssdd --epochs 100 --continue-on-error -y
```

### Option 3: Individual Model Test & Train

For each model, test with 1 epoch first, then run full 100 epoch training:

**YOLO11**
```bash
# Test: 1 epoch
python training_scripts_gpu/train_yolo11.py --dataset ssdd --epochs 1 --device 0
# Full training: 100 epochs
python training_scripts_gpu/train_yolo11.py --dataset ssdd --epochs 100 --device 0
```

**RT-DETR**
```bash
# Test: 1 epoch
python training_scripts_gpu/train_rtdetr.py --dataset ssdd --epochs 1 --device 0
# Full training: 100 epochs
python training_scripts_gpu/train_rtdetr.py --dataset ssdd --epochs 100 --device 0
```

**RetinaNet**
```bash
# Test: 1 epoch
python training_scripts_gpu/train_retinanet.py --dataset ssdd --epochs 1 --device 0
# Full training: 100 epochs
python training_scripts_gpu/train_retinanet.py --dataset ssdd --epochs 100 --device 0
```

## Output Directories

### Test Output
- **Directory**: `model_test_output/`
- **Structure**:
  ```
  model_test_output/
  ├── test_log.json
  ├── SSDD/
  │   ├── yolo11/
  │   ├── rtdetr/
  │   └── retinanet/
  ```

### Training Output
- **Directory**: `model_output_gpu/`
- **Structure**:
  ```
  model_output_gpu/
  ├── training_log.json (if using train_all.py)
  ├── SSDD/
  │   ├── yolo11/
  │   │   ├── weights/
  │   │   │   ├── best.pt
  │   │   │   └── last.pt
  │   │   ├── logs/
  │   │   ├── config.yaml
  │   │   └── results_summary.json
  │   ├── rtdetr/
  │   └── retinanet/
  └── HRSID/
      ├── yolo11/
      ├── rtdetr/
      └── retinanet/
  ```

## Training Configuration Summary

| Model      | Workers | Cache | Batch Size* | Learning Rate | Notes                    |
|------------|---------|-------|-------------|---------------|--------------------------|
| YOLO11     | 0       | False | Auto (4)    | 0.01          | Latest YOLO version      |
| RT-DETR    | 0       | False | Auto (2)    | 0.0001        | Transformer-based        |
| RetinaNet  | 0       | False | 2           | 0.001         | Two-stage detector       |
| YOLOv8     | 0       | False | Auto (4)    | 0.01          | Previous YOLO version    |

\* Auto-determined based on available VRAM (8GB RTX 5060 Ti)

**Note**: Workers set to 0 to avoid Windows multiprocessing memory fragmentation issues with CUDA 13.0

## Estimated Training Times (RTX 5060 Ti 8GB)

**Note**: Times shown are with workers=0. Training will be slower than with multiprocessing, but more stable on Windows.

### SSDD Dataset (1,160 images)
- **YOLO11**: ~1-1.5 hours per epoch → ~100-150 hours for 100 epochs
- **RT-DETR**: ~3-4 hours per epoch → ~300-400 hours for 100 epochs
- **RetinaNet**: ~2-3 hours per epoch → ~200-300 hours for 100 epochs

### HRSID Dataset (5,603 images)
- **YOLO11**: ~6-8 hours per epoch → ~600-800 hours for 100 epochs
- **RT-DETR**: ~15-20 hours per epoch → ~1500-2000 hours for 100 epochs
- **RetinaNet**: ~10-15 hours per epoch → ~1000-1500 hours for 100 epochs

## Tips

1. **Start with SSDD**: Smaller dataset, faster to iterate
2. **Use test script first**: Verify everything works with 1 epoch before full training
3. **Monitor early epochs**: Check if loss is decreasing in first 5-10 epochs
4. **Use early stopping**: Set `--patience 20` to stop if no improvement
5. **Save checkpoints**: Models save every 10 epochs by default
6. **Continue on error**: Use `--continue-on-error` for batch training
7. **Resume training**: Use `--resume` flag if training interrupted
8. **Workers=0 is intentional**: Set to avoid Windows multiprocessing CUDA memory issues
9. **Lower batch sizes**: Reduced to 4 for YOLO, 2 for transformers to prevent OOM errors

## Troubleshooting

### If training fails with CUDA Out of Memory:
1. **Batch size is already low** (4 for YOLO, 2 for transformers)
2. Try reducing further: manually specify `--batch 2` or `--batch 1`
3. Check GPU memory: `nvidia-smi`
4. Close other GPU applications
5. Restart system to clear GPU memory

### If training fails with multiprocessing errors:
1. **Workers already set to 0** - this should not happen
2. Check Windows virtual memory settings
3. Try rebooting system

### If training is very slow:
- **This is expected with workers=0** - data loading is slower
- Ensure CUDA is being used (check "[OK] GPU Training Enabled" in output)
- Verify PyTorch CUDA version: `python -c "import torch; print(torch.version.cuda)"`
- Should see "2.9.1+cu130" or higher
- Check GPU utilization: `nvidia-smi -l 1` (should show high GPU usage during training)
- Consider training overnight/over weekends for 100 epochs

### If models fail to download:
- Check internet connection
- Models will auto-download to `/models` folder
- Can manually download from Ultralytics and place in `/models`:
  - yolov8n.pt, yolo11n.pt, rtdetr-l.pt

## Important Configuration Notes

### Why workers=0?
Windows multiprocessing with PyTorch CUDA 13.0 causes memory fragmentation errors on RTX 5060 Ti. Setting workers=0 disables multiprocessing for stable training, though data loading will be slower.

### Why low batch sizes?
With workers=0 and no caching, batch sizes are reduced to prevent CUDA out of memory errors:
- **YOLO models**: batch=4 (auto-determined for 8GB VRAM)
- **Transformer models**: batch=2 (auto-determined for 8GB VRAM)

### Performance Trade-offs
- **Stability**: ✓ No crashes, no memory errors
- **Speed**: ✗ Slower data loading (workers=0)
- **Training time**: ~2-3x slower than with workers=4 and higher batch sizes
- **Final model quality**: ✓ Same accuracy, just takes longer to train

## Questions?

For issues or questions, check the training logs:
- Test log: `model_test_output/test_log.json`
- Training log: `model_output_gpu/training_log.json`
- Individual model results: `model_output_gpu/{DATASET}/{MODEL}/results_summary.json`

---

**Last Updated**: 2025-11-26
**Configuration**: RTX 5060 Ti 8GB, Windows, PyTorch 2.9.1+cu130, Workers=0, Batch 2-4
