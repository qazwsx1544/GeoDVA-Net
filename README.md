# GeoDVA-Net &mdash; Base Variant (ModelNet40)

This directory contains the source code and pretrained checkpoint for the **base** (full-featured) variant of **GeoDVA-Net**, trained on the ModelNet40 point cloud classification benchmark. The base variant integrates all three core modules &mdash; Geometric Information Expansion (GIE), Iterative Feature Expansion (IFE), and Global CNN-Vector Attention (GCVA) &mdash; achieving strong classification performance.

> **Paper:** *GeoDVA-Net: Enhancing Point Cloud Recognition via Geometry-Aware Parallel Local&ndash;Global Coupling*

## Results

| Dataset    | Overall Accuracy (OA) | 
|------------|:---------------------:|
| ModelNet40 | **93.48%**            | 

## Directory Structure

```
base/
├── README.md
└── source/
    ├── config/modelnet/
    │   └── modelnet40.yaml                    # Training configuration
    ├── model/GeoDVA/
    │   ├── geodvanet.py                       # Main model definition
    │   ├── geodvanet_modules.py               # Core modules (GIE, IFE, GCVA, PCT)
    │   └── input_adapter.py                   # Input parsing utility
    ├── tool/
    │   └── train_geodvanet_modelnet40.py      # Training & evaluation script
    ├── util/                                  # Dataset loaders, transforms, config parser
    ├── lib/pointops/                          # CUDA point cloud operations (requires compilation)
    └── tests/                                 # Unit tests
```

## Requirements

- Python &ge; 3.8
- PyTorch &ge; 1.10 with CUDA support
- numpy, tensorboardX

**Build CUDA point operations** (required before training):

```bash
cd source/lib/pointops
python setup.py install
```

## Dataset Preparation

This experiment uses the **ModelNet40** dataset with pre-computed surface normals (1024 points per sample, 6 channels: XYZ + normals).

1. Download `modelnet40_normal_resampled` from the [official source](https://shapenet.cs.stanford.edu/media/modelnet40_normal_resampled.zip).
2. Extract to a local directory, e.g. `data/modelnet40_normal_resampled`.
3. Specify the data path via the `data_root` CLI argument (see below) or by editing `config/modelnet/modelnet40.yaml`.

## Training

Run from the `source/` directory with `PYTHONPATH=./` set.

**Minimal command:**

```bash
cd source
PYTHONPATH=./ CUDA_VISIBLE_DEVICES=0 python tool/train_geodvanet_modelnet40.py \
  --config config/modelnet/modelnet40.yaml \
  data_root /path/to/modelnet40_normal_resampled \
  ablation base_ife_gie_gcva \
  save_path exp/modelnet40/base
```

**Full command** (all hyperparameters explicit):

```bash
cd source
PYTHONPATH=./ CUDA_VISIBLE_DEVICES=0 python tool/train_geodvanet_modelnet40.py \
  --config config/modelnet/modelnet40.yaml \
  data_root /path/to/modelnet40_normal_resampled \
  classes 40 \
  epochs 200 \
  base_lr 0.001 \
  weight_decay 1e-4 \
  train_batch_size 12 \
  train_batch_size_val 8 \
  manual_seed 42 \
  ablation base_ife_gie_gcva \
  save_path exp/modelnet40/base
```

### Key Hyperparameters

| Parameter       | Value                                  |
|-----------------|----------------------------------------|
| Optimizer       | AdamW (lr=1e-3, weight_decay=1e-4)     |
| Scheduler       | CosineAnnealingLR (T_max=200, eta_min=1e-6) |
| Loss            | CrossEntropyLoss                       |
| Batch size      | 12 (train) / 8 (val)                   |
| Input           | 1024 points with normals (6D)          |
| Dropout         | 0.5                                    |
| Seed            | 42                                     |

## Pretrained Checkpoint

| File | Description | Download |
|------|-------------|----------|
| `9348.pth` | Best model weights (ModelNet40) | [Baidu Pan](https://pan.baidu.com/s/1Q4Og8SoB01genczWC0fniw?pwd=xp2d) (code: `xp2d`) |

To evaluate with the pretrained checkpoint:

```bash
cd source
PYTHONPATH=./ CUDA_VISIBLE_DEVICES=0 python tool/train_geodvanet_modelnet40.py \
  --config config/modelnet/modelnet40.yaml \
  --resume /path/to/9348.pth \
  data_root /path/to/modelnet40_normal_resampled
```

## Ablation Variants

The training script supports three ablation configurations via the `ablation` argument:

| Ablation Flag        | GIE | IFE | GCVA/PCT | Description           |
|----------------------|:---:|:---:|:--------:|----------------------|
| `base_ife`           |     | ✓   |          | IFE only              |
| `base_ife_gie`       | ✓   | ✓   |          | IFE + GIE             |
| `base_ife_gie_gcva`  | ✓   | ✓   | ✓        | Full model **(default)** |

## Citation

```bibtex
@article{zhou2025geodvanet,
  title   = {GeoDVA-Net: Enhancing Point Cloud Recognition via
             Geometry-Aware Parallel Local--Global Coupling},
  author  = {Zhou, Wenhao and others},
  journal = {The Visual Computer},
  year    = {2025}
}
```

## Acknowledgements

The `pointops` CUDA library is adapted from [Point Transformer](https://github.com/POSTECH-CVLab/point-transformer). We thank the authors for their open-source contributions.
