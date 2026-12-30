<p align="center"><img src=".github/banner.svg" width="100%" alt="GeoVision: Reading land use from satellite images" /></p>

# GeoVision

Land-use classification from satellite images, built on the [EuroSAT](https://github.com/phelber/EuroSAT) dataset (10 classes).

**Status: in progress.** The data pipeline and model factory are written. The training loop, metrics and later notebooks are still empty files, so there are no results yet.

```mermaid
flowchart LR
  A[EuroSAT images] --> B[Splits, mean and std]
  B --> C[Dataset and augmentation]
  C --> D[Model factory]
  D -.-> E[Training loop]
  E -.-> F[Model comparison]
  F -.-> G[Grad-CAM]
  F -.-> H[Export and inference]
```

Solid arrows are built. Dotted arrows are planned.

## What works

| Part | Where |
| --- | --- |
| Class balance and sample analysis | [`notebooks/00_dataset_analysis.ipynb`](notebooks/00_dataset_analysis.ipynb) |
| Channel mean and standard deviation | [`notebooks/01_dataset_mean_std.ipynb`](notebooks/01_dataset_mean_std.ipynb) |
| Dataset class, transforms, seeding, logging | [`geovision/utils/`](geovision/utils/) |
| Pretrained model factory, with ResNet, DenseNet, EfficientNet, ConvNeXt, ViT, Swin, DINOv2 and CLIP | [`model_factory.py`](geovision/utils/model_factory.py) |
| One config file per model | [`configs/`](configs/) |

## What is next

1. `trainer.py`, `metrics.py` and `checkpoint.py`
2. Train ResNet-18 end to end in [`02_train.ipynb`](notebooks/02_train.ipynb), then the other models
3. Compare models, explain predictions with Grad-CAM, and export the best one

The full build order is in [`MILESTONES.txt`](geovision/docs/MILESTONES.txt).

## Setup

```bash
git clone https://github.com/couder-04/GeoVision.git
cd GeoVision
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

`configs/dataset.yaml` expects the images in `data/IMAGES` and the split files in `data/splits`. The dataset is not stored in this repository.
