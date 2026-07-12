# GC-ViT for Facial Age Estimation

Official code release for **[A Global-Context Vision Transformer for Facial Age Estimation](https://link.springer.com/article/10.1007/s12559-026-10605-7)**, published open access in *Cognitive Computation* (2026).

This work adapts the Global Context Vision Transformer (GC-ViT) to scalar facial-age regression. A lightweight MLP head is applied to the pooled final-stage embedding, combining GC-ViT's local window attention with global-context aggregation in a single hierarchical transformer.

<p align="center">
  <img src="assets/gc_vit_architecture.jpg" alt="GC-ViT architecture for facial age estimation" width="100%">
</p>

<p align="center"><em>Overall architecture of the GC-ViT framework used for facial age estimation.</em></p>

## Paper highlights

- Pure transformer age-estimation backbone without an auxiliary CNN branch.
- Local window self-attention combined with stage-wise global context.
- Composite regression objectives: MAE with MSE or SmoothL1.
- Evaluation on MORPH II, AFAD, IMDB-Clean, and UTKFace.
- Grad-CAM analysis, demographic analysis, repeated runs, and cross-dataset evaluation.

## Age-aware region replacement (ARR)

ARR is a training-only augmentation introduced to reduce over-reliance on isolated facial cues. With probability `p = 0.25`, it selects one or two semantically meaningful regions from the forehead, cheeks, nose, and mouth-chin area. The selected content is replaced using either an age-proximal donor face or a horizontally flipped region from the same image.

Donor content is colour-adapted and blended with a feathered mask to avoid hard boundaries. In donor mode, the target age is adjusted according to the replaced area:

$$
y' = (1 - \lambda)y_i + \lambda y_j,
$$

where $y_i$ is the original age, $y_j$ is the donor age, and $\lambda$ is the proportion of the replaced facial area. Self-flip mode retains the original label. ARR is disabled during validation and inference.

<p align="center">
  <img src="assets/arr_examples.jpg" alt="Age-aware region replacement examples" width="100%">
</p>

<p align="center"><em>Qualitative ARR examples. The forced visualisation on the left exposes the selected donor regions; the training configuration on the right uses colour adaptation and feathered blending.</em></p>

## Reported results

The table contains the best single-run GC-ViT results reported in the published paper. Lower MAE and higher CS@5 are better.

| Dataset | Training setup | MAE (years) | CS@5 |
|---|---|---:|---:|
| MORPH II | Target-only training | **2.41** | **88.78%** |
| AFAD | IMDB-Clean pretraining, then fine-tuning | **3.09** | **81.50%** |
| IMDB-Clean | Target-only training | **4.85** test | **62.25%** test |
| UTKFace | IMDB-Clean pretraining, then fine-tuning | **4.26** | **67.69%** |

<details>
<summary><strong>Repeated-run stability</strong></summary>

| Dataset | Best run | Mean ± standard deviation (test MAE) |
|---|---:|---:|
| MORPH II | 2.41 | 2.42 ± 0.0176 |
| AFAD | 3.09 | 3.10 ± 0.0095 |
| IMDB-Clean | 4.85 | 4.87 ± 0.0216 |
| UTKFace | 4.26 | 4.29 ± 0.0304 |

</details>

The published GC-ViT Small configuration has 50.52 M parameters and requires 8.572 GFLOPs per 224 x 224 forward pass. It is an accuracy-oriented transformer baseline, not a lightweight deployment model.

## Repository structure

```text
assets/
  gc_vit_architecture.jpg  Complete GC-ViT architecture
  arr_examples.jpg         ARR qualitative examples from the paper
configs/
  gcvit_small.yaml       Example paper-aligned configuration
scripts/
  train.py               Training entry point
  evaluate.py            MAE, Pearson, CS@5 and CS@10 evaluation
  gradcam.py             GC-ViT Grad-CAM visualisation
src/gcvit_age/
  model.py               GC-ViT age regressor and checkpoint loading
  data.py                CSV-indexed licensed-dataset loader
  losses.py              Composite regression objectives
  metrics.py             Paper evaluation metrics
tests/
  test_metrics.py
```

## Installation

Python 3.10 or later is recommended.

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -U pip
pip install -e .
```

The implementation uses the `gcvit_small` model provided by `timm`.

## Dataset index

Datasets are not included. Create a CSV index with relative image paths, numeric ages, and split labels:

```csv
path,age,split
MORPH2/000001.jpg,43,train
MORPH2/000002.jpg,51,val
MORPH2/000003.jpg,38,test
```

The paper uses the following protocols:

- MORPH II and AFAD: random 80/20 train/test split, with 10% of training held out for validation (72/8/20 overall).
- IMDB-Clean: the dataset's established split.
- UTKFace: the CORAL/MiVOLO subset within ages 21-60 (13,144 training and 3,287 test images).

These protocols may contain identity overlap. Results should therefore be interpreted as protocol-comparable benchmarks, not strict subject-disjoint evaluation.

## Training

The example configuration follows the MORPH II loss recipe (MAE + MSE, 0.6/0.4):

```bash
PYTHONPATH=src python scripts/train.py \
  --config configs/gcvit_small.yaml \
  --data-root /path/to/data \
  --index /path/to/morph2_index.csv \
  --output runs/morph2
```

For IMDB-Clean, AFAD, and UTKFace, change the loss to MAE + SmoothL1 with weights 0.7/0.3. The paper uses AdamW, weight decay 0.05, gradient clipping at 1.0, and a warmup-cosine schedule. The compact public trainer uses cosine annealing and is intended as a transparent starting point; exact reproduction also requires the paper's dataset-specific warmup schedule, preprocessing, ARR augmentation, and licensed data splits.

## Evaluation

```bash
PYTHONPATH=src python scripts/evaluate.py \
  --config configs/gcvit_small.yaml \
  --checkpoint runs/morph2/best.pth \
  --data-root /path/to/data \
  --index /path/to/morph2_index.csv \
  --split test
```

The command reports MAE, Pearson correlation, CS@5, and CS@10.

## Grad-CAM

```bash
PYTHONPATH=src python scripts/gradcam.py \
  --config configs/gcvit_small.yaml \
  --checkpoint runs/morph2/best.pth \
  --data-root /path/to/data \
  --index /path/to/morph2_index.csv \
  --split test \
  --max-samples 32 \
  --output outputs/gradcam
```

The script discovers the deepest GC-ViT stage block from the installed `timm` model instead of relying on a layer name from an unrelated architecture.

## Dataset and responsible-use notice

MORPH II, AFAD, IMDB-Clean, and UTKFace have their own access and usage conditions. This repository does not distribute images, annotations, generated indices, or pretrained weights containing restricted data. Obtain each dataset from its official source and follow its licence.

Facial age estimation can be affected by demographic imbalance, image quality, and domain shift. Do not use this research code as the sole basis for consequential decisions or age verification.

## Citation

```bibtex
@article{Maroun2026GCViTAge,
  title   = {A Global-Context Vision Transformer for Facial Age Estimation},
  author  = {Maroun, G. and Bekhouche, S. E. and Charafeddine, J. and Dornaika, F.},
  journal = {Cognitive Computation},
  volume  = {18},
  pages   = {72},
  year    = {2026},
  doi     = {10.1007/s12559-026-10605-7},
  url     = {https://link.springer.com/article/10.1007/s12559-026-10605-7}
}
```

GC-ViT was originally introduced by Hatamizadeh et al. If you use the backbone, please also cite the original GC-ViT paper and respect the licences of `timm` and its upstream implementations.

## License

The original code in this repository is released under the MIT License. Third-party libraries and datasets retain their own licences.
