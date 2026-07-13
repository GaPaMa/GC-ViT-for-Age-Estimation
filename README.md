# GC-ViT for Facial Age Estimation

Official implementation of **[A Global-Context Vision Transformer for Facial Age Estimation](https://link.springer.com/article/10.1007/s12559-026-10605-7)**, published open access in *Cognitive Computation* (2026).

The method adapts GC-ViT Small to scalar age regression with a compact MLP head. It combines local window attention and stage-wise global context, and uses age-aware region replacement (ARR) as a training-only regularizer.

<p align="center">
  <img src="assets/gc_vit_architecture.jpg" alt="Complete GC-ViT architecture for facial age estimation" width="100%">
</p>

<p align="center"><em>Complete GC-ViT facial-age architecture, including ARR, the hierarchical encoder, global average pooling, and the regression head.</em></p>

## Highlights

- GC-ViT Small backbone with local and global self-attention.
- Global average pooling followed by a lightweight `[32, 1]` regression head for MORPH II, AFAD, and UTKFace.
- Composite regression objectives using MAE with MSE or SmoothL1.
- Age-aware region replacement with age-proximal donors and area-weighted soft labels.
- Full author training stack: configuration loader, registered datasets/models/losses/metrics, Accelerate trainer, optimizers, schedulers, evaluation, and optional Grad-CAM.
- Experiments on MORPH II, AFAD, IMDB-Clean, and UTKFace.

## Age-aware region replacement (ARR)

The ARR implementation is in [`src/age_estimation/face_region_replace.py`](src/age_estimation/face_region_replace.py) and is connected to the training dataset in [`src/age_estimation/datasets.py`](src/age_estimation/datasets.py).

With probability `p = 0.25`, ARR selects one or two regions from five aligned-face templates: forehead, left cheek, right cheek, nose, and mouth-chin. It then uses either:

- an age-proximal donor sampled from the training split; or
- a horizontally flipped region from the same face.

Donor content is colour-adapted and blended with a feathered mask. In donor mode, the regression target is interpolated according to the replaced area:

$$
y' = (1 - \lambda)y_i + \lambda y_j,
$$

where $y_i$ is the original age, $y_j$ is the donor age, and $\lambda$ is the replaced-area fraction. Self-flip mode keeps the original label. ARR is disabled for validation and testing.

The paper-aligned MORPH II configuration uses `p = 0.25`, age tolerance `τ = 5`, `K ∈ {1, 2}`, donor probability `0.6`, and feather size `21`.

<p align="center">
  <img src="assets/arr_examples.jpg" alt="Age-aware region replacement examples" width="100%">
</p>

<p align="center"><em>ARR examples from the paper. The forced examples expose the selected region; the normal training examples use colour adaptation and feathered blending.</em></p>

## Reported results

Best single-run results reported in the published paper:

| Dataset | Training setup | MAE (years) ↓ | CS@5 ↑ |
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

GC-ViT Small has 50.52 M parameters and requires 8.572 GFLOPs for a 224 × 224 forward pass in the reported setting. It is an accuracy-oriented transformer baseline rather than a lightweight deployment model.

## Repository structure

```text
assets/
  gc_vit_architecture.jpg       Complete architecture figure
  arr_examples.jpg              ARR examples from the paper
configs/
  gc_vit_morph2.py              Paper-aligned MORPH II parameters
scripts/
  train.py                      Training entry point
  train.sh                      Single-/multi-GPU launcher
  device.sh                     GPU discovery helper
  evaluate.py                   MAE, PC, CS@5, and CS@10 evaluation
  gradcam.py                    Optional qualitative visualization
src/age_estimation/
  configs.py                    Python configuration loader
  data.py                       Albumentations pipelines
  datasets.py                   Split loader and ARR integration
  face_region_replace.py        ARR implementation
  models/gc_vit.py              Author GC-ViT regression model
  losses/                       Composite and optional center losses
  metrics.py                    Paper evaluation metrics
  optimizers.py                 Optimizer registry
  schedulers.py                 Warmup-cosine and other schedulers
  trainer.py                    Accelerate training/evaluation loop
```

## Installation

Python 3.10 or later is recommended.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -e .
```

For Grad-CAM:

```bash
pip install -e ".[visualization]"
```

The backbone is provided by `timm`; the training loop uses Hugging Face Accelerate.

## Dataset preparation

Datasets are not included. Set `AGE_DATA_ROOT` to the directory containing each dataset and its split indices:

```text
/path/to/datasets/
  MORPH2/
    Train.pkl
    Val.pkl
    Test.pkl
    images/...
```

CSV, JSON, JSONL, and pickle split files are supported. A CSV split needs at least `path` and `age` columns:

```csv
path,age
images/000001.jpg,43
images/000002.jpg,51
```

Relative image paths are resolved below `AGE_DATA_ROOT/MORPH2/`. A combined index may also include a `split` column. Update the `dataset` and split paths in the Python configuration for AFAD, IMDB-Clean, or UTKFace.

The paper uses random 72/8/20 train/validation/test partitions for MORPH II and AFAD, the established IMDB-Clean split, and the CORAL/MiVOLO UTKFace subset covering ages 21–60.

## Training

The included MORPH II configuration uses GC-ViT Small, 224 × 224 inputs, AdamW at `2e-4`, weight decay `0.05`, warmup-cosine scheduling, gradient clipping at `1.0`, ARR, and the paper's MORPH II composite loss.

```bash
AGE_DATA_ROOT=/path/to/datasets \
bash scripts/train.sh configs/gc_vit_morph2.py
```

To choose GPUs explicitly:

```bash
CUDA_VISIBLE_DEVICES=0,1 AGE_DATA_ROOT=/path/to/datasets \
bash scripts/train.sh configs/gc_vit_morph2.py
```

For IMDB-Clean, AFAD, and UTKFace, use MAE + SmoothL1 with weights `0.7/0.3`; IMDB-Clean uses a `[64, 1]` regression head, while the other reported configurations use `[32, 1]`.

## Evaluation

Evaluation is the core reproducibility command: it loads a checkpoint and reports the four paper metrics on the configured validation or test split.

```bash
AGE_DATA_ROOT=/path/to/datasets \
python scripts/evaluate.py \
  --config_file configs/gc_vit_morph2.py \
  --checkpoint /path/to/best.pth \
  --split test
```

## Grad-CAM (optional)

Grad-CAM is not required to train the model or reproduce the numerical metrics. It is included only for the qualitative attention analysis presented in the paper.

```bash
AGE_DATA_ROOT=/path/to/datasets \
python scripts/gradcam.py \
  --config_file configs/gc_vit_morph2.py \
  --checkpoint /path/to/best.pth \
  --max_samples 32 \
  --output outputs/gradcam
```

The script discovers the deepest GC-ViT stage block instead of using a layer name from another architecture.

## Dataset and responsible-use notice

MORPH II, AFAD, IMDB-Clean, and UTKFace have their own access and usage conditions. Obtain each dataset from its official source and follow its licence.

Facial age estimation can be affected by demographic imbalance, image quality, and domain shift. Do not use this research implementation as the sole basis for consequential decisions or age verification.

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

GC-ViT was introduced by Hatamizadeh et al. Please also cite the original GC-ViT paper when using the backbone.

## License

The project code is released under the MIT License. Third-party libraries and datasets retain their own licences.
