# Fish Species Classification (ResNet-18 Transfer Learning)

Fine-tuned ResNet-18 that classifies fish images into 11 categories (10 most common fish species from BD fish market plus a non-fish `Others_DS` class). Early layers are frozen; only the last residual block and a new classifier head are trained, keeping training fast on limited data. Features class-weighted loss, strong augmentation, checkpoint resuming, and evaluation with a confusion matrix and per-class metrics.

> Fill in the remaining `<placeholders>` (dataset link, license) before publishing.

## Highlights

- Transfer learning: early layers frozen, `layer4` + new classifier head trained
- Heavy data augmentation (crop, flip, rotation, color jitter, perspective, blur, random erasing)
- Class-imbalance handling via weighted loss (or `WeightedRandomSampler`)
- Resumable training with checkpoints, plus a separate best-validation checkpoint
- Evaluation with confusion matrix, per-class precision/recall/F1, and sample predictions
- Lastly introduced a streamlit web interface where predicted fish info is provided in Bengali.

## Results

Evaluated on the held-out test set (447 images) using the best-validation checkpoint (epoch 34 of 50).

| Metric | Value |
|---|---|
| Test accuracy | **94.18%** |
| Macro F1 | 0.9386 |
| Weighted F1 | 0.9459 |
| Best validation accuracy / loss | 96.05% / 0.1370 |

**Per-class test results**

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| Black Rohu | 0.9130 | 0.8400 | 0.8750 | 25 |
| Catla | 0.9362 | 1.0000 | 0.9670 | 44 |
| Common Carp | 0.9815 | 1.0000 | 0.9907 | 53 |
| Grass Carp | 0.9318 | 0.9318 | 0.9318 | 44 |
| Mirror Carp | 1.0000 | 0.9643 | 0.9818 | 28 |
| Mrigal | 0.8276 | 0.9231 | 0.8727 | 26 |
| Nile Tilapia | 0.9750 | 1.0000 | 0.9873 | 39 |
| Others_DS | 0.9649 | 1.0000 | 0.9821 | 55 |
| Rohu | 0.9623 | 0.8947 | 0.9273 | 57 |
| Silver Carp | 0.9259 | 0.8333 | 0.8772 | 30 |
| Striped Catfish | 0.9348 | 0.9348 | 0.9348 | 46 |

The weakest classes are Silver Carp, Black Rohu and Rohu, which are visually similar to other carps. Small classes (such as Black Rohu, 25 test images) make the per-class numbers noisy.

Save your plots to `assets/` (for example with `plt.savefig("assets/confusion_matrix.png", dpi=150)` before `plt.show()`) so these links render:

![Confusion matrix](assets/confusion_matrix.png)
![Sample predictions](assets/sample_predictions.png)

## Project Structure

```
fish-classifier/
├── notebooks/
│   └── Fish_classification.ipynb   # training + evaluation notebook
├── assets/                         # result images used in this README
├── models/                         # saved checkpoints (not tracked by git)
├── AppDes.py                       # it's the web interface
├── requirements.txt
├── .gitignore
└── README.md
```

## Dataset

The dataset is **not included** in this repository.

Expected folder layout (one subfolder per class):

```
<DATA_ROOT>/
├── train/
│   ├── <class_1>/ img1.jpg ...
│   └── <class_2>/ ...
├── validation/
└── test/
```

- Source: `<link to the dataset, e.g. Kaggle>`
- Classes (11): Black Rohu, Catla, Common Carp, Grass Carp, Mirror Carp, Mrigal, Nile Tilapia, Rohu, Silver Carp, Striped Catfish, and `Others_DS` (non-fish images such as landscapes and roads, used as a rejection class)

## Setup

```bash
git clone https://github.com/<your-username>/fish-classifier.git
cd fish-classifier

python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

A CUDA GPU is recommended but not required.

## Usage

1. Open `notebooks/Fish_classification.ipynb`.
2. Set `DATA_ROOT` in the Config cell to your dataset path.
3. Run all cells to train and evaluate.

Key settings (Config cell):

| Variable | Default | Meaning |
|---|---|---|
| `MAX_EPOCHS` | 50 | Last epoch number to train to |
| `BATCH_SIZE` | 32 | Images per step |
| `LR` | 1e-4 | Learning rate |
| `USE_SAMPLER` | False | `True` = weighted sampler, `False` = weighted loss |

Training resumes automatically if the checkpoint at `MODEL_PATH` (default `fish_v2_last.pth`) exists. To retrain from scratch, change `MODEL_PATH` and `BEST_PATH` to new filenames. Evaluation uses `BEST_PATH` (`fish_v2_best.pth`) when it exists.

## Model

**Architecture:** ResNet-18, an 18-layer residual convolutional network, fine-tuned by transfer learning from ImageNet weights to classify 11 categories (10 fish species + `Others_DS`).

| Stage | Output size | Channels | Status |
|---|---|---|---|
| Input | 224x224 | 3 | RGB, ImageNet-normalized |
| `conv1` + BN + max-pool | 56x56 | 64 | Frozen |
| `layer1` (2 residual blocks) | 56x56 | 64 | Frozen |
| `layer2` | 28x28 | 128 | Frozen |
| `layer3` | 14x14 | 256 | Frozen |
| `layer4` | 7x7 | 512 | **Trained** |
| Global average pool | 1x1 | 512 | - |
| `fc` (Linear 512 -> 11) | - | 11 | **Trained (new head)** |

- **Total parameters:** ~11.2M, of which ~8.4M are trainable (`layer4` + `fc`)
- **Input:** RGB image resized/cropped to 224x224
- **Output:** 11 logits, one per class (apply softmax for probabilities)
- **Why transfer learning:** the frozen early layers already encode general features (edges, textures, shapes), so only the high-level layers need to adapt to fish. This works well on small and medium datasets.

**Training setup**

| Component | Choice |
|---|---|
| Loss | Cross-entropy, class-weighted for imbalance |
| Optimizer | Adam (lr 1e-4, weight decay 1e-4) |
| Scheduler | ReduceLROnPlateau (x0.1 after 5 epochs without improvement) |
| Augmentation | Random crop, flip, rotation, color jitter, affine, perspective, blur, random erasing |
| Batch size | 32 |
| Epochs | Up to 50, with resumable checkpoints |

**Limitations**

- Handles non-fish scenes through the `Others_DS` class (55/55 recalled on the test set), but a fish species outside the 10 trained ones would likely be forced into one of them.
- May perform worse on photos whose background, lighting or camera differ from the training data.
- Visually similar species may be confused (see the confusion matrix).
- ResNet-18 is a small backbone; larger models (ResNet-50, ConvNeXt, ViT) may reach higher accuracy at higher compute cost.

## Pretrained Weights

Trained weights are not stored in the repo. Download from: `<GitHub Releases / Google Drive link>`
and place the file in `models/`.

## License

`<MIT / Apache-2.0 / etc.>`

## Acknowledgements

- He et al., *Deep Residual Learning for Image Recognition* (ResNet)
- Dataset: `BD-freshwater-fish: An image dataset from Bangladesh for AI-powered automatic fish species classification and detection toward smart aquaculture`
