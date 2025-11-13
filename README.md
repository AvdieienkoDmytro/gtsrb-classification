# GTSRB Traffic Sign Classification

Comparison of traditional ML, CNN, and Vision Transformer models on the German Traffic Sign Recognition Benchmark dataset.

## Dataset

**GTSRB** (German Traffic Sign Recognition Benchmark)
- 43 traffic sign classes
- ~50,000 training images
- ~12,600 test images
- Image sizes: 32×32 or 96×96 (depending on model)

## Project Structure

```
gtsrb-classification/
├── data/
│   ├── raw/                    # Original GTSRB data
│   ├── processed/              # Preprocessed 32×32 images
│   └── processed_96/           # Preprocessed 96×96 for ViT
├── notebooks/
│   ├── 0_data_preparation.ipynb
│   ├── 1_simple_models.ipynb
│   ├── 2_cnn_models.ipynb
│   └── 3_vit_model.ipynb
├── models/                     # Saved trained models
├── results/                    # Plots, metrics, confusion matrices
└── requirements.txt
```

## Models

### Level 1: Simple Models
- **Logistic Regression** (on PCA features)
- **SVM** (RBF kernel, PCA features)
- **Random Forest** (raw pixels)

### Level 2: CNN Models
- **Custom CNN** (3 conv blocks)
- **ResNet-34** (transfer learning, frozen backbone)

### Level 3: Transformer
- **Vision Transformer** (ViT-Tiny, fine-tuned on 96×96 images)

## Setup

### Local Setup

```PowerShell
cd gtsrb-classification

python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt

jupyter notebook
```

Download GTSRB dataset:
```python
from torchvision.datasets import GTSRB

train_dataset = GTSRB(root='data/raw', split='train', download=True)
test_dataset = GTSRB(root='data/raw', split='test', download=True)
```

Run notebooks in order:
1. `0_data_preparation.ipynb` - loads and preprocesses data
2. `1_simple_models.ipynb` - trains baseline models
3. `2_cnn_models.ipynb` - trains CNN models
4. `3_vit_model.ipynb` - trains Vision Transformer (local or Colab)

### Google Colab Setup (for ViT)

1. Run `resize_for_colab.py` locally to create `processed_96.zip`
2. Upload to Google Drive: `MyDrive/gtsrb-classification/data/`
3. Open `3_vit_model.ipynb` in Colab
4. Enable GPU: Runtime → Change runtime type → GPU
5. Uncomment Colab setup cell and run

## Results

Results are saved in `results/` directory:
- Accuracy and F1-score comparisons
- Training history plots
- Confusion matrices
- Model comparison tables

## Requirements

- Python 3.8+
- PyTorch 2.0+
- scikit-learn
- transformers
- See `requirements.txt` for full list

## Notes

- Simple models and CNNs can run on CPU
- Vision Transformer requires GPU (Google Colab recommended)
- ViT uses 96×96 images to fit in Colab memory constraints