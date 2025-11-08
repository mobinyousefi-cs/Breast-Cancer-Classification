# Breast Cancer Classification with Deep Learning (CancerNet IDC)

A clean, reproducible deep-learning project for classifying **Invasive Ductal Carcinoma (IDC)** from breast histopathology images using **Keras/TensorFlow**.

The project builds and trains a compact CNN architecture called **CancerNet** on the public **IDC\_regular** dataset from Kaggle. It follows a modern Python project structure (PEP 621 + `pyproject.toml`, `src/` layout, tests, CI, and MIT license).

> **Objective:** Given a 50×50 histopathology image patch, classify it as **benign (0)** or **IDC-positive (1)**.

---

## 1. Project Structure

```text
breast-cancer-idc-classification/
├─ .github/
│  └─ workflows/
│     └─ ci.yml
├─ src/
│  └─ breast_cancer_idc/
│     ├─ __init__.py
│     ├─ config.py
│     ├─ data.py
│     ├─ model.py
│     ├─ train.py
│     ├─ evaluate.py
│     ├─ visualize.py
│     └─ utils/
│        ├─ __init__.py
│        └─ logger.py
├─ tests/
│  ├─ test_config.py
│  └─ test_model.py
├─ .editorconfig
├─ .gitignore
├─ LICENSE
├─ pyproject.toml
└─ README.md
```

---

## 2. Dataset

- **Name:** Breast Histopathology Images (IDC\_regular)
- **Source (Kaggle):** `breast-histopathology-images` by Paul Mooney
- **Patches:** 277,524 image patches (50×50)
- **Classes:**
  - `0` – Benign (no IDC)
  - `1` – IDC-positive
- **Format:** `.png` images organized in nested folders like:

```text
IDC_regular_ps50_idx5/
├─ 0/
│  ├─ 10253_idx5_x1351_y1101_class0.png
│  └─ ...
└─ 1/
   ├─ 8863_idx5_x651_y901_class1.png
   └─ ...
```

> ⚠️ **Important:** The script expects the Kaggle dataset to be extracted so that the root directory passed to `--data-dir` contains the `0/` and `1/` folders (as in the original dataset).


---

## 3. Installation

### 3.1. Clone the Repository

```bash
git clone https://github.com/mobinyousefi-cs/breast-cancer-idc-classification.git
cd breast-cancer-idc-classification
```

### 3.2. Create & Activate Virtual Environment

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate
```

### 3.3. Install Dependencies

```bash
pip install --upgrade pip
pip install -e .[dev]
```

This installs:

- **Core:** `tensorflow`, `numpy`, `pandas`, `scikit-learn`, `matplotlib`, `Pillow`
- **Dev:** `pytest`, `ruff`, `black`

---

## 4. Usage

### 4.1. Training CancerNet

After downloading and extracting the IDC dataset, run:

```bash
python -m breast_cancer_idc.train \
  --data-dir "path/to/IDC_regular_ps50_idx5" \
  --output-dir "artifacts" \
  --epochs 20 \
  --batch-size 64
```

Key arguments:

- `--data-dir`   – Root directory of the extracted IDC dataset (must contain `0/` and `1/` subfolders).
- `--output-dir` – Directory where models, history, and reports will be saved (default: `artifacts/`).
- `--epochs`     – Number of training epochs (default in config).
- `--batch-size` – Mini-batch size for training.

During training, the script will:

1. Build a CSV dataframe of image paths and labels.
2. Split the data into **train/validation/test** partitions.
3. Build `tf.data` pipelines with optional on-the-fly augmentation.
4. Define and compile **CancerNet** using Keras.
5. Train with callbacks (early stopping, learning-rate scheduling, model checkpointing).
6. Save:
   - Best model (`artifacts/models/cancernet_idc.h5`)
   - Train/val/test splits (`artifacts/splits/*.csv`)
   - Training history (`artifacts/history/history.json`)
   - Text reports (`artifacts/reports/classification_report.txt`)
   - Confusion matrix (`artifacts/reports/confusion_matrix.npy`)


### 4.2. Evaluating a Saved Model

To run evaluation on the saved **test** split and model:

```bash
python -m breast_cancer_idc.evaluate \
  --data-dir "path/to/IDC_regular_ps50_idx5" \
  --artifacts-dir "artifacts"
```

This will:

- Rebuild the test dataset from the saved `test.csv` (image paths + labels).
- Load the trained model from `artifacts/models/cancernet_idc.h5`.
- Compute metrics (loss, accuracy, AUC) and confusion matrix.
- Print and log the results.


### 4.3. Plotting Training Curves & Confusion Matrix

The training script can call visualization helpers automatically, but you can also run them manually from a Python session:

```python
from pathlib import Path
import json
import numpy as np

from breast_cancer_idc.visualize import plot_training_curves, plot_confusion_matrix

artifacts_dir = Path("artifacts")

# 1) Training curves
history_path = artifacts_dir / "history" / "history.json"
with history_path.open("r", encoding="utf-8") as f:
    history_dict = json.load(f)

plot_training_curves(history_dict, artifacts_dir / "figures" / "training_curves.png")

# 2) Confusion matrix
cm = np.load(artifacts_dir / "reports" / "confusion_matrix.npy")
plot_confusion_matrix(cm, artifacts_dir / "figures" / "confusion_matrix.png",
                      class_names=["Benign", "IDC"])
```

---

## 5. CancerNet Architecture (High-Level)

`breast_cancer_idc.model.build_cancernet` defines a compact CNN architecture inspired by CancerNet-style models used in histopathology image classification:

- Input: 50×50×3 patches
- Convolutional blocks with:
  - `Conv2D` → `BatchNormalization` → `ReLU` → `MaxPooling2D`
- `Dropout` for regularization
- `GlobalAveragePooling2D` + dense layers
- Output: 2-unit dense layer with `softmax` activation for **benign vs IDC**

Loss & metrics:

- `SparseCategoricalCrossentropy`
- `accuracy`, `AUC`

---

## 6. Configuration

Most configuration is centralized in `breast_cancer_idc.config`:

- Image size, channels, and class count
- Train/validation/test split ratios
- Batch size, epochs, learning rate, random seed
- Default paths for data and artifacts

You can override some of these via CLI arguments in `train.py` and `evaluate.py`.

---

## 7. Running Tests & Linting

### 7.1. Unit Tests

```bash
pytest
```

### 7.2. Linting (Ruff) & Formatting (Black)

```bash
# Lint
ruff check src tests

# Format
black src tests
```

The GitHub Actions workflow in `.github/workflows/ci.yml` runs both linting and tests on every push and pull request.

---

## 8. Notes & Best Practices

- **Reproducibility:** Seeding for `numpy`, `random`, and TensorFlow is handled in `data.py`.
- **Large Dataset:** The full IDC dataset is large; ensure you have enough disk space and preferably a GPU for reasonable training speed.
- **Experimentation:** You can modify `build_cancernet` to experiment with deeper networks, additional regularization, or different activation/normalization strategies.

---

## 9. License

This project is released under the **MIT License**. See the `LICENSE` file for details.

---

## 10. Citation & References

If you use this code in academic work, consider citing:

- The original IDC dataset (breast histopathology images) Kaggle page.
- Deep learning and histopathology classification papers based on IDC\_regular.

You may also credit:

> **Author:** Mobin Yousefi (GitHub: https://github.com/mobinyousefi-cs)

