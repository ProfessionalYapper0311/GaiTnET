# GaiTnET — Pathological Gait & Activity Recognition

Deep learning pipeline for detecting and classifying neurodegenerative gait disorders (**Parkinson's disease** and **Huntington's disease**) versus **Healthy controls** from wearable-style Ground Reaction Force (GRF) time-series signals, paired with **1D Grad-CAM** explainability.

## Objective

Neurodegenerative conditions alter stride rhythm, force symmetry, and stance/swing dynamics. This project builds and compares lightweight 1D temporal neural architectures on bilateral foot pressure signals sampled at 100 Hz — suitable for deployment outside clinical gait laboratories — while surfacing which gait phases drive each model prediction.

## Dataset & Preprocessing Pipeline

- **Dataset:** [PhysioNet Gait in Neurodegenerative Disease Database (GaitNDD)](https://physionet.org/content/gaitndd/1.0.0/), fetched automatically via `wfdb.dl_database('gaitndd', dl_dir='gait_data')`.
- **Target Classes (51 records; 13 `als*` records skipped):**
  - `0` — **Healthy** (`control*`): 2,574 windows
  - `1` — **Parkinson's** (`park*`): 2,772 windows
  - `2` — **Huntington's** (`hunt*`): 3,366 windows
  - **Total:** 8,712 segmented windows across 2 channels (`Left Foot` and `Right Foot` force sensors, `record.p_signal[:, :2]`).
- **Preprocessing (`prepare_clean_dataset`):**
  1. **Per-Record Z-Score Normalization:** `(sig - mean) / (std + 1e-7)` (records with near-zero variance `std < 1e-7` are skipped).
  2. **Sliding-Window Segmentation:** `WINDOW_SIZE = 900` samples (9 seconds at 100 Hz) with `STEP_SIZE = 450` samples (50% overlap); windows containing `NaN` values are discarded.
  3. **Stratified 3-Way Split (`random_state=42`):**
     - **Train:** 6,294 windows
     - **Validation:** 1,111 windows (15% of train+val)
     - **Held-Out Test:** 1,307 windows (15% of total, unseen during training)
  4. **Class Imbalance Handling:** Balanced class weights computed via `sklearn.utils.class_weight.compute_class_weight('balanced', ...)` during training.

## Model Architectures

All models are trained with `Adam(learning_rate=1e-4, clipnorm=1.0)`, `sparse_categorical_crossentropy`, `batch_size=64`, up to `20` epochs, `EarlyStopping(monitor='val_loss', patience=4, restore_best_weights=True)`, and `ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=2, min_lr=1e-6)`.

| Model | Architecture Summary | Role |
| :--- | :--- | :--- |
| **`GaitNet_CNN_BiLSTM`** (Model A) | `Conv1D(128, k=5)` → BN → `MaxPool(2)` → `Conv1D(64, k=3)` → BN → `MaxPool(2)` → `Bidirectional(LSTM(64))` → `Dropout(0.4)` → `Dense(32)` → `Dense(3, softmax)` (97,091 params) | Primary hybrid spatial-temporal model |
| **`GaitNet_PureCNN`** (Model B) | 3× (`Conv1D` [64/128/128, k=7/5/3] → BN → `MaxPool(2)`) → `GlobalAveragePooling1D` → `Dropout(0.4)` → `Dense(64)` → `Dense(3, softmax)` | Purely convolutional baseline |
| **`GaitNet_Transformer`** (Model C) | `Conv1D(32, k=1)` + Sinusoidal Positional Encoding → `MaxPool(4)` → `GaitTransformerBlock` (4-head `MultiHeadAttention`, `LayerNorm`, `Dropout(0.3)`, 64-unit FFN) → `GlobalAveragePooling1D` → `Dropout(0.3)` → `Dense(64)` → `Dense(3, softmax)` | Attention-based temporal encoder |

## Key Results & Explainability

### Held-Out Test Performance — `GaitNet_CNN_BiLSTM` (Model A)

Evaluated on the 1,307 held-out test windows (best weights restored from Epoch 19 with `val_accuracy: 0.9388`, `val_loss: 0.1809`):

| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| **Healthy** | 0.94 | 0.96 | 0.95 | 386 |
| **Parkinson's** | 0.90 | 0.92 | 0.91 | 416 |
| **Huntington's** | 0.93 | 0.91 | 0.92 | 505 |
| **Accuracy / Macro Avg** | **0.92** | **0.93** | **0.93** | **1,307** |

> **Note:** Saved outputs in `Project_DL_Final.ipynb` cover Model A (`GaitNet_CNN_BiLSTM`) and its Grad-CAM visualizations. Models B (`GaitNet_PureCNN`), C (`GaitNet_Transformer`), and the Phase 9 side-by-side comparison (`Accuracy`, `Macro F1`, `Params (M)`, and validation curves) are implemented in the notebook (Cells 19–27) and ready to run end-to-end.

### 1D Grad-CAM Explainability

- `compute_gradcam_1d` rebuilds a Keras 3 sub-model tapping the final convolutional layer (`conv1d_1`) and computes gradient-weighted feature map activations with `tf.GradientTape`, upsampled back to the 900-sample (9 s) window.
- `plot_gradcam_explanation` overlays highlighted gait segments (`importance > 0.08`) onto both Left and Right Foot GRF waveforms alongside the normalized temporal importance curve, allowing visual inspection of heel-strike, stance, and stride-transition cues driving each classification.

## Repository Structure

```text
GaiTnET/
├── Project_DL_Final.ipynb   # End-to-end training, evaluation, Grad-CAM, and model comparison notebook
├── requirements.txt         # Python dependencies
├── README.md                # Project documentation
├── LICENSE                  # MIT License
└── .gitignore               # Excludes virtualenvs, caches, raw gait_data/, and model weights
```

## Setup & Usage

1. **Clone the repository:**
   ```bash
   git clone https://github.com/ProfessionalYapper0311/GaiTnET.git
   cd GaiTnET
   ```

2. **Create and activate a virtual environment (recommended):**
   ```bash
   python -m venv .venv
   # Windows (PowerShell)
   .venv\Scripts\Activate.ps1
   # macOS / Linux
   source .venv/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Run the notebook:**
   ```bash
   jupyter notebook Project_DL_Final.ipynb
   ```
   Execute the cells sequentially (or open `Project_DL_Final.ipynb` in VS Code / Google Colab). On the first run, the notebook automatically downloads the PhysioNet `gaitndd` dataset into `gait_data/`, which is excluded from version control via `.gitignore`.

## License

This project is licensed under the [MIT License](LICENSE).
