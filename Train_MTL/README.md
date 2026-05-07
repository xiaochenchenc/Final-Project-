# Train_MTL Full Reproducible Guide

This guide is designed so that a beginner can run the entire project end-to-end:

- environment setup
- data preprocessing
- model training (multi-task and single-task)
- ablation experiments (Transformer / CNN / BiGRU / CBAM)
- evaluation and confusion matrix generation

All commands below are for Windows PowerShell.

---

## 1) Environment Setup

### 1.1 Enter project directory

```powershell
cd c:\Users\86139\Desktop\Train_MTL
```

### 1.2 Create and activate a virtual environment (recommended)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

### 1.3 Install dependencies

```powershell
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install numpy pandas scikit-learn tqdm matplotlib seaborn openpyxl xlrd
pip install transformers datasets accelerate
```

If you do not have an NVIDIA GPU, install CPU-only PyTorch instead.

---

## 2) Data Preparation

Raw data file:

- `Data/data_raw.csv`

### 2.1 Build default processed dataset

```powershell
python Data_Process/prepare_data_raw.py
```

Outputs:

- `Data/processed/train.csv`
- `Data/processed/val.csv`
- `Data/processed/test.csv`
- `Data/processed/metadata.json`

### 2.2 Build grouped datasets used in experiments

#### Group5

```powershell
python Data_Process/prepare_data_raw_group5.py
```

Outputs:

- `Data/processed_group5/train.csv`
- `Data/processed_group5/val.csv`
- `Data/processed_group5/test.csv`
- `Data/processed_group5/metadata.json`

#### Group8

```powershell
python make_cause_groups_8.py --codes_xls Data/Train_Accident_Cause_Codes.xls --out_dir Data
python Data_Process/prepare_data_raw_group8.py
```

#### Group50

```powershell
python make_cause_groups_50.py --codes_xls Data/Train_Accident_Cause_Codes.xls --out_dir Data
python Data_Process/prepare_data_raw_group50.py
```

---

## 3) Dataset Path Used in Commands

All commands below use:

- `Data/processed_group5`

If you want another dataset, replace `Data/processed_group5` in each command with:

- `Data/processed`
- `Data/processed_group8`
- `Data/processed_group50`

---

## 4) Single-Task Training: Cause

### 4.1 Transformer baseline

```powershell
python train_raw_cause.py --data_dir Data/processed_group5 --epochs 30 --early_stop_patience 10 --batch_size 256 --lr 1e-3 --emb_dim 128 --n_heads 4 --n_layers 2 --device cuda --save checkpoints/raw_cause.pt
```

### 4.2 Transformer + CNN

```powershell
python train_raw_cause.py --data_dir Data/processed_group5 --epochs 30 --early_stop_patience 10 --batch_size 256 --lr 1e-3 --emb_dim 128 --n_heads 4 --n_layers 2 --device cuda --abl_model --abl_addon cnn --abl_cnn_kernel 3 --save checkpoints/raw_cause_tfm_cnn_full.pt
```

### 4.3 Transformer + BiGRU

```powershell
python train_raw_cause.py --data_dir Data/processed_group5 --epochs 30 --early_stop_patience 10 --batch_size 256 --lr 1e-3 --emb_dim 128 --n_heads 4 --n_layers 2 --device cuda --abl_model --abl_addon bigru --abl_bigru_layers 1 --save checkpoints/raw_cause_tfm_bigru_full.pt
```

### 4.4 Transformer + CBAM

```powershell
python train_raw_cause.py --data_dir Data/processed_group5 --epochs 30 --early_stop_patience 10 --batch_size 256 --lr 1e-3 --emb_dim 128 --n_heads 4 --n_layers 2 --device cuda --abl_model --abl_addon cbam --save checkpoints/raw_casuse_tfm_cbam_full.pt
```

---

## 5) Single-Task Training: Severity

### 5.1 Transformer baseline

```powershell
python train_raw_severity.py --data_dir Data/processed_group5 --epochs 30 --early_stop_patience 10 --batch_size 256 --lr 1e-3 --emb_dim 128 --n_heads 4 --n_layers 2 --monitor acc --amp --device cuda --save checkpoints/raw_severity.pt
```

### 5.2 Transformer + CNN

```powershell
python train_raw_severity.py --data_dir Data/processed_group5 --epochs 30 --early_stop_patience 10 --batch_size 256 --lr 1e-3 --emb_dim 128 --n_heads 4 --n_layers 2 --monitor acc --amp --device cuda --abl_model --abl_addon cnn --abl_cnn_kernel 3 --save checkpoints/raw_severity_tfm_cnn_full.pt
```

### 5.3 Transformer + BiGRU

```powershell
python train_raw_severity.py --data_dir Data/processed_group5 --epochs 30 --early_stop_patience 10 --batch_size 256 --lr 1e-3 --emb_dim 128 --n_heads 4 --n_layers 2 --monitor acc --amp --device cuda --abl_model --abl_addon bigru --abl_bigru_layers 1 --save checkpoints/raw_severity_tfm_bigru_full.pt
```

### 5.4 Transformer + CBAM

```powershell
python train_raw_severity.py --data_dir Data/processed_group5 --epochs 30 --early_stop_patience 10 --batch_size 256 --lr 1e-3 --emb_dim 128 --n_heads 4 --n_layers 2 --monitor acc --amp --device cuda --abl_model --abl_addon cbam --save checkpoints/raw_severity_tfm_cbam_full.pt
```

---

## 6) Additional Ablation Switches

Use these with `--abl_model` in `train_raw_cause.py` or `train_raw_severity.py`:

- disable positional encoding: `--abl_no_pos`
- remove Transformer blocks: `--abl_transformer_layers 0`
- CLS pooling + pre-head LayerNorm: `--abl_pooling cls --abl_pre_head_ln`
- ablation branch Transformer-only: `--abl_addon none`

---

## 7) Quick Batch Ablation (One Command)

```powershell
python run_ablation_suite_quick.py
```

Outputs:

- summary: `results/ablation_quick/ablation_summary_quick.csv`
- logs: `results/ablation_quick/*.log`
- checkpoints: `checkpoints/ablation_quick/*.pt`

---

## 8) Evaluation + Confusion Matrices

### 8.1 Validation split

```powershell
python report_experiments.py --data_dir Data/processed_group5 --split val --out_dir results/experiment_report --batch_size 256
```

### 8.2 Test split

```powershell
python report_experiments.py --data_dir Data/processed_group5 --split test --out_dir results/experiment_report --batch_size 256
```

Main outputs:

- `results/experiment_report/verify_metrics_val.csv`
- `results/experiment_report/verify_metrics_test.csv`
- `results/experiment_report/cm_*.png`

---


## 9) Important Notes

- Baseline vs enhanced models:
  - no `--abl_model` => Transformer baseline
  - `--abl_model --abl_addon cnn|bigru|cbam` => enhanced model

- Severity labels (0/1/2) are rule-derived during preprocessing, not dynamically thresholded during training.

- For CPU-only run:
  - remove `--device cuda --amp`
  - or use `--force_cpu` where supported

---

## 10) Fast Minimal Repro Path

```powershell
cd c:\Users\86139\Desktop\Train_MTL
python Data_Process/prepare_data_raw_group5.py
python train_raw_severity.py --data_dir Data/processed_group5 --epochs 30 --batch_size 256 --lr 1e-3 --device cuda --save checkpoints/raw_severity.pt
python train_raw_severity.py --data_dir Data/processed_group5 --epochs 30 --batch_size 256 --lr 1e-3 --device cuda --abl_model --abl_addon cbam --save checkpoints/raw_severity_tfm_cbam_full.pt
python report_experiments.py --data_dir Data/processed_group5 --split val --out_dir results/experiment_report --batch_size 256
```

You will get:

- baseline and CBAM checkpoints
- validation metrics CSV
- confusion matrix PNGs
