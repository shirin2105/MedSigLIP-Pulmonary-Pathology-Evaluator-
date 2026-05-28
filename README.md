# MedSigLIP — NIH Chest X-ray Multi-label Classification

Pipeline: frozen MedSigLIP embedding → Linear Probe trên 14 bệnh của NIH Chest X-ray.

## Pipeline

```
Phase 0: Data Preparation  →  Phase 1: Feature Extraction  →  Phase 2: Linear Probe
(Tạo CSV 14 nhãn)             (Trích embedding 1152-d)        (LR + MLP, so sánh AUC)
```

## Kết quả

| Model | Macro AUC (Test) |
|-------|:----------------:|
| Logistic Regression | 0.8011 |
| MLP Probe (2 lớp) | **0.8405** |

### AUC per class (MLP Probe)

| Disease | AUC |
|---------|:---:|
| Hernia | 0.924 |
| Emphysema | 0.922 |
| Edema | 0.906 |
| Cardiomegaly | 0.901 |
| Pneumothorax | 0.897 |
| Effusion | 0.878 |
| Fibrosis | 0.832 |
| Atelectasis | 0.831 |
| Mass | 0.823 |
| Consolidation | 0.819 |
| Pleural_Thickening | 0.797 |
| Nodule | 0.767 |
| Pneumonia | 0.753 |
| Infiltration | 0.717 |

## Tối ưu

- FP16 inference + `channels_last` memory format
- OpenCV loading thay PIL (nhanh ~2x)
- DataLoader với `pin_memory`, `persistent_workers`, `prefetch_factor`
- Early stopping trên MLP (patience=5)
- `class_weight="balanced"` cho Logistic Regression

## Yêu cầu

- `huggingface_hub`, `torch`, `transformers`, `scikit-learn`, `tqdm`, `opencv-python`, `kagglehub`
- HF token (để tải MedSigLIP gated model)
