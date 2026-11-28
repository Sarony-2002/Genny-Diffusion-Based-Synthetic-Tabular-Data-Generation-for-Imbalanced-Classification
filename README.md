# Genny: Diffusion-Based Synthetic Tabular Data Generation for Imbalanced Classification with Privacy-Aware Filtering

Final course project for the **Generative AI** course implementing **Genny**, a class-conditional Denoising Diffusion Probabilistic Model (DDPM) with a Nearest-Neighbor Distance Ratio (NNDR) privacy filter for severe class imbalance in financial fraud detection.

## Overview

In financial fraud benchmarks such as the ULB Credit Card Fraud Detection dataset, fraudulent transactions can represent as little as `0.19%` of data (a `512:1` imbalance ratio), causing standard classifiers and linear interpolation methods like SMOTE to struggle with complex fraud manifolds or false-alarm trade-offs.

Genny models tabular fraud vectors ($x_t \in \mathbb{R}^{31}$) using a residual MLP with **Feature-wise Linear Modulation (FiLM)** conditioning (~`1.34M` total parameters / `1,335,839` parameters), a **cosine noise schedule** ($T = 1000$, $s = 0.008$), **Exponential Moving Average (EMA)** weight tracking (`decay = 0.9999`) for inference, **Classifier-Free Guidance (CFG)** ($p_{\text{uncond}} = 0.10$, guidance scale $\lambda = 2.0$), and a post-generation **NNDR privacy filter** ($\tau = 0.50$).


## Dataset & Preprocessing

- **Dataset:** ULB Credit Card Fraud Detection dataset (`284,807` transactions; after removing `709` duplicates, `196,171` transactions remain: `195,789` legitimate and `382` fraudulent, `512:1` imbalance ratio).
- **Feature Engineering & Split:** Encodes `Time` as `sin`/`cos` cyclic components (`24`-hour period), applies `log(1 + Amount)` to `Amount`, fits `StandardScaler` on the training split only, and uses a stratified `70/10/20` train/validation/test split (`255` fraud samples in train; `73` fraud and `39,040` legitimate samples in test).

## Results (TSTR Downstream GBM Classifier)

Evaluated on the held-out real test set (`200` estimators, `max_depth = 4`, `learning_rate = 0.05`):

| Method | F1 (Fraud) | AUC-PR | AUC-ROC | Precision | Recall |
| :--- | :---: | :---: | :---: | :---: | :---: |
| No Augmentation | `0.4286` | `0.2783` | `0.4486` | `0.8400` | `0.2877` |
| SMOTE | `0.4122` | `0.7582` | `0.9480` | `0.2735` | `0.8356` |
| CTGAN | `0.7917` | `0.7191` | `0.9642` | `0.8028` | `0.7808` |
| TVAE | `0.7600` | `0.7088` | `0.9756` | `0.7403` | `0.7808` |
| **Genny** | **0.8060** | `0.6535` | `0.9683` | **0.8852** | `0.7397` |
| **Genny+Privacy** | **0.8060** | `0.6535` | `0.9683` | **0.8852** | `0.7397` |

