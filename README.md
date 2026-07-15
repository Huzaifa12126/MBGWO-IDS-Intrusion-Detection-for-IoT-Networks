# MBGWO-IDS — Intrusion Detection for IoT Networks

A complete machine learning pipeline for detecting network intrusions in IoT traffic, using a **Modified Binary Grey Wolf Optimizer (MBGWO)** for feature selection followed by SVM and Random Forest classification. Built on the **NF-ToN-IoT-v2** NetFlow dataset.

> Academic project — ITC411 Cyber Security, Bahria University, Semester 7

## Overview

IoT network flow data is high-dimensional and full of redundant or irrelevant features, which slows down classifiers and can hurt accuracy. This project tackles that with a modified version of the Binary Grey Wolf Optimizer: instead of the standard sigmoid transfer function, it uses a **V-shaped function based on `|tanh(x)|`** to decide bit flips in the wolves' binary position vectors. This produces more decisive exploration in early iterations and reduces premature convergence compared to standard BGWO.

The selected feature subset is then used to train and compare two classifiers — an SVM with an RBF kernel and a 100-tree Random Forest — evaluated on accuracy, precision, recall, and F1-score.

## Key Results

| Model | Accuracy | Precision | Recall | F1-Score |
|---|---|---|---|---|
| SVM (RBF) | 0.9885 | 0.9869 | 0.9885 | 0.9862 |
| Random Forest | 0.9942 | 0.9939 | 0.9942 | 0.9939 |

Random Forest edges out the SVM on every metric while also being cheaper at inference time — relevant for resource-constrained IoT gateway deployments.

## How MBGWO Works

Each wolf in the pack is a binary vector the length of the feature set (1 = feature selected, 0 = excluded). Fitness combines the error rate of a fast KNN proxy classifier with a small penalty for selecting too many features:

```
Fitness = Error Rate + α × (Selected Features / Total Features)
```

Standard BGWO uses a sigmoid transfer function, which assigns bits near the decision boundary a ~50% flip probability — this tends to produce slow, incremental exploration. MBGWO instead uses:

```
T(x) = |tanh(x)|
```

This gives low flip probability near `x = 0` and high flip probability further out, producing sharper, more decisive bit transitions and faster early-stage convergence.

## Project Structure

```
.
├── mbgwo_ids.ipynb   # Full pipeline: EDA → preprocessing → MBGWO → SVM/RF → evaluation
├── gui.py            # Streamlit dashboard for running the pipeline interactively
├── report.pdf        # Assignment writeup (methodology, results, discussion)
└── data/              # (not included — see Dataset section)
```

## Dataset

This project uses **[NF-ToN-IoT-v2](https://staff.itee.uq.edu.au/marius/NIDS/NF-ToN-IoT-v2/)**, a NetFlow-based reformulation of the ToN-IoT dataset (Moustafa, 2021; Sarhan et al., 2022). The full dataset has ~16.9M labeled flow records; this project samples 150,000 rows with a fixed random seed for reproducibility.

The dataset is **not included in this repo** due to size. Download it and place it at:

```
data/NF-ToN-IoT-V2.parquet
```

(CSV also supported — the notebook and GUI both fall back to `.csv` if `.parquet` isn't found.)

## Getting Started

### Requirements

```bash
pip install numpy pandas scikit-learn matplotlib seaborn streamlit pyarrow
```

### Run the notebook

```bash
jupyter notebook mbgwo_ids.ipynb
```

### Run the interactive dashboard

```bash
streamlit run gui.py
```

The dashboard lets you configure the dataset path, sample size, and MBGWO hyperparameters (wolves, iterations, α) from the sidebar, then explore results across four tabs: **Data Overview**, **Feature Selection**, **Classification**, and **Comparison**.

## Pipeline Summary

1. **Preprocessing** — sample 150k rows, drop identifier columns (IPs, ports) and the multiclass `Attack` column, Min-Max scale features to `[0, 1]`, stratified 80/20 train/test split.
2. **Feature Selection** — MBGWO (10 wolves, 15 iterations) searches for the feature subset minimizing a KNN-based fitness function.
3. **Classification** — SVM (RBF, C=1.0) and Random Forest (100 trees) are trained on the selected features.
4. **Evaluation** — accuracy, precision, recall, F1 (weighted average), plus confusion matrices and Random Forest feature importances.

## Limitations & Future Work

- Evaluated on a static sample, not live traffic — no handling of concept drift.
- Small MBGWO pack size/iteration count for tractability; a larger search budget or a stronger fitness function (e.g., using SVM/RF directly instead of KNN) could improve selected features.
- Binary classification only; a multiclass formulation (DoS, scanning, ransomware, etc.) would be more operationally useful.

## References

- Mirjalili, S., Mirjalili, S. M., & Lewis, A. (2014). Grey Wolf Optimizer. *Advances in Engineering Software*, 69, 46-61.
- Moustafa, N. (2021). A new distributed architecture for evaluating AI-based security systems at the edge: Network TON_IoT datasets. *IEEE Network*, 35(1), 6-12.
- Sarhan, M., Layeghy, S., Moustafa, N., & Portmann, M. (2022). NetFlow datasets for machine learning-based intrusion detection systems. *Big Data Technologies and Applications*, 117-135.
- Emary, E., Zawbaa, H. M., & Hassanien, A. E. (2016). Binary grey wolf optimization approaches for feature selection. *Neurocomputing*, 172, 371-381.

## Authors

- Muhammad Usman Shamsi (02-235231-047)
- Huzaifa Nadeem (02-235231-032)

Semester 7, Bahria University — Submitted to Engr. Darakhshan Syed

## License

Add a license of your choice (e.g., MIT) if you'd like others to reuse this code.
