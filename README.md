<div align="center">

# ⚡ Energy Fraud Detection — Imbalanced Utility ML Pipeline (STEG Tunisia)

[![Python](https://img.shields.io/badge/Python-ML%20Pipeline-3776AB?style=for-the-badge&logo=python&logoColor=white)](main.py)
[![Models](https://img.shields.io/badge/Gradient%20Boosting-LightGBM%20%7C%20XGBoost%20%7C%20CatBoost-0F766E?style=for-the-badge)](training.py)
[![Streamlit](https://img.shields.io/badge/Dashboard-Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](app.py)

**End-to-end Machine Learning system for automated electricity theft and meter anomaly detection on imbalanced STEG Tunisia utility data (`~5.58%` fraud rate), featuring 30+ engineered domain features, stratified cross-validation, and an interactive Streamlit risk-scoring dashboard.**

</div>

### Executive Summary & Cross-Validation Results (English)

- **Problem & Imbalance Handling:** Addresses extreme class skew (`94.42%` normal vs `5.58%` fraud) using cost-sensitive class weighting (`scale_pos_weight` / `Balanced`), resampling experiments (`imbalance.py`), and **PR-AUC** model selection.
- **Modular Pipeline:** Clean separation across `config.py`, `preprocessing.py` (647 lines, 30+ consumption/temporal/billing features), `training.py`, `evaluation.py`, and `visualizations.py`, plus Streamlit inference (`app.py`).
- **5-Fold Cross-Validation Benchmarks (`rapport_projet.md`):**
  - **LightGBM (Selected):** `0.8548 ± 0.0031` ROC-AUC · `0.3145 ± 0.0115` PR-AUC · `0.3256 ± 0.0087` F1
  - **XGBoost:** `0.8512 ± 0.0034` ROC-AUC · `0.3089 ± 0.0121` PR-AUC · `0.3178 ± 0.0098` F1
  - **CatBoost:** `0.8489 ± 0.0042` ROC-AUC · `0.3012 ± 0.0134` PR-AUC · `0.3134 ± 0.0112` F1

*Original French documentation follows below.*

---

# ⚡ Détection de Fraude Énergétique (STEG Tunisie)

Système d'Intelligence Artificielle pour la détection automatisée des anomalies et fraudes de consommation électrique basé sur les algorithmes de Machine Learning (CatBoost, Random Forest, XGBoost).

## 🚀 Fonctionnalités
- Pipeline de Prétraitement et Feature Engineering (30+ variables)
- Gestion du déséquilibre de classes
- Évaluation et métriques complètes
- Interface Web interactive Streamlit
- Rapports techniques complets et présentations
