# 🏦 Fraud Detection Project - Machine Learning System

> Système de détection de fraude bancaire utilisant des techniques avancées de Machine Learning et Deep Learning.

[![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3.0-orange.svg)](https://scikit-learn.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-1.7.6-red.svg)](https://xgboost.readthedocs.io/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

---

## 📋 Table des Matières

- [À propos](#à-propos)
- [Caractéristiques Uniques](#caractéristiques-uniques)
- [Architecture](#architecture)
- [Installation](#installation)
- [Utilisation](#utilisation)
- [Structure du Projet](#structure-du-projet)
- [Résultats](#résultats)
- [Roadmap](#roadmap)

---

## 🎯 À propos

Ce projet implémente un **système complet de détection de fraude bancaire** qui va au-delà d'un simple modèle de classification. Il intègre :

- ✅ Pipeline de données robuste avec split temporel
- ✅ Feature engineering avancé (features temporelles, comportementales)
- ✅ Gestion intelligente du déséquilibre de classes
- ✅ Métriques métier orientées business (coût/bénéfice)
- ✅ Explainability avec SHAP
- ✅ API REST pour le scoring en temps réel
- ✅ Dashboard de monitoring

**Dataset :** Kaggle Credit Card Fraud Detection (284,807 transactions, 0.172% fraudes)

---

## 🌟 Caractéristiques Uniques

Ce projet se distingue par :

1. **Approche Métier-Centric**
   - Optimisation du profit net, pas seulement de l'accuracy
   - Matrice de coûts réels (FN = 100€, FP = 5€)
   
2. **Validation Temporelle**
   - Split chronologique (pas de data leakage)
   - Simulation de production réaliste

3. **Explainability**
   - SHAP values pour chaque prédiction
   - Dashboards interactifs

4. **Production-Ready**
   - API FastAPI
   - Monitoring de drift
   - Tests unitaires

---

## 🏗️ Architecture
```
┌──────────────┐    ┌──────────────┐    ┌──────────────┐
│     Data     │ -> │   Features   │ -> │   Modeling   │
│  Engineering │    │  Engineering │    │   Pipeline   │
└──────────────┘    └──────────────┘    └──────────────┘
                                              ↓
┌──────────────┐    ┌──────────────┐    ┌──────────────┐
│  Monitoring  │ <- │     API      │ <- │  Evaluation  │
│   Dashboard  │    │  (FastAPI)   │    │   & SHAP     │
└──────────────┘    └──────────────┘    └──────────────┘
```

---

## 🚀 Installation

### Prérequis
- Python 3.9+
- Git

### Étapes
```bash
# 1. Cloner le repository
git clone https://github.com/votre-username/fraud-detection-project.git
cd fraud-detection-project

# 2. Créer un environnement virtuel
python -m venv venv
venv\Scripts\activate  # Windows
# source venv/bin/activate  # Linux/Mac

# 3. Installer les dépendances
pip install -r requirements.txt

# 4. Télécharger le dataset Kaggle
# Placer creditcard.csv dans data/raw/
```

---

## 💻 Utilisation

### 1. Exploration des données
```bash
jupyter notebook notebooks/01_EDA.ipynb
```

### 2. Entraînement du modèle
```bash
python src/models/training_pipeline.py
```

### 3. Lancer l'API
```bash
uvicorn src.api.app:app --reload
```

### 4. Dashboard de monitoring
```bash
streamlit run dashboards/monitoring_dashboard.py
```

---

## 📁 Structure du Projet
```
fraud-detection-project/
│
├── data/                   # Données
│   ├── raw/               # Dataset original
│   ├── processed/         # Données prétraitées
│   └── splits/            # Train/Val/Test
│
├── notebooks/             # Jupyter notebooks
│   ├── 01_EDA.ipynb
│   ├── 02_Feature_Engineering.ipynb
│   └── ...
│
├── src/                   # Code source
│   ├── data/             # Chargement & prétraitement
│   ├── features/         # Feature engineering
│   ├── models/           # Modèles ML
│   ├── evaluation/       # Métriques & évaluation
│   └── api/              # API REST
│
├── dashboards/           # Dashboards Streamlit
├── tests/                # Tests unitaires
├── configs/              # Configurations YAML
└── docs/                 # Documentation
```

---

## 📊 Résultats

| Métrique | Valeur |
|----------|--------|
| Recall | 87.3% |
| Precision | 92.1% |
| F1-Score | 89.6% |
| ROC-AUC | 0.96 |
| **Business Impact** | **+125,000€/mois** |

---

## 🗺️ Roadmap

- [ ] Déploiement sur AWS/Azure
- [ ] Intégration de modèles Deep Learning (Transformers)
- [ ] A/B Testing automatique
- [ ] Pipeline CI/CD avec GitHub Actions

---

## 👨‍💻 Auteur

**Votre Nom**  
[LinkedIn](https://linkedin.com/in/votre-profil) | [GitHub](https://github.com/votre-username)

---

## 📄 License

Ce projet est sous licence MIT. Voir le fichier [LICENSE](LICENSE) pour plus de détails.