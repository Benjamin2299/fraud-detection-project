# 🏦 Fraud Detection API - Phase 1

**Auteur:** BEUGNARE Benjamin  
**Date:** Janvier 2025

---

## 📁 Structure du Projet

```
fraud-detection-project/
│
├── src/                      # Code source
│   ├── api/                  # API FastAPI
│   │   └── main.py          # Endpoints
│   ├── data/                 # Preprocessing
│   │   └── preprocessing.py
│   ├── models/               # Prédicteur
│   │   └── predictor.py
│   └── utils/                # Utilitaires
│       └── helpers.py
│
├── models/                   # Modèles entraînés
│   ├── xgb_tuned_best.pkl   # Modèle XGBoost
│   ├── scaler.pkl           # Scaler
│   ├── features_used.json   # Features
│   └── business_threshold.json  # Seuil optimal
│
├── config.yaml              # Configuration centrale
├── requirements.txt         # Dépendances
├── test_api.py             # Tests API
└── README.md               # Ce fichier
```

---

## 🚀 Installation

### 1. Prérequis

- Python 3.9+
- pip

### 2. Créer l'environnement virtuel

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# Linux/Mac
python -m venv venv
source venv/bin/activate
```

### 3. Installer les dépendances

```bash
pip install -r requirements.txt
```

---

## 🎯 Utilisation

### 1. Lancer l'API

```bash
# Depuis la racine du projet
cd C:\Users\bwadi\Desktop\essais\fraud-detection-project

# Lancer l'API
python src/api/main.py
```

L'API sera accessible sur : `http://localhost:8000`

### 2. Documentation interactive

Une fois l'API lancée, accéder à :
- **Swagger UI** : http://localhost:8000/docs
- **ReDoc** : http://localhost:8000/redoc

### 3. Tester l'API

Dans un autre terminal :

```bash
python test_api.py
```

---

## 📡 Endpoints API

### `GET /`
Informations générales sur l'API.

### `GET /health`
Vérifier la santé de l'API.

```bash
curl http://localhost:8000/health
```

### `GET /model_info`
Obtenir les informations du modèle.

```bash
curl http://localhost:8000/model_info
```

### `POST /predict`
Prédire si une transaction est frauduleuse.

**Exemple avec curl :**

```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "V1": -1.36, "V2": -0.07, "V3": 2.54, "V4": 1.38,
    "V5": -0.34, "V6": 0.46, "V7": 0.24, "V8": 0.10,
    "V9": 0.36, "V10": 0.09, "V11": -0.55, "V12": -0.62,
    "V13": -0.99, "V14": -0.31, "V15": 1.47, "V16": -0.47,
    "V17": 0.21, "V18": 0.03, "V19": 0.40, "V20": 0.25,
    "V21": -0.02, "V22": 0.28, "V23": -0.11, "V24": 0.07,
    "V25": 0.13, "V26": -0.19, "V27": 0.13, "V28": -0.02,
    "Amount": 149.62,
    "Time": 406
  }'
```

**Réponse :**

```json
{
  "prediction": 0,
  "probability": 0.0234,
  "is_fraud": false,
  "threshold": 0.35
}
```

### `POST /predict_batch`
Prédire pour plusieurs transactions en une fois.

**Exemple Python :**

```python
import requests

transactions = {
    "transactions": [
        {
            "V1": -1.36, "V2": -0.07, "V3": 2.54, "V4": 1.38,
            # ... (toutes les features)
            "Amount": 149.62, "Time": 406
        },
        # ... autres transactions
    ]
}

response = requests.post(
    "http://localhost:8000/predict_batch",
    json=transactions
)

print(response.json())
```

---

## ⚙️ Configuration

Le fichier `config.yaml` centralise toute la configuration :

```yaml
paths:
  best_model: "models/xgb_tuned_best.pkl"
  scaler: "models/scaler.pkl"
  
business:
  cost_fp: 5    # Coût faux positif (€)
  cost_fn: 100  # Coût faux négatif (€)

api:
  host: "0.0.0.0"
  port: 8000
  max_batch_size: 100
```

---

## 🧪 Tests

### Tests manuels

```bash
python test_api.py
```

### Tests automatiques (pytest)

```bash
pytest tests/ -v
```

---

## 📊 Performances

| Métrique | Valeur |
|----------|--------|
| Precision | 92.1% |
| Recall | 87.3% |
| F1-Score | 89.6% |
| AUC-ROC | 0.96 |
| **Profit annuel** | **~125,000€** |

---

## 🔧 Développement

### Lancer en mode dev

```bash
uvicorn src.api.main:app --reload --host 0.0.0.0 --port 8000
```

### Formater le code

```bash
black src/
isort src/
flake8 src/
```

---

## 📝 Utilisation dans un autre projet Python

```python
from src.models.predictor import FraudPredictor

# Charger le prédicteur
predictor = FraudPredictor(
    model_path="models/xgb_tuned_best.pkl",
    scaler_path="models/scaler.pkl",
    features_path="models/features_used.json",
    threshold_path="models/business_threshold.json"
)

# Prédire
transaction = {
    "V1": -1.36, "V2": -0.07, # ...
    "Amount": 149.62, "Time": 406
}

prediction, probability = predictor.predict(transaction)

print(f"Fraude: {prediction == 1}")
print(f"Probabilité: {probability:.2%}")
```

---

## 🚨 Troubleshooting

### L'API ne démarre pas

1. Vérifier que les modèles existent dans `models/`
2. Vérifier que `config.yaml` existe
3. Vérifier les logs dans la console

### Erreur "Model not found"

Les modèles doivent être dans le dossier `models/`. Copier depuis :
```
C:\Users\bwadi\Desktop\essais\fraud-detection-project\models\
```

### Erreur de dépendances

```bash
pip install --upgrade -r requirements.txt
```

---

## 📞 Support

**Auteur:** BEUGNARE Benjamin  
**Email:** benjamin.beugnare@example.com

---

## 📄 License

MIT License - Voir LICENSE
