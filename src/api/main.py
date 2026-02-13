"""
API FastAPI pour la détection de fraude bancaire.

Auteur: BEUGNARE Benjamin
Date: Janvier 2025
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator, ConfigDict
from typing import List, Optional, Any
import sys
import logging
from pathlib import Path

# Racine du projet
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.models.predictor import FraudPredictor

# ============================================================================
# CONFIGURATION — AUTONOME, ZÉRO DÉPENDANCE EXTERNE
# ============================================================================

PROJECT_ROOT   = Path(__file__).parent.parent.parent
MODEL_PATH     = PROJECT_ROOT / "models" / "xgb_tuned_best.pkl"
SCALER_PATH    = PROJECT_ROOT / "models" / "scaler.pkl"
FEATURES_PATH  = PROJECT_ROOT / "models" / "features_used.json"
THRESHOLD_PATH = PROJECT_ROOT / "models" / "business_threshold.json"

# Logger
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger("fraud_api")

# ============================================================================
# INITIALISATION APP
# ============================================================================

app = FastAPI(
    title="Fraud Detection API",
    description="API de détection de fraude bancaire — BEUGNARE Benjamin",
    version="1.0.0"
)

# Charger le prédicteur
predictor = None
try:
    predictor = FraudPredictor(
        model_path=str(MODEL_PATH),
        scaler_path=str(SCALER_PATH)       if SCALER_PATH.exists()    else None,
        features_path=str(FEATURES_PATH)   if FEATURES_PATH.exists()  else None,
        threshold_path=str(THRESHOLD_PATH) if THRESHOLD_PATH.exists() else None
    )
    logger.info("✅ Modèle chargé avec succès")
except Exception as e:
    logger.warning(f"⚠️  Modèle non chargé (exécuter notebook 04 d'abord) : {e}")
    predictor = None

# ============================================================================
# MODÈLES PYDANTIC V2 — SANS WARNINGS
# ============================================================================

class Transaction(BaseModel):
    """Transaction bancaire."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "V1": -1.3598, "V2": -0.0727, "V3": 2.5363,  "V4": 1.3781,
                "V5": -0.3383, "V6": 0.4623,  "V7": 0.2395,  "V8": 0.0986,
                "V9": 0.3637,  "V10": 0.0907, "V11": -0.5515, "V12": -0.6178,
                "V13": -0.9913,"V14": -0.3111,"V15": 1.4681,  "V16": -0.4704,
                "V17": 0.2079, "V18": 0.0257, "V19": 0.4039,  "V20": 0.2514,
                "V21": -0.0183,"V22": 0.2778, "V23": -0.1104, "V24": 0.0669,
                "V25": 0.1285, "V26": -0.1891,"V27": 0.1335,  "V28": -0.0210,
                "Amount": 149.62, "Time": 406
            }
        }
    )

    V1: float;  V2: float;  V3: float;  V4: float
    V5: float;  V6: float;  V7: float;  V8: float
    V9: float;  V10: float; V11: float; V12: float
    V13: float; V14: float; V15: float; V16: float
    V17: float; V18: float; V19: float; V20: float
    V21: float; V22: float; V23: float; V24: float
    V25: float; V26: float; V27: float; V28: float

    Amount: float = Field(..., ge=0, description="Montant de la transaction (euros)")
    Time: Optional[float] = Field(default=0.0, ge=0, description="Secondes depuis 1ere transaction")


class PredictionResponse(BaseModel):
    """Réponse de prédiction."""
    prediction:  int   = Field(..., description="0 = Normal, 1 = Fraude")
    probability: float = Field(..., description="Probabilité de fraude [0-1]")
    is_fraud:    bool  = Field(..., description="True si fraude détectée")
    threshold:   float = Field(..., description="Seuil de décision utilisé")


class BatchPredictionRequest(BaseModel):
    """Batch de transactions."""
    transactions: List[Transaction] = Field(..., max_length=100)

    @field_validator('transactions')
    @classmethod
    def check_batch_size(cls, v: List[Any]) -> List[Any]:
        if len(v) > 100:
            raise ValueError('Maximum 100 transactions par batch')
        return v


# ============================================================================
# ENDPOINTS
# ============================================================================

@app.get("/")
async def root():
    """Informations sur l'API."""
    return {
        "message" : "API Detection de Fraude Bancaire",
        "author"  : "BEUGNARE Benjamin",
        "version" : "1.0.0",
        "model"   : type(predictor.model).__name__ if predictor else "Non charge",
        "endpoints": {
            "GET  /health"        : "Sante de l'API",
            "GET  /model_info"    : "Infos du modele",
            "POST /predict"       : "Prediction single transaction",
            "POST /predict_batch" : "Prediction batch (max 100)",
            "GET  /docs"          : "Documentation Swagger"
        }
    }


@app.get("/health")
async def health():
    """Health check."""
    if predictor is None:
        return {
            "status"      : "degraded",
            "model_loaded": False,
            "message"     : "Modele non charge — executer notebook 04 d'abord"
        }
    return {
        "status"      : "healthy",
        "model_loaded": True,
        "model_type"  : type(predictor.model).__name__
    }


@app.get("/model_info")
async def model_info():
    """Informations sur le modele."""
    if predictor is None:
        raise HTTPException(status_code=503, detail="Modele non charge")
    return predictor.get_model_info()


@app.post("/predict", response_model=PredictionResponse)
async def predict(transaction: Transaction):
    """Predit si une transaction est frauduleuse."""
    if predictor is None:
        raise HTTPException(
            status_code=503,
            detail="Modele non charge — executer notebook 04 d'abord"
        )
    try:
        prediction, probability = predictor.predict(transaction.model_dump())
        return PredictionResponse(
            prediction=prediction,
            probability=probability,
            is_fraud=(prediction == 1),
            threshold=predictor.threshold
        )
    except Exception as e:
        logger.error(f"Erreur prediction : {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/predict_batch")
async def predict_batch(request: BatchPredictionRequest):
    """Predit pour un batch de transactions."""
    if predictor is None:
        raise HTTPException(
            status_code=503,
            detail="Modele non charge — executer notebook 04 d'abord"
        )
    try:
        transactions_dicts = [t.model_dump() for t in request.transactions]
        results = predictor.predict_batch(transactions_dicts)
        for r in results:
            if r['error'] is None:
                r['threshold'] = predictor.threshold
        return {
            "n_transactions"   : len(results),
            "n_frauds_detected": sum(1 for r in results if r.get('is_fraud')),
            "results"          : results
        }
    except Exception as e:
        logger.error(f"Erreur batch : {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ============================================================================
# MAIN
# ============================================================================

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8001)
