"""
Module de prédiction pour la détection de fraude.

Auteur: BEUGNARE Benjamin
Date: Janvier 2025
"""

import numpy as np
from typing import Dict, Tuple, Any, Optional
from pathlib import Path

from ..utils import load_pickle, load_json
from ..data.preprocessor import TransactionPreprocessor


class FraudPredictor:
    """Prédicteur de fraude bancaire."""
    
    def __init__(
        self,
        model_path: str,
        scaler_path: Optional[str] = None,
        features_path: Optional[str] = None,
        threshold_path: Optional[str] = None
    ):
        """
        Initialise le prédicteur.
        
        Args:
            model_path: Chemin vers le modèle
            scaler_path: Chemin vers le scaler
            features_path: Chemin vers la liste des features
            threshold_path: Chemin vers le seuil optimal
        """
        self.model = load_pickle(model_path)
        
        # Scaler (optionnel)
        self.scaler = None
        if scaler_path and Path(scaler_path).exists():
            self.scaler = load_pickle(scaler_path)
        
        # Liste des features (optionnel)
        self.features_list = None
        if features_path and Path(features_path).exists():
            self.features_list = load_json(features_path)
        
        # Seuil optimal (optionnel)
        self.threshold = 0.5
        if threshold_path and Path(threshold_path).exists():
            threshold_data = load_json(threshold_path)
            self.threshold = threshold_data.get('threshold_profit', 0.5)
        
        # Preprocessor
        self.preprocessor = TransactionPreprocessor(
            scaler=self.scaler,
            features_list=self.features_list
        )
    
    def predict_proba(self, transaction: Dict[str, float]) -> float:
        """
        Prédit la probabilité de fraude pour une transaction.
        
        Args:
            transaction: Dict avec les features de la transaction
            
        Returns:
            Probabilité de fraude (entre 0 et 1)
        """
        # Valider
        self.preprocessor.validate_transaction(transaction)
        
        # Transformer
        features = self.preprocessor.transform(transaction)
        
        # Prédire
        proba = self.model.predict_proba(features)[0, 1]
        
        return float(proba)
    
    def predict(self, transaction: Dict[str, float]) -> Tuple[int, float]:
        """
        Prédit si une transaction est frauduleuse.
        
        Args:
            transaction: Dict avec les features
            
        Returns:
            Tuple (prédiction binaire, probabilité)
            - prediction: 0 (normal) ou 1 (fraude)
            - probability: probabilité de fraude
        """
        # Probabilité
        proba = self.predict_proba(transaction)
        
        # Décision selon le seuil
        prediction = 1 if proba >= self.threshold else 0
        
        return prediction, proba
    
    def predict_batch(
        self,
        transactions: list
    ) -> list:
        """
        Prédit pour un batch de transactions.
        
        Args:
            transactions: Liste de dicts
            
        Returns:
            Liste de tuples (prediction, proba)
        """
        results = []
        
        for transaction in transactions:
            try:
                pred, proba = self.predict(transaction)
                results.append({
                    'prediction': pred,
                    'probability': proba,
                    'is_fraud': pred == 1,
                    'error': None
                })
            except Exception as e:
                results.append({
                    'prediction': None,
                    'probability': None,
                    'is_fraud': None,
                    'error': str(e)
                })
        
        return results
    
    def get_model_info(self) -> Dict[str, Any]:
        """
        Retourne les infos du modèle.
        
        Returns:
            Dict avec les infos
        """
        return {
            'model_type': type(self.model).__name__,
            'threshold': self.threshold,
            'has_scaler': self.scaler is not None,
            'n_features': len(self.features_list) if self.features_list else None
        }