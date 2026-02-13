"""
Module de preprocessing pour les transactions.

Auteur: BEUGNARE Benjamin
Date: Janvier 2025
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional
from sklearn.preprocessing import StandardScaler


class TransactionPreprocessor:
    """Preprocessor pour les transactions bancaires."""
    
    def __init__(
        self,
        scaler: Optional[StandardScaler] = None,
        features_list: Optional[List[str]] = None
    ):
        """
        Initialise le preprocessor.
        
        Args:
            scaler: Scaler pré-entraîné (optionnel)
            features_list: Liste des features attendues
        """
        self.scaler = scaler
        self.features_list = features_list
    
    def create_features(self, transaction: Dict[str, float]) -> pd.DataFrame:
        """
        Crée les features pour une transaction.
        
        Args:
            transaction: Dict avec les features de base
            
        Returns:
            DataFrame avec toutes les features
        """
        # Créer un DataFrame
        df = pd.DataFrame([transaction])
        
        # Features temporelles (si Time existe)
        if 'Time' in df.columns:
            df['Time_Hours'] = (df['Time'] / 3600) % 24
            df['hour_of_day'] = df['Time_Hours']
            df['is_night'] = ((df['Time_Hours'] >= 23) | (df['Time_Hours'] <= 6)).astype(int)
            df['is_weekend'] = ((df['Time'] / 86400) % 7 >= 5).astype(int)
        
        # Features sur Amount (si existe)
        if 'Amount' in df.columns:
            df['Amount_log'] = np.log1p(df['Amount'])
            df['is_round_amount'] = (df['Amount'] % 100 == 0).astype(int)
            df['is_small_amount'] = (df['Amount'] < 10).astype(int)
            df['is_large_amount'] = (df['Amount'] > 500).astype(int)
        
        # Garder seulement les features attendues si liste fournie
        if self.features_list:
            # S'assurer que toutes les features existent
            for feat in self.features_list:
                if feat not in df.columns:
                    df[feat] = 0.0
            
            df = df[self.features_list]
        
        return df
    
    def transform(self, transaction: Dict[str, float]) -> np.ndarray:
        """
        Transforme une transaction en features scaled.
        
        Args:
            transaction: Dict avec les features
            
        Returns:
            Array numpy des features transformées
        """
        # Créer les features
        df = self.create_features(transaction)
        
        # Scaler si disponible
        if self.scaler is not None:
            features_scaled = self.scaler.transform(df.values)
        else:
            features_scaled = df.values
        
        return features_scaled
    
    def validate_transaction(self, transaction: Dict[str, float]) -> bool:
        """
        Valide qu'une transaction a les champs requis.
        
        Args:
            transaction: Transaction à valider
            
        Returns:
            True si valide
            
        Raises:
            ValueError si invalide
        """
        # Champs minimaux requis
        if not isinstance(transaction, dict):
            raise ValueError("Transaction must be a dictionary")
        
        if len(transaction) == 0:
            raise ValueError("Transaction cannot be empty")
        
        # Vérifier que les valeurs sont numériques
        for key, value in transaction.items():
            if not isinstance(value, (int, float, np.number)):
                raise ValueError(f"Feature {key} must be numeric, got {type(value)}")
        
        return True