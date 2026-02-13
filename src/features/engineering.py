"""
Feature Engineering - Création de features métier pour la détection de fraude

Auteur: BEUGNARE Benjamin
Date: Janvier 2025

Objectif:
Les features PCA sont anonymisées, je crée donc des features métier
interprétables basées sur mes hypothèses sur les comportements frauduleux.

Inspirations:
- Articles sur les patterns de fraude bancaire
- "Feature Engineering for Machine Learning" - Alice Zheng
- Ma propre intuition du domaine
"""

import numpy as np
import pandas as pd
from typing import Tuple, List, Optional
from pathlib import Path
import warnings

from src.utils.config import get_config
from src.utils.logger import get_logger

config = get_config()
logger = get_logger(__name__, "data")
warnings.filterwarnings('ignore')


class FraudFeatureEngineer:
    """
    Classe pour créer des features métier pour la détection de fraude
    
    Stratégies de features:
    1. Temporelles: Heure, jour, patterns cycliques
    2. Comportementales: Vélocité des transactions, rolling stats
    3. Statistiques: Z-scores, percentiles, anomalies
    4. Montant: Patterns de montants suspects
    """
    
    def __init__(self):
        """Initialize le feature engineer"""
        logger.info("🔧 Initialisation du Feature Engineer")
        
        # Récupérer la config des features
        self.temporal_enabled = config.get('features.temporal.enabled', True)
        self.behavioral_enabled = config.get('features.behavioral.enabled', True)
        self.statistical_enabled = config.get('features.statistical.enabled', True)
        
        logger.info(f"   - Features temporelles: {'✅' if self.temporal_enabled else '❌'}")
        logger.info(f"   - Features comportementales: {'✅' if self.behavioral_enabled else '❌'}")
        logger.info(f"   - Features statistiques: {'✅' if self.statistical_enabled else '❌'}")
    
    def create_all_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Crée toutes les features activées
        
        Args:
            df: DataFrame original
            
        Returns:
            DataFrame avec nouvelles features
        """
        logger.info("🚀 Début de la création des features...")
        
        df_enhanced = df.copy()
        initial_features = len(df_enhanced.columns)
        
        # Features temporelles
        if self.temporal_enabled:
            df_enhanced = self.create_temporal_features(df_enhanced)
        
        # Features comportementales
        if self.behavioral_enabled:
            df_enhanced = self.create_behavioral_features(df_enhanced)
        
        # Features statistiques
        if self.statistical_enabled:
            df_enhanced = self.create_statistical_features(df_enhanced)
        
        final_features = len(df_enhanced.columns)
        new_features = final_features - initial_features
        
        logger.info(f"✅ Feature engineering terminé !")
        logger.info(f"   - Features initiales: {initial_features}")
        logger.info(f"   - Features finales: {final_features}")
        logger.info(f"   - Nouvelles features créées: {new_features}")
        
        return df_enhanced
    
    def create_temporal_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Crée des features temporelles
        
        Hypothèse: Les fraudes peuvent avoir des patterns temporels
        (ex: plus de fraudes la nuit, le weekend, etc.)
        """
        logger.info("⏰ Création des features temporelles...")
        
        df = df.copy()
        
        # Convertir Time en heures depuis le début
        if 'Time' in df.columns:
            df['time_hours'] = df['Time'] / 3600
            
            # Heure du jour (0-23)
            # Hypothèse: Les fraudeurs opèrent peut-être plus la nuit
            df['hour_of_day'] = (df['time_hours'] % 24).astype(int)
            
            # Est-ce la nuit ? (22h-6h)
            df['is_night'] = ((df['hour_of_day'] >= 22) | (df['hour_of_day'] <= 6)).astype(int)
            
            # Jour de la période (cycle de 24h)
            df['day_number'] = (df['time_hours'] // 24).astype(int)
            
            # Est-ce le weekend ? (approximation: jour 5-6 de chaque semaine)
            # Je suppose une semaine de 7 jours
            df['day_of_week'] = (df['day_number'] % 7).astype(int)
            df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
            
            # Features cycliques pour capturer la périodicité
            # Utiliser sin/cos pour éviter la discontinuité entre 23h et 0h
            df['hour_sin'] = np.sin(2 * np.pi * df['hour_of_day'] / 24)
            df['hour_cos'] = np.cos(2 * np.pi * df['hour_of_day'] / 24)
            
            logger.info("   ✅ Features temporelles créées: hour_of_day, is_night, is_weekend, etc.")
        
        return df
    
    def create_behavioral_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Crée des features comportementales (rolling statistics)
        
        Hypothèse: Les comportements frauduleux se distinguent par:
        - Vélocité anormale (beaucoup de transactions en peu de temps)
        - Montants inhabituels par rapport à l'historique récent
        """
        logger.info("🏃 Création des features comportementales...")
        
        df = df.copy()
        
        # Trier par temps pour garantir l'ordre chronologique
        if 'Time' in df.columns:
            df = df.sort_values('Time').reset_index(drop=True)
        
        # Windows temporelles (en nombre de transactions)
        # Note: Idéalement, on ferait ça par utilisateur, mais le dataset est anonymisé
        windows = config.get('features.behavioral.windows', [10, 50, 100])
        
        for window in windows:
            # Moyenne glissante du montant
            df[f'amount_rolling_mean_{window}'] = df['Amount'].rolling(
                window=window, min_periods=1
            ).mean()
            
            # Écart-type glissant (volatilité)
            df[f'amount_rolling_std_{window}'] = df['Amount'].rolling(
                window=window, min_periods=1
            ).std().fillna(0)
            
            # Montant max dans la fenêtre
            df[f'amount_rolling_max_{window}'] = df['Amount'].rolling(
                window=window, min_periods=1
            ).max()
            
            # Nombre de transactions dans la fenêtre (vélocité)
            df[f'transaction_count_{window}'] = window
        
        # Écart par rapport à la moyenne récente
        if 'amount_rolling_mean_50' in df.columns:
            df['amount_deviation_from_mean'] = (
                df['Amount'] - df['amount_rolling_mean_50']
            ) / (df['amount_rolling_std_50'] + 1e-5)
        
        # Temps depuis la dernière transaction (simple diff)
        if 'Time' in df.columns:
            df['time_since_last'] = df['Time'].diff().fillna(0)
            
            # Vélocité: inverse du temps (plus c'est court, plus c'est suspect)
            df['transaction_velocity'] = 1 / (df['time_since_last'] + 1)
        
        logger.info(f"   ✅ Features comportementales créées pour {len(windows)} fenêtres")
        
        return df
    
    def create_statistical_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Crée des features statistiques
        
        Hypothèse: Les valeurs extrêmes ou inhabituelles peuvent indiquer des fraudes
        """
        logger.info("📊 Création des features statistiques...")
        
        df = df.copy()
        
        # Z-score du montant (combien d'écarts-types par rapport à la moyenne)
        amount_mean = df['Amount'].mean()
        amount_std = df['Amount'].std()
        df['amount_zscore'] = (df['Amount'] - amount_mean) / (amount_std + 1e-5)
        
        # Percentile du montant
        # Permet de savoir si c'est un montant inhabituel
        df['amount_percentile'] = df['Amount'].rank(pct=True)
        
        # Est-ce un montant "rond" ? (100, 200, 500, etc.)
        # Les fraudeurs pourraient tester avec des montants ronds
        df['is_round_amount'] = (df['Amount'] % 100 == 0).astype(int)
        
        # Montant très petit (< 1€) ou très grand (> 1000€)
        df['is_very_small'] = (df['Amount'] < 1).astype(int)
        df['is_very_large'] = (df['Amount'] > 1000).astype(int)
        
        # Log du montant (pour réduire l'effet des outliers)
        df['amount_log'] = np.log1p(df['Amount'])
        
        # Racine carrée du montant (autre transformation)
        df['amount_sqrt'] = np.sqrt(df['Amount'])
        
        # Carré du montant (amplifier les gros montants)
        df['amount_squared'] = df['Amount'] ** 2
        
        logger.info("   ✅ Features statistiques créées: z-score, percentile, transformations")
        
        return df
    
    def get_feature_names(self, df: pd.DataFrame) -> List[str]:
        """
        Retourne les noms des features créées (hors colonnes originales)
        
        Utile pour la sélection de features plus tard
        """
        original_cols = ['Time', 'Amount'] + [f'V{i}' for i in range(1, 29)] + ['Class']
        created_features = [col for col in df.columns if col not in original_cols]
        
        return created_features
    
    def save_features(self, df: pd.DataFrame, filename: str = "features_enhanced.csv"):
        """Sauvegarde le dataset avec features dans data/processed/"""
        output_dir = Path(config.get('paths.data.processed', 'data/processed'))
        output_dir.mkdir(parents=True, exist_ok=True)
        
        output_path = output_dir / filename
        df.to_csv(output_path, index=False)
        
        logger.info(f"💾 Dataset avec features sauvegardé: {output_path}")
        logger.info(f"   - Lignes: {len(df):,}")
        logger.info(f"   - Colonnes: {len(df.columns)}")


# ============================================================================
# FONCTIONS HELPER
# ============================================================================

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Fonction helper pour créer rapidement toutes les features
    
    Usage:
        from src.features.engineering import engineer_features
        df_enhanced = engineer_features(df)
    """
    engineer = FraudFeatureEngineer()
    return engineer.create_all_features(df)


def get_engineered_dataset() -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """
    Charge le dataset, crée les features, et retourne X, y
    
    Usage:
        from src.features.engineering import get_engineered_dataset
        df, X, y = get_engineered_dataset()
    """
    from src.data.loader import load_fraud_data
    
    logger.info("📊 Chargement et feature engineering du dataset...")
    
    # Charger les données
    df, _, y = load_fraud_data()
    
    # Créer les features
    engineer = FraudFeatureEngineer()
    df_enhanced = engineer.create_all_features(df)
    
    # Séparer X et y
    target_col = 'Class'
    exclude_cols = config.get('data.exclude_columns', [])
    
    feature_cols = [
        col for col in df_enhanced.columns 
        if col != target_col and col not in exclude_cols
    ]
    
    X = df_enhanced[feature_cols]
    
    logger.info(f"✅ Dataset prêt: {X.shape[0]:,} lignes, {X.shape[1]} features")
    
    return df_enhanced, X, y


# ============================================================================
# TESTS
# ============================================================================

if __name__ == "__main__":
    """
    Test du feature engineering
    
    Commande: python -m src.features.engineering
    """
    
    print("\n" + "=" * 70)
    print("TEST DU FEATURE ENGINEERING")
    print("=" * 70 + "\n")
    
    try:
        from src.data.loader import load_fraud_data
        
        # Charger les données
        logger.info("📊 Chargement du dataset...")
        df, X_original, y = load_fraud_data()
        
        print(f"\n📐 Dataset original:")
        print(f"   - Lignes: {len(df):,}")
        print(f"   - Colonnes: {len(df.columns)}")
        print(f"   - Features (X): {X_original.shape[1]}")
        
        # Créer les features
        engineer = FraudFeatureEngineer()
        df_enhanced = engineer.create_all_features(df)
        
        print(f"\n📐 Dataset après feature engineering:")
        print(f"   - Lignes: {len(df_enhanced):,}")
        print(f"   - Colonnes: {len(df_enhanced.columns)}")
        
        # Lister les nouvelles features
        new_features = engineer.get_feature_names(df_enhanced)
        print(f"\n✨ Nouvelles features créées ({len(new_features)}):")
        for i, feat in enumerate(new_features, 1):
            print(f"   {i}. {feat}")
        
        # Aperçu des nouvelles features
        print(f"\n📋 Aperçu des nouvelles features:")
        display_cols = new_features[:10] if len(new_features) > 10 else new_features
        print(df_enhanced[display_cols].head())
        
        # Statistiques sur quelques features
        print(f"\n📊 Statistiques de quelques features:")
        if 'hour_of_day' in df_enhanced.columns:
            print(f"   - Heure du jour: min={df_enhanced['hour_of_day'].min()}, "
                  f"max={df_enhanced['hour_of_day'].max()}")
        if 'is_night' in df_enhanced.columns:
            print(f"   - Transactions de nuit: "
                  f"{(df_enhanced['is_night'] == 1).sum():,} "
                  f"({(df_enhanced['is_night'] == 1).sum() / len(df_enhanced) * 100:.2f}%)")
        if 'is_weekend' in df_enhanced.columns:
            print(f"   - Transactions weekend: "
                  f"{(df_enhanced['is_weekend'] == 1).sum():,} "
                  f"({(df_enhanced['is_weekend'] == 1).sum() / len(df_enhanced) * 100:.2f}%)")
        
        # Sauvegarder
        print(f"\n💾 Sauvegarde du dataset enrichi...")
        engineer.save_features(df_enhanced)
        
        print("\n✅ Test du feature engineering réussi !")
        print("📁 Fichier sauvegardé dans: data/processed/features_enhanced.csv\n")
        
    except Exception as e:
        logger.error(f"❌ Erreur lors du test: {str(e)}")
        raise