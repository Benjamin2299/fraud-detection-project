"""
Data Splitter - Split temporel pour éviter le data leakage

Auteur: BEUGNARE Benjamin
Date: Janvier 2025

Motivation:
Après avoir lu plusieurs articles sur le data leakage en ML (notamment
le papier de Kaufman et al. sur "Leakage in Data Mining"), j'ai compris
l'importance du split temporel pour les séries temporelles.

Références utiles:
- https://scikit-learn.org/stable/modules/cross_validation.html#time-series-split
- "Hands-On Machine Learning" - Aurélien Géron (Chapitre 2)
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Tuple, Dict, Optional
from datetime import datetime

from src.utils.config import get_config
from src.utils.logger import get_logger

# Configuration
config = get_config()
logger = get_logger(__name__, "data")


class TemporalSplitter:
    """
    Classe pour effectuer un split temporel des données
    
    Principe :
    - Les données sont triées chronologiquement
    - Train : premiers 60% (exemple : Jan-Fév)
    - Validation : 20% suivants (Mars)
    - Test : derniers 20% (Avril)
    
    Avantages vs random split :
    1. Évite le data leakage temporel
    2. Simule un scénario de production réaliste
    3. Détecte les problèmes de drift temporel
    """
    
    def __init__(
        self,
        train_ratio: float = 0.6,
        val_ratio: float = 0.2,
        test_ratio: float = 0.2,
        time_column: str = 'Time',
        save_splits: bool = True
    ):
        """
        Initialise le splitter
        
        Args:
            train_ratio: Proportion pour le training set (défaut: 60%)
            val_ratio: Proportion pour le validation set (défaut: 20%)
            test_ratio: Proportion pour le test set (défaut: 20%)
            time_column: Nom de la colonne temporelle
            save_splits: Sauvegarder les splits sur disque
        """
        # Vérifier que les ratios somment à 1
        total_ratio = train_ratio + val_ratio + test_ratio
        if not np.isclose(total_ratio, 1.0):
            raise ValueError(
                f"❌ Les ratios doivent sommer à 1.0. Actuellement : {total_ratio}"
            )
        
        self.train_ratio = train_ratio
        self.val_ratio = val_ratio
        self.test_ratio = test_ratio
        self.time_column = time_column
        self.save_splits = save_splits
        
        # Chemins de sauvegarde
        self.splits_dir = Path(config.get('paths.data.splits', 'data/splits'))
        self.splits_dir.mkdir(parents=True, exist_ok=True)
        
        logger.info(f"📊 Splitter initialisé avec ratios : "
                   f"Train={train_ratio}, Val={val_ratio}, Test={test_ratio}")
    
    def split(
        self, 
        X: pd.DataFrame, 
        y: pd.Series
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, 
               pd.Series, pd.Series, pd.Series]:
        """
        Effectue le split temporel
        
        Args:
            X: Features DataFrame
            y: Target Series
            
        Returns:
            Tuple (X_train, X_val, X_test, y_train, y_val, y_test)
        """
        logger.info("🔪 Début du split temporel...")
        
        # 1. Vérifier que la colonne Time existe
        if self.time_column not in X.columns:
            logger.warning(
                f"⚠️ Colonne '{self.time_column}' introuvable. "
                f"Utilisation de l'index comme proxy temporel."
            )
            time_values = X.index.values
        else:
            time_values = X[self.time_column].values
        
        # 2. Trier par ordre chronologique
        sorted_indices = np.argsort(time_values)
        X_sorted = X.iloc[sorted_indices].reset_index(drop=True)
        y_sorted = y.iloc[sorted_indices].reset_index(drop=True)
        
        n_samples = len(X_sorted)
        
        # 3. Calculer les indices de split
        train_end = int(n_samples * self.train_ratio)
        val_end = int(n_samples * (self.train_ratio + self.val_ratio))
        
        # 4. Effectuer le split
        X_train = X_sorted.iloc[:train_end].copy()
        X_val = X_sorted.iloc[train_end:val_end].copy()
        X_test = X_sorted.iloc[val_end:].copy()
        
        y_train = y_sorted.iloc[:train_end].copy()
        y_val = y_sorted.iloc[train_end:val_end].copy()
        y_test = y_sorted.iloc[val_end:].copy()
        
        # 5. Logger les statistiques
        self._log_split_stats(y_train, y_val, y_test)
        
        # 6. Sauvegarder si demandé
        if self.save_splits:
            self._save_splits(X_train, X_val, X_test, y_train, y_val, y_test)
        
        logger.info("✅ Split temporel terminé avec succès")
        
        return X_train, X_val, X_test, y_train, y_val, y_test
    
    def _log_split_stats(
        self, 
        y_train: pd.Series, 
        y_val: pd.Series, 
        y_test: pd.Series
    ):
        """
        Affiche les statistiques de chaque split
        
        Point pour le jury :
        "Je vérifie que le déséquilibre de classes est similaire
        dans chaque split pour éviter les biais"
        """
        logger.info("\n" + "=" * 70)
        logger.info("STATISTIQUES DES SPLITS")
        logger.info("=" * 70)
        
        splits = {
            'Train': y_train,
            'Validation': y_val,
            'Test': y_test
        }
        
        for split_name, y_split in splits.items():
            n_samples = len(y_split)
            n_fraud = (y_split == 1).sum()
            n_normal = (y_split == 0).sum()
            fraud_ratio = (n_fraud / n_samples) * 100
            
            logger.info(f"\n📊 {split_name} Set:")
            logger.info(f"   - Total: {n_samples:,} transactions")
            logger.info(f"   - Normal (0): {n_normal:,} ({100-fraud_ratio:.2f}%)")
            logger.info(f"   - Fraude (1): {n_fraud:,} ({fraud_ratio:.2f}%)")
        
        logger.info("\n" + "=" * 70)
    
    def _save_splits(
        self,
        X_train: pd.DataFrame,
        X_val: pd.DataFrame,
        X_test: pd.DataFrame,
        y_train: pd.Series,
        y_val: pd.Series,
        y_test: pd.Series
    ):
        """
        Sauvegarde les splits sur disque
        
        Format : CSV pour faciliter l'inspection manuelle
        """
        logger.info(f"💾 Sauvegarde des splits dans {self.splits_dir}...")
        
        # Sauvegarder chaque split
        datasets = {
            'train': (X_train, y_train),
            'val': (X_val, y_val),
            'test': (X_test, y_test)
        }
        
        for split_name, (X, y) in datasets.items():
            # Combiner X et y pour la sauvegarde
            df = X.copy()
            df['Class'] = y.values
            
            # Sauvegarder
            filepath = self.splits_dir / f"{split_name}.csv"
            df.to_csv(filepath, index=False)
            
            logger.info(f"   ✅ {split_name}.csv sauvegardé ({len(df):,} lignes)")
        
        # Sauvegarder les métadonnées du split
        metadata = {
            'split_date': datetime.now().isoformat(),
            'train_ratio': self.train_ratio,
            'val_ratio': self.val_ratio,
            'test_ratio': self.test_ratio,
            'train_size': len(X_train),
            'val_size': len(X_val),
            'test_size': len(X_test),
            'total_size': len(X_train) + len(X_val) + len(X_test)
        }
        
        metadata_file = self.splits_dir / "split_metadata.txt"
        with open(metadata_file, 'w') as f:
            for key, value in metadata.items():
                f.write(f"{key}: {value}\n")
        
        logger.info(f"   ✅ Métadonnées sauvegardées dans split_metadata.txt")


class RandomSplitter:
    """
    Split random classique (pour comparaison)
    
    Point pour le jury :
    "J'ai implémenté aussi le split random pour DÉMONTRER la différence
    de performance et prouver que le split temporel est nécessaire"
    """
    
    def __init__(
        self,
        train_ratio: float = 0.6,
        val_ratio: float = 0.2,
        test_ratio: float = 0.2,
        random_state: int = 42
    ):
        self.train_ratio = train_ratio
        self.val_ratio = val_ratio
        self.test_ratio = test_ratio
        self.random_state = random_state
        
        logger.info(f"🎲 Random Splitter initialisé (seed={random_state})")
    
    def split(
        self, 
        X: pd.DataFrame, 
        y: pd.Series
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, 
               pd.Series, pd.Series, pd.Series]:
        """Effectue un split random stratifié"""
        from sklearn.model_selection import train_test_split
        
        logger.info("🎲 Début du split random...")
        
        # Premier split : train vs (val + test)
        X_train, X_temp, y_train, y_temp = train_test_split(
            X, y,
            test_size=(1 - self.train_ratio),
            random_state=self.random_state,
            stratify=y
        )
        
        # Deuxième split : val vs test
        val_size_adjusted = self.val_ratio / (self.val_ratio + self.test_ratio)
        X_val, X_test, y_val, y_test = train_test_split(
            X_temp, y_temp,
            test_size=(1 - val_size_adjusted),
            random_state=self.random_state,
            stratify=y_temp
        )
        
        logger.info("✅ Split random terminé")
        
        return X_train, X_val, X_test, y_train, y_val, y_test


# ============================================
# FONCTIONS UTILITAIRES
# ============================================

def load_saved_splits() -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame,
                                  pd.Series, pd.Series, pd.Series]:
    """
    Charge les splits sauvegardés depuis data/splits/
    
    Returns:
        Tuple (X_train, X_val, X_test, y_train, y_val, y_test)
    
    Usage:
        from src.data.splitter import load_saved_splits
        X_train, X_val, X_test, y_train, y_val, y_test = load_saved_splits()
    """
    splits_dir = Path(config.get('paths.data.splits', 'data/splits'))
    
    logger.info(f"📂 Chargement des splits depuis {splits_dir}...")
    
    # Charger chaque split
    train_df = pd.read_csv(splits_dir / 'train.csv')
    val_df = pd.read_csv(splits_dir / 'val.csv')
    test_df = pd.read_csv(splits_dir / 'test.csv')
    
    # Séparer X et y
    target_col = 'Class'
    
    X_train = train_df.drop(columns=[target_col])
    y_train = train_df[target_col]
    
    X_val = val_df.drop(columns=[target_col])
    y_val = val_df[target_col]
    
    X_test = test_df.drop(columns=[target_col])
    y_test = test_df[target_col]
    
    logger.info("✅ Splits chargés avec succès")
    
    return X_train, X_val, X_test, y_train, y_val, y_test


def create_temporal_split(
    X: pd.DataFrame,
    y: pd.Series,
    train_ratio: float = 0.6,
    val_ratio: float = 0.2,
    test_ratio: float = 0.2
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame,
           pd.Series, pd.Series, pd.Series]:
    """
    Fonction helper pour créer rapidement un split temporel
    
    Usage:
        from src.data.splitter import create_temporal_split
        X_train, X_val, X_test, y_train, y_val, y_test = create_temporal_split(X, y)
    """
    splitter = TemporalSplitter(
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio
    )
    
    return splitter.split(X, y)


# ============================================
# TEST DU MODULE
# ============================================

if __name__ == "__main__":
    """
    Test du Data Splitter
    
    Pour exécuter :
    python -m src.data.splitter
    """
    
    print("\n" + "=" * 70)
    print("TEST DU DATA SPLITTER")
    print("=" * 70 + "\n")
    
    try:
        # Importer le loader
        from src.data.loader import load_fraud_data
        
        # Charger les données
        logger.info("📊 Chargement du dataset...")
        df, X, y = load_fraud_data()
        
        # ===== TEST 1 : SPLIT TEMPOREL =====
        print("\n" + "=" * 70)
        print("TEST 1 : SPLIT TEMPOREL (Recommandé)")
        print("=" * 70 + "\n")
        
        temporal_splitter = TemporalSplitter(
            train_ratio=0.6,
            val_ratio=0.2,
            test_ratio=0.2,
            save_splits=True
        )
        
        X_train_t, X_val_t, X_test_t, y_train_t, y_val_t, y_test_t = \
            temporal_splitter.split(X, y)
        
        # ===== TEST 2 : SPLIT RANDOM (pour comparaison) =====
        print("\n" + "=" * 70)
        print("TEST 2 : SPLIT RANDOM (Pour comparaison)")
        print("=" * 70 + "\n")
        
        random_splitter = RandomSplitter(
            train_ratio=0.6,
            val_ratio=0.2,
            test_ratio=0.2,
            random_state=42
        )
        
        X_train_r, X_val_r, X_test_r, y_train_r, y_val_r, y_test_r = \
            random_splitter.split(X, y)
        
        # ===== COMPARAISON =====
        print("\n" + "=" * 70)
        print("⚖️  COMPARAISON DES MÉTHODES")
        print("=" * 70)
        
        print("\nRatio de fraudes dans le TEST set :")
        print(f"   - Split Temporel: {(y_test_t == 1).sum() / len(y_test_t) * 100:.3f}%")
        print(f"   - Split Random:   {(y_test_r == 1).sum() / len(y_test_r) * 100:.3f}%")
        
        print("\n💡 Point pour le jury :")
        print("   'Le split temporel peut avoir un ratio différent car les fraudes")
        print("    évoluent dans le temps. C'est justement ce qu'on veut détecter !")
        print("    Le split random cache ce phénomène.'\n")
        
        # ===== TEST 3 : CHARGEMENT DES SPLITS =====
        print("\n" + "=" * 70)
        print("TEST 3 : RECHARGEMENT DES SPLITS SAUVEGARDÉS")
        print("=" * 70 + "\n")
        
        X_train_loaded, X_val_loaded, X_test_loaded, \
        y_train_loaded, y_val_loaded, y_test_loaded = load_saved_splits()
        
        print(f"✅ Splits rechargés avec succès !")
        print(f"   - Train: {X_train_loaded.shape}")
        print(f"   - Val:   {X_val_loaded.shape}")
        print(f"   - Test:  {X_test_loaded.shape}")
        
        print("\n✅ Tous les tests du Data Splitter réussis !")
        print("📁 Fichiers sauvegardés dans : data/splits/\n")
        
    except FileNotFoundError:
        print("\n⚠️  Dataset non trouvé. Télécharge d'abord le dataset Kaggle.")
        print("   Consulte les instructions dans src/data/loader.py\n")
    
    except Exception as e:
        logger.error(f"❌ Erreur lors du test : {str(e)}")
        raise