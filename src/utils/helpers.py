"""
Utilitaires généraux pour le projet de détection de fraude.

Auteur: BEUGNARE Benjamin
Date: Janvier 2025
"""

import yaml
import json
import pickle
from pathlib import Path
from typing import Dict, Any, Optional
import logging


def load_config(config_path: str = "config.yaml") -> Dict[str, Any]:
    """
    Charge la configuration depuis le fichier YAML.
    
    Args:
        config_path: Chemin vers le fichier de config
        
    Returns:
        Dictionnaire de configuration
    """
    config_file = Path(config_path)
    
    if not config_file.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    
    with open(config_file, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    return config


def load_pickle(filepath: str) -> Any:
    """
    Charge un objet depuis un fichier pickle.
    
    Args:
        filepath: Chemin vers le fichier pickle
        
    Returns:
        Objet désérialisé
    """
    filepath = Path(filepath)
    
    if not filepath.exists():
        raise FileNotFoundError(f"Pickle file not found: {filepath}")
    
    with open(filepath, 'rb') as f:
        obj = pickle.load(f)
    
    return obj


def save_pickle(obj: Any, filepath: str) -> None:
    """
    Sauvegarde un objet dans un fichier pickle.
    
    Args:
        obj: Objet à sauvegarder
        filepath: Chemin de destination
    """
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)
    
    with open(filepath, 'wb') as f:
        pickle.dump(obj, f)


def load_json(filepath: str) -> Dict[str, Any]:
    """
    Charge un fichier JSON.
    
    Args:
        filepath: Chemin vers le fichier JSON
        
    Returns:
        Dictionnaire depuis JSON
    """
    filepath = Path(filepath)
    
    if not filepath.exists():
        raise FileNotFoundError(f"JSON file not found: {filepath}")
    
    with open(filepath, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    return data


def save_json(data: Dict[str, Any], filepath: str) -> None:
    """
    Sauvegarde un dictionnaire en JSON.
    
    Args:
        data: Données à sauvegarder
        filepath: Chemin de destination
    """
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)
    
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=4)


def setup_logging(
    log_level: str = "INFO",
    log_file: Optional[str] = None
) -> logging.Logger:
    """
    Configure le logging pour l'application.
    
    Args:
        log_level: Niveau de log (DEBUG, INFO, WARNING, ERROR)
        log_file: Fichier de log optionnel
        
    Returns:
        Logger configuré
    """
    logger = logging.getLogger("fraud_detection")
    logger.setLevel(getattr(logging, log_level.upper()))
    
    # Format
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    
    # File handler (optionnel)
    if log_file:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        
        file_handler = logging.FileHandler(log_file)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    
    return logger


def validate_features(
    features: Dict[str, float],
    expected_features: list
) -> bool:
    """
    Valide que toutes les features attendues sont présentes.
    
    Args:
        features: Dictionnaire de features
        expected_features: Liste des features attendues
        
    Returns:
        True si valide, False sinon
    """
    features_set = set(features.keys())
    expected_set = set(expected_features)
    
    if not expected_set.issubset(features_set):
        missing = expected_set - features_set
        raise ValueError(f"Missing features: {missing}")
    
    return True