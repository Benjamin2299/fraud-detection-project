"""
Logger Personnalisé - Système de logging avancé pour le projet
"""

import logging
import sys
from pathlib import Path
from datetime import datetime
from typing import Optional

from src.utils.config import get_config


class CustomLogger:
    """
    Logger personnalisé avec rotation de fichiers et formatage coloré
    
    Pourquoi un logger custom ?
    - Trace toutes les opérations (essentiel en production)
    - Facilite le debugging
    - Permet l'audit des décisions du modèle
    """
    
    def __init__(
        self, 
        name: str,
        log_file: Optional[str] = None,
        level: str = "INFO"
    ):
        """
        Initialise le logger
        
        Args:
            name: Nom du logger (généralement __name__ du module)
            log_file: Chemin vers le fichier de log (optionnel)
            level: Niveau de log (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        """
        self.logger = logging.getLogger(name)
        self.logger.setLevel(getattr(logging, level.upper()))
        
        # Éviter les duplications de handlers
        if not self.logger.handlers:
            self._setup_handlers(log_file)
    
    def _setup_handlers(self, log_file: Optional[str]):
        """Configure les handlers (console + fichier)"""
        
        # Format des messages
        formatter = logging.Formatter(
            '%(asctime)s | %(name)s | %(levelname)s | %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )
        
        # Handler console (avec couleurs)
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setFormatter(formatter)
        self.logger.addHandler(console_handler)
        
        # Handler fichier (si spécifié)
        if log_file:
            log_path = Path(log_file)
            log_path.parent.mkdir(parents=True, exist_ok=True)
            
            file_handler = logging.FileHandler(log_file, encoding='utf-8')
            file_handler.setFormatter(formatter)
            self.logger.addHandler(file_handler)
    
    def debug(self, message: str):
        """Log niveau DEBUG"""
        self.logger.debug(message)
    
    def info(self, message: str):
        """Log niveau INFO"""
        self.logger.info(message)
    
    def warning(self, message: str):
        """Log niveau WARNING"""
        self.logger.warning(message)
    
    def error(self, message: str):
        """Log niveau ERROR"""
        self.logger.error(message)
    
    def critical(self, message: str):
        """Log niveau CRITICAL"""
        self.logger.critical(message)


def get_logger(
    name: str,
    log_type: str = "main"
) -> CustomLogger:
    """
    Factory function pour créer des loggers
    
    Args:
        name: Nom du module (__name__)
        log_type: Type de log (main, data, model, api)
        
    Returns:
        Instance de CustomLogger
        
    Usage:
        from src.utils.logger import get_logger
        logger = get_logger(__name__, "data")
        logger.info("Dataset chargé avec succès")
    """
    config = get_config()
    
    # Récupérer le chemin du fichier de log
    log_file = config.get(f'logging.files.{log_type}', 'logs/main.log')
    level = config.get('logging.level', 'INFO')
    
    return CustomLogger(name=name, log_file=log_file, level=level)


# Exemple d'utilisation
if __name__ == "__main__":
    logger = get_logger(__name__, "main")
    
    print("=" * 60)
    print("TEST DU LOGGER")
    print("=" * 60)
    
    logger.debug("Ceci est un message DEBUG")
    logger.info("✅ Ceci est un message INFO")
    logger.warning("⚠️ Ceci est un WARNING")
    logger.error("❌ Ceci est une ERROR")
    
    print("\n✅ Les logs sont aussi sauvegardés dans logs/main.log")