from src.utils.config import get_config
from src.utils.logger import get_logger

# Test config
config = get_config()
print(f"✅ Projet : {config.get('project.name')}")
print(f"✅ Seed : {config.get_random_seed()}")

# Test logger
logger = get_logger(__name__)
logger.info("🎉 Les utilitaires fonctionnent parfaitement !")