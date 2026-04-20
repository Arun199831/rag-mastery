import logging
import os
from datetime import datetime

os.makedirs("logs", exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(filename)s | %(message)s",
    handlers=[
        logging.FileHandler(f"logs/rag.log"),
        logging.StreamHandler()
    ]
)

logger = logging.getLogger(__name__)