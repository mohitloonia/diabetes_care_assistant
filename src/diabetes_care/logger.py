"""Project-wide logger: use this instead of print().

Usage:
    from diabetes_care.logger import logging
    logging.info("Model trained")

Each run writes to a new file in logs/, named by date and time,
and also shows the message in the terminal.
"""

import logging
from datetime import datetime

from diabetes_care.config import LOGS_DIR

LOGS_DIR.mkdir(parents=True, exist_ok=True)

LOG_FILE = LOGS_DIR / f"{datetime.now():%Y_%m_%d_%H_%M_%S}.log"

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s %(module)s:%(lineno)d - %(message)s",
    handlers=[
        logging.FileHandler(LOG_FILE, encoding="utf-8"),  # save to file
        logging.StreamHandler(),  # show in terminal
    ],
)

# Libraries that log every web request or load step at INFO: keep only their warnings.
for noisy in ("httpx", "httpx2", "huggingface_hub", "sentence_transformers", "faiss.loader"):
    logging.getLogger(noisy).setLevel(logging.WARNING)
