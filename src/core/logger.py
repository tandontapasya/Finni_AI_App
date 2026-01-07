
"""
Logger setup for the finni_ai application. Provides a shared logger instance for all modules.
"""
import logging


logger = logging.getLogger("finnie_ai")
if not logger.handlers:
    handler = logging.StreamHandler()
    formatter = logging.Formatter("%(asctime)s — %(levelname)s — %(name)s — %(message)s")
    handler.setFormatter(formatter)
    logger.addHandler(handler)
# Set to DEBUG for verbose logging in all agents
logger.setLevel(logging.DEBUG)
# Ensure logs propagate to root logger (for Streamlit/log_buffer)
logger.propagate = True
