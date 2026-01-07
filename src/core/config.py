
"""
Configuration loader for finni_ai. Loads config.yaml and environment variables for secrets and settings.
"""
import os
import logging
from dotenv import load_dotenv
import yaml

load_dotenv()

logger = logging.getLogger(__name__)

BASE_DIR = os.path.abspath(os.getcwd())


def _mask_key(k: str) -> str:
    if not k:
        return "<missing>"
    if len(k) <= 8:
        return k[0:2] + "*" * (len(k) - 2)
    return k[0:4] + "*" * (len(k) - 8) + k[-4:]


def load_config():
    """Load configuration from config.yaml then override with environment vars.

    Sensitive values (API keys) are read from environment variables by default.
    """
    cfg_path = os.path.join(BASE_DIR, "config.yaml")
    cfg = {}
    if os.path.exists(cfg_path):
        with open(cfg_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}

    cfg.setdefault("llm", {})
    # Prefer environment variable for API key; fall back to config file if provided
    cfg["llm"]["openai_api_key"] = os.getenv("OPENAI_API_KEY") or cfg["llm"].get("openai_api_key")

    if not cfg["llm"].get("openai_api_key"):
        logger.warning("OPENAI_API_KEY not set. LLM calls will fail without a valid API key.")
    else:
        logger.info("OPENAI_API_KEY loaded (masked): %s", _mask_key(cfg["llm"]["openai_api_key"]))

    # Toggle whether to route LLM calls through LangGraph (can be overridden via env var)
    env_use_lg = os.getenv("USE_LANGGRAPH")
    if env_use_lg is not None:
        cfg["llm"]["use_langgraph"] = str(env_use_lg).lower() in ("1", "true", "yes")
    else:
        cfg["llm"]["use_langgraph"] = bool(cfg["llm"].get("use_langgraph", False))
    cfg.setdefault("rag", {})
    cfg["rag"]["vector_db_path"] = os.getenv("VECTOR_DB_PATH") or cfg["rag"].get("vector_db_path", "data/faiss_index")

    # Other optional API keys (example: Alpha Vantage) — read from env if present
    cfg.setdefault("alpha_vantage", {})
    cfg["alpha_vantage"]["api_key"] = os.getenv("ALPHA_VANTAGE_API_KEY") or cfg["alpha_vantage"].get("api_key")
    if cfg["alpha_vantage"].get("api_key"):
        logger.info("Alpha Vantage API key loaded (masked): %s", _mask_key(cfg["alpha_vantage"]["api_key"]))

    return cfg


CONFIG = load_config()
