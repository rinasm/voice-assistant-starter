"""Configuration loader for voice assistant."""

import os
import yaml
from pathlib import Path

ROOT_DIR = Path(__file__).parent.parent
DEFAULT_CONFIG = ROOT_DIR / "config" / "default.yaml"
ENV_FILE = ROOT_DIR / ".env"


def _load_dotenv():
    """Load .env file into os.environ."""
    if ENV_FILE.exists():
        with open(ENV_FILE) as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    key, _, value = line.partition("=")
                    os.environ.setdefault(key.strip(), value.strip())


def load_config(config_path: str = None) -> dict:
    """Load config from YAML file, with env var overrides."""
    _load_dotenv()
    
    path = Path(config_path) if config_path else DEFAULT_CONFIG
    
    with open(path) as f:
        config = yaml.safe_load(f)
    
    # Environment variable overrides
    if api_key := os.environ.get("ANTHROPIC_API_KEY"):
        config.setdefault("brain", {})["api_key"] = api_key
    
    if device := os.environ.get("VOICE_ASSISTANT_DEVICE"):
        config["device"] = device
    
    return config
