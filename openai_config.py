"""OpenAI and OpenAI-compatible endpoint configuration helpers."""

import os
from pathlib import Path
from typing import Dict, Optional


def get_api_key(explicit_key: Optional[str] = None) -> Optional[str]:
    """Resolve OpenAI API key from explicit value, environment, or local .env file."""
    if explicit_key and explicit_key.strip():
        return explicit_key.strip()

    env_key = os.getenv("OPENAI_API_KEY", "").strip()
    if env_key:
        return env_key

    dotenv_path = Path(__file__).resolve().parent / ".env"
    if dotenv_path.is_file():
        for raw_line in dotenv_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("OPENAI_API_KEY="):
                value = line.split("=", 1)[1].strip().strip("'\"")
                if value and "your_" not in value:
                    os.environ["OPENAI_API_KEY"] = value
                    return value
            elif line.startswith("sk-"):
                os.environ["OPENAI_API_KEY"] = line
                return line
    return None


def openai_client_options(api_key: str) -> Dict[str, str]:
    """Return OpenAI SDK client options, honoring optional OPENAI_BASE_URL."""
    cleaned_key = api_key.strip()
    options: Dict[str, str] = {"api_key": cleaned_key}
    base_url = os.getenv("OPENAI_BASE_URL", "").strip()
    if base_url:
        options["base_url"] = base_url
    return options
