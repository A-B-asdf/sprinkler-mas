"""
Sprinkler MAS configuration manager.
Supports multiple providers and easy switching.
"""
import json
import os
from pathlib import Path

CONFIG_PATH = os.environ.get("CONFIG_PATH", "/data/config.json")

DEFAULT_CONFIG = {
    "active_provider": "gonkagate",
    "providers": [
        {
            "name": "gonkagate",
            "base_url": "https://api.gonkagate.com/v1",
            "api_key": os.environ.get("GONKAGATE_API_KEY", "gp-CbUj18rz0pVpemsZnQh3rJ3H8AwWfAMu"),
            "model": "moonshotai/Kimi-K2.6",
            "max_tokens": 4000
        },
        {
            "name": "gonka-qwen",
            "base_url": "https://proxy.gonka.gg/v1",
            "api_key": os.environ.get("GONKA_API_KEY", ""),
            "model": "Qwen/Qwen3-235B-A22B-Instruct-2507-FP8",
            "max_tokens": 8000
        },
        {
            "name": "gonka-kimi",
            "base_url": "https://proxy.gonka.gg/v1",
            "api_key": os.environ.get("GONKA_API_KEY", ""),
            "model": "moonshotai/Kimi-K2.6",
            "max_tokens": 3072
        },
        {
            "name": "openrouter",
            "base_url": "https://openrouter.ai/api/v1",
            "api_key": os.environ.get("OPENROUTER_API_KEY", ""),
            "model": "deepseek/deepseek-chat-v3-0324:free",
            "max_tokens": 8000
        },
        {
            "name": "anthropic",
            "base_url": "https://api.anthropic.com/v1",
            "api_key": os.environ.get("ANTHROPIC_API_KEY", ""),
            "model": "claude-sonnet-4-6",
            "max_tokens": 8000
        }
    ]
}


def load_config() -> dict:
    path = Path(CONFIG_PATH)
    if path.exists():
        try:
            with open(path) as f:
                cfg = json.load(f)
            # Merge env vars into providers
            for p in cfg.get("providers", []):
                _inject_env_keys(p)
            return cfg
        except Exception:
            pass
    # Create default config
    cfg = dict(DEFAULT_CONFIG)
    save_config(cfg)
    return cfg


def save_config(cfg: dict):
    path = Path(CONFIG_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Don't save env-injected keys
    with open(path, "w") as f:
        json.dump(cfg, f, indent=2)


def _inject_env_keys(provider: dict):
    """Inject API keys from environment if not set in config."""
    name = provider.get("name", "")
    if not provider.get("api_key"):
        if name in ("gonkagate",):
            provider["api_key"] = os.environ.get("GONKAGATE_API_KEY", "gp-CbUj18rz0pVpemsZnQh3rJ3H8AwWfAMu")
        elif "gonka" in name:
            provider["api_key"] = os.environ.get("GONKA_API_KEY", "")
        elif "openrouter" in name:
            provider["api_key"] = os.environ.get("OPENROUTER_API_KEY", "")
        elif "anthropic" in name:
            provider["api_key"] = os.environ.get("ANTHROPIC_API_KEY", "")
        elif "openai" in name:
            provider["api_key"] = os.environ.get("OPENAI_API_KEY", "")


def get_provider_config(cfg: dict) -> dict:
    """Get active provider config."""
    active = cfg.get("active_provider", "")
    for p in cfg.get("providers", []):
        if p["name"] == active:
            _inject_env_keys(p)
            return {**p, "name": p["name"]}
    # Fallback to first provider
    if cfg.get("providers"):
        p = cfg["providers"][0]
        _inject_env_keys(p)
        return {**p, "name": p["name"]}
    raise ValueError("No providers configured")


def list_providers(cfg: dict) -> list:
    """List all providers with index."""
    providers = []
    for i, p in enumerate(cfg.get("providers", [])):
        providers.append({
            "index": i + 1,
            "name": p["name"],
            "model": p["model"],
            "base_url": p["base_url"]
        })
    return providers


def add_provider(cfg: dict, name: str, base_url: str, api_key: str,
                 model: str, max_tokens: int = 8000) -> dict:
    """Add new provider to config."""
    # Remove existing with same name
    cfg["providers"] = [p for p in cfg.get("providers", []) if p["name"] != name]
    cfg["providers"].append({
        "name": name,
        "base_url": base_url,
        "api_key": api_key,
        "model": model,
        "max_tokens": max_tokens
    })
    return cfg
