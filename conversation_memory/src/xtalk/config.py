"""Paths and the model table of `configs/models.yaml`."""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import yaml

ROOT = Path(os.environ.get("XTALK_ROOT", Path(__file__).resolve().parents[2]))
CONFIGS = ROOT / "configs"
RUNS = ROOT / "runs"
CACHE = ROOT / "cache"
LEDGER = RUNS / "ledger.jsonl"


@dataclass(frozen=True)
class ModelSpec:
    key: str  # the name used on the command line and in reports ("gpt-4o", "sol")
    api_id: str
    price_in: float
    price_cached_in: float | None
    price_out: float

    def cost(self, prompt: int, cached: int, completion: int) -> float:
        """Dollars for one call. Reasoning tokens are part of `completion`, as the API bills them."""
        cached_price = self.price_in if self.price_cached_in is None else self.price_cached_in
        uncached = max(prompt - cached, 0)
        return (uncached * self.price_in + cached * cached_price + completion * self.price_out) / 1e6


@lru_cache(maxsize=1)
def load_config() -> dict:
    with open(CONFIGS / "models.yaml", encoding="utf-8") as file:
        return yaml.safe_load(file)


def model_spec(key: str) -> ModelSpec:
    models = load_config()["models"]
    if key not in models:
        raise KeyError(f"unknown model {key!r}; configs/models.yaml has {', '.join(models)}")
    entry = models[key]
    return ModelSpec(
        key=key,
        api_id=entry["api_id"],
        price_in=float(entry["price_in"]),
        price_cached_in=None if entry.get("price_cached_in") is None else float(entry["price_cached_in"]),
        price_out=float(entry["price_out"]),
    )


def budget_usd() -> float:
    return float(load_config()["budget_usd"])


def api_key() -> str | None:
    """`OPENAI_API_KEY` from the environment, else from conversation_memory/.env."""
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env", override=False)
    key = os.environ.get("OPENAI_API_KEY", "").strip()
    return key or None
