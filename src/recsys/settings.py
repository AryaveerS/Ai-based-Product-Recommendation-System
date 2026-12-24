"""Project settings with environment variable overrides."""

import os
from dataclasses import dataclass, fields
from pathlib import Path

ENV_PREFIX = "RECSYS_"


@dataclass(frozen=True)
class Settings:
    data_dir: Path = Path("data")
    cache_dir: Path = Path(".cache")
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    seed: int = 42
    top_k: int = 10
    batch_size: int = 64

    @classmethod
    def from_env(cls, env: dict[str, str] | None = None) -> "Settings":
        """Build settings, overriding defaults with RECSYS_<FIELD> variables."""
        env = os.environ if env is None else env
        values = {}
        for field in fields(cls):
            raw = env.get(ENV_PREFIX + field.name.upper())
            if raw is None:
                continue
            try:
                values[field.name] = field.type(raw)
            except ValueError as error:
                raise ValueError(
                    f"Invalid value for {ENV_PREFIX}{field.name.upper()}: {raw!r}"
                ) from error
        settings = cls(**values)
        for name in ("top_k", "batch_size"):
            if getattr(settings, name) < 1:
                raise ValueError(f"{name} must be at least 1")
        return settings
