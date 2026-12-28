from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parents[2]


@dataclass(slots=True)
class Settings:
    openai_api_key: str | None
    openai_model: str
    data_dir: str
    clean_dir: str

    @property
    def api_enabled(self) -> bool:
        return bool(self.openai_api_key)


def load_settings() -> Settings:
    load_dotenv()
    if (ROOT_DIR / ".env").is_file():
        load_dotenv(ROOT_DIR / ".env", override=False)
    return Settings(
        openai_api_key=os.getenv("OPENAI_API_KEY"),
        openai_model=os.getenv("OPENAI_MODEL", os.getenv("DEFAULT_MODEL", "gpt-5-mini")),
        data_dir=os.getenv("SOI_BENCH_RAW_DIR", str(ROOT_DIR / "data" / "raw")),
        clean_dir=os.getenv("SOI_BENCH_CLEAN_DIR", str(ROOT_DIR / "data" / "clean")),
    )
