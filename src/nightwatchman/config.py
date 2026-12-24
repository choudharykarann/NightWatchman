"""Settings, read from the environment and an optional ``.env`` file."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from .llm import LLM, OllamaLLM, OpenAICompatLLM


def load_dotenv(path: str | Path = ".env") -> None:
    """Minimal ``.env`` reader: KEY=VALUE lines, existing variables win."""
    p = Path(path)
    if not p.exists():
        return
    for raw in p.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


@dataclass(frozen=True)
class Settings:
    data_dir: Path
    detector_path: Path
    llm_backend: str
    model: str
    ollama_host: str
    openai_base_url: str
    openai_api_key: str
    telegram_token: str
    telegram_chat_id: str
    webhook_url: str

    @classmethod
    def from_env(cls) -> Settings:
        load_dotenv()
        env = os.environ.get
        return cls(
            data_dir=Path(env("NWM_DATA_DIR", ".nwm")),
            detector_path=Path(env("NWM_DETECTOR", "models/yolox_s.onnx")),
            llm_backend=env("NWM_LLM_BACKEND", "ollama"),
            model=env("NWM_MODEL", "qwen3-vl:4b"),
            ollama_host=env("OLLAMA_HOST", "http://127.0.0.1:11434"),
            openai_base_url=env("NWM_OPENAI_BASE_URL", ""),
            openai_api_key=env("NWM_OPENAI_API_KEY", ""),
            telegram_token=env("TELEGRAM_BOT_TOKEN", ""),
            telegram_chat_id=env("TELEGRAM_CHAT_ID", ""),
            webhook_url=env("NWM_WEBHOOK_URL", ""),
        )

    def make_llm(self) -> LLM:
        if self.llm_backend == "openai":
            if not self.openai_base_url:
                raise ValueError("NWM_LLM_BACKEND=openai needs NWM_OPENAI_BASE_URL")
            return OpenAICompatLLM(self.model, self.openai_base_url, self.openai_api_key)
        if self.llm_backend == "ollama":
            host = self.ollama_host
            if "://" not in host:
                host = f"http://{host}"
            return OllamaLLM(self.model, host)
        raise ValueError(f"Unknown NWM_LLM_BACKEND: {self.llm_backend!r} (use ollama or openai)")
