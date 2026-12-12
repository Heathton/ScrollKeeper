from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

from .embeddings import DEFAULT_EMBED_MODEL, EMBEDDING_MODELS


log = logging.getLogger(__name__)
# Settings that no longer have an effect, and what replaced them.
RETIRED_SETTINGS = {
    "SCROLLKEEPER_SUMMARY_SINGLE_PASS_MAX_CHARS": "SCROLLKEEPER_LLM_CONTEXT_TOKENS",
    "SCROLLKEEPER_SUMMARY_CHUNK_CHARS": "SCROLLKEEPER_LLM_CONTEXT_TOKENS",
}

def _optional_env(name: str) -> str:
    return os.getenv(name, "").strip()


def _json_list_env(name: str) -> list:
    raw = _optional_env(name)
    if not raw:
        return []
    value = json.loads(raw)
    if not isinstance(value, list):
        raise RuntimeError(f"{name} must be a JSON array")
    return value


def _json_object_env(name: str) -> dict:
    raw = _optional_env(name)
    if not raw:
        return {}
    value = json.loads(raw)
    if not isinstance(value, dict):
        raise RuntimeError(f"{name} must be a JSON object")
    return value


def _extra_body_by_kind_env(name: str) -> dict:
    """A JSON object of call kind -> JSON object, e.g. `{"wiki_page": {"reasoning_effort": "low"}}`."""
    value = _json_object_env(name)
    for kind, body in value.items():
        if not isinstance(body, dict):
            raise RuntimeError(f"{name}: the value for {kind!r} must be a JSON object")
    return value


@dataclass(slots=True)
class Settings:
    discord_bot_token: str
    command_prefix: str
    data_dir: Path
    bot_name: str
    stt_base_url: str
    stt_model: str
    stt_timeout_seconds: int
    llm_base_url: str
    llm_model: str
    llm_api_key: str
    llm_timeout_seconds: int
    wait_notice_seconds: int
    health_port: int
    extract_chunk_chars: int = 24000
    wiki_export: bool = True
    llm_extra_body: dict = field(default_factory=dict)
    spool_dir: Path | None = None
    audio_retention_days: int = 0
    # In-process embedding model (a key of EMBEDDING_MODELS), where its files live (default
    # <data dir>/models), and its ONNX Runtime threads.
    embed_model: str = DEFAULT_EMBED_MODEL
    embed_model_dir: Path | None = None
    embed_threads: int = 2
    # The chat model's context length in tokens; 0 asks the server (vLLM's `max_model_len`).
    llm_context_tokens: int = 0
    # Journal import folder rules checked before the defaults (`journal.parse_rules` reads them).
    journal_rules: list = field(default_factory=list)
    # Per-call overrides merged over `llm_extra_body`, keyed by call kind (see `llm.CALL_KINDS`).
    llm_extra_body_by_kind: dict = field(default_factory=dict)
    # Operator instructions appended to the summary and fact-extraction system prompts.
    summary_prompt_append: str = ""
    extraction_prompt_append: str = ""
    # Characters of wiki entity lines in the summary's background block (0 leaves them out).
    summary_background_entity_chars: int = 20000
    # Narrated recap (#49): OpenAI-compatible text-to-speech (`POST /audio/speech`); empty disables it.
    tts_base_url: str = ""
    tts_voice: str = "narrator"
    tts_model: str = ""
    tts_timeout_seconds: int = 900

    @classmethod
    def load(cls) -> "Settings":
        # A .env file is optional (local dev); in Kubernetes everything comes from the environment.
        load_dotenv()
        data_dir = Path(os.getenv("SCROLLKEEPER_DATA_DIR", "./data")).resolve()
        data_dir.mkdir(parents=True, exist_ok=True)
        llm_base_url = _optional_env("SCROLLKEEPER_LLM_BASE_URL").rstrip("/")
        return cls(
            discord_bot_token=os.getenv("DISCORD_BOT_TOKEN", ""),
            command_prefix=os.getenv("DISCORD_COMMAND_PREFIX", "!"),
            data_dir=data_dir,
            bot_name=os.getenv("SCROLLKEEPER_BOT_NAME", "ScrollKeeper"),
            stt_base_url=_optional_env("SCROLLKEEPER_STT_BASE_URL").rstrip("/"),
            stt_model=os.getenv("SCROLLKEEPER_STT_MODEL", "parakeet-tdt-0.6b-v2").strip(),
            # One request transcribes a whole speaker track, so this must cover the longest track.
            stt_timeout_seconds=int(os.getenv("SCROLLKEEPER_STT_TIMEOUT_SECONDS", "7200")),
            llm_base_url=llm_base_url,
            llm_model=_optional_env("SCROLLKEEPER_LLM_MODEL"),
            llm_api_key=_optional_env("SCROLLKEEPER_LLM_API_KEY"),
            llm_timeout_seconds=int(os.getenv("SCROLLKEEPER_LLM_TIMEOUT_SECONDS", "900")),
            wait_notice_seconds=int(os.getenv("SCROLLKEEPER_WAIT_NOTICE_SECONDS", "20")),
            health_port=int(os.getenv("SCROLLKEEPER_HEALTH_PORT", "8080")),
            extract_chunk_chars=int(os.getenv("SCROLLKEEPER_EXTRACT_CHUNK_CHARS", "24000")),
            wiki_export=os.getenv("SCROLLKEEPER_WIKI_EXPORT", "1").strip().lower() not in {"0", "false", "no", "off"},
            llm_extra_body=_json_object_env("SCROLLKEEPER_LLM_EXTRA_BODY"),
            spool_dir=Path(spool).resolve() if (spool := _optional_env("SCROLLKEEPER_SPOOL_DIR")) else None,
            audio_retention_days=int(os.getenv("SCROLLKEEPER_AUDIO_RETENTION_DAYS", "0")),
            embed_model=_optional_env("SCROLLKEEPER_EMBED_MODEL") or DEFAULT_EMBED_MODEL,
            embed_model_dir=Path(path).resolve() if (path := _optional_env("SCROLLKEEPER_EMBED_MODEL_DIR")) else None,
            embed_threads=int(os.getenv("SCROLLKEEPER_EMBED_THREADS", "2")),
            llm_context_tokens=int(os.getenv("SCROLLKEEPER_LLM_CONTEXT_TOKENS", "0") or 0),
            journal_rules=_json_list_env("SCROLLKEEPER_JOURNAL_RULES"),
            llm_extra_body_by_kind=_extra_body_by_kind_env("SCROLLKEEPER_LLM_EXTRA_BODY_BY_KIND"),
            summary_prompt_append=_optional_env("SCROLLKEEPER_SUMMARY_PROMPT_APPEND"),
            extraction_prompt_append=_optional_env("SCROLLKEEPER_EXTRACTION_PROMPT_APPEND"),
            summary_background_entity_chars=int(
                _optional_env("SCROLLKEEPER_SUMMARY_BACKGROUND_ENTITY_CHARS") or 20000
            ),
            tts_base_url=_optional_env("SCROLLKEEPER_TTS_BASE_URL").rstrip("/"),
            tts_voice=_optional_env("SCROLLKEEPER_TTS_VOICE") or "narrator",
            tts_model=_optional_env("SCROLLKEEPER_TTS_MODEL"),
            tts_timeout_seconds=int(_optional_env("SCROLLKEEPER_TTS_TIMEOUT_SECONDS") or 900),
        )

    def validate(self) -> None:
        for name, replacement in RETIRED_SETTINGS.items():
            if _optional_env(name):
                log.warning("%s is no longer used (see %s); remove it", name, replacement)
        required = {
            "DISCORD_BOT_TOKEN": self.discord_bot_token,
            "SCROLLKEEPER_STT_BASE_URL": self.stt_base_url,
            "SCROLLKEEPER_LLM_BASE_URL": self.llm_base_url,
            "SCROLLKEEPER_LLM_MODEL": self.llm_model,
        }
        missing = [name for name, value in required.items() if not value]
        if missing:
            joined = ", ".join(missing)
            raise RuntimeError(f"Missing required environment variables: {joined}")
        if self.summary_background_entity_chars < 0:
            raise RuntimeError("SCROLLKEEPER_SUMMARY_BACKGROUND_ENTITY_CHARS must be 0 or more")
        if self.embed_model not in EMBEDDING_MODELS:
            raise RuntimeError(
                f"SCROLLKEEPER_EMBED_MODEL={self.embed_model!r} is not supported; use one of: "
                f"{', '.join(EMBEDDING_MODELS)} (embeddings now run inside the bot)"
            )
