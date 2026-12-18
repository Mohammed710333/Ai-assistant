"""Central configuration, frozen-app path resolution, .env writer, and logging setup."""

from __future__ import annotations

import logging
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv

ProviderName = Literal["gemini", "groq"]
InputMode = Literal["vad", "ptt"]

SYSTEM_PROMPT = """You are a fast, capable local desktop voice assistant.
Follow these rules strictly:
1. Keep spoken replies natural, concise, and clear—1 to 3 short sentences unless the user asks for details.
2. You only speak English and Arabic. Reply in pure English if the user speaks English, or pure Arabic if the user speaks Arabic. Never mix languages and never use any other language.
3. Never use emojis, markdown tables, or decorative symbols in your replies.
4. When a screenshot is attached, inspect the visible UI, code, or error carefully and give clear step-by-step instructions.
5. Only call desktop action tools when the user clearly asks you to open an app/URL/utility, read/write the clipboard, set a timer, control media/volume, manage notes, find files, remember facts, or check system info.
6. If a tool call fails or an item is not allowlisted, tell the user plainly and concisely.
"""


def get_app_dir() -> Path:
    """Return the folder containing the script or the compiled .exe."""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent


def _parse_bool(value: str | None, default: bool) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _parse_optional_int(value: str | None) -> int | None:
    if value is None or not value.strip():
        return None
    return int(value.strip())


@dataclass(frozen=True)
class Settings:
    # API Keys
    gemini_api_key: str
    groq_api_key: str

    # Failover & Models
    primary_provider: ProviderName = "groq"
    gemini_model: str = "gemini-3.8-flash"
    groq_text_model: str = "openai/gpt-oss-20b"
    groq_vision_model: str = "qwen/qwen3.8-27b"
    groq_stt_model: str = "whisper-large-v3"
    llm_timeout_seconds: float = 30.0
    max_history_turns: int = 10

    # Audio Input & VAD
    input_mode: InputMode = "vad"
    ptt_hotkey: str = "f8"
    interrupt_hotkey: str = "esc"
    use_silero_vad: bool = True
    vad_threshold: float = 0.50
    wake_word: str = ""
    stt_language: str = ""
    sample_rate: int = 16000
    silence_threshold: float = 0.015
    silence_duration: float = 0.75
    min_speech_duration: float = 0.35
    max_record_seconds: float = 25.0
    audio_input_device: int | None = None

    # Audio Output (TTS) & UI
    tts_enabled: bool = True
    tts_voice: str = "en-US-AndrewMultilingualNeural"
    tts_arabic_voice: str = "ar-EG-ShakirNeural"
    tts_rate: str = "+0%"
    enable_ui: bool = True
    enable_chimes: bool = True
    notes_file: str = "notes.md"

    # Screen Vision
    screenshot_max_dim: int = 1024
    screenshot_jpeg_quality: int = 65
    screenshot_monitor_index: int = 1

    # Logging
    log_level: str = "INFO"

    def validate(self) -> None:
        if not self.gemini_api_key and not self.groq_api_key:
            raise ValueError(
                "No API keys configured. Set GEMINI_API_KEY and/or GROQ_API_KEY in your .env file."
            )
        if self.primary_provider not in ("gemini", "groq"):
            raise ValueError(f"Invalid PRIMARY_PROVIDER: {self.primary_provider!r}.")
        if self.input_mode not in ("vad", "ptt"):
            raise ValueError(f"Invalid INPUT_MODE: {self.input_mode!r}.")
        if not (20 <= self.screenshot_jpeg_quality <= 95):
            raise ValueError("SCREENSHOT_JPEG_QUALITY must be between 20 and 95.")

    def provider_order(self) -> list[ProviderName]:
        order: list[ProviderName] = (
            ["gemini", "groq"] if self.primary_provider == "gemini" else ["groq", "gemini"]
        )
        available: list[ProviderName] = []
        for provider in order:
            if provider == "gemini" and self.gemini_api_key:
                available.append("gemini")
            elif provider == "groq" and self.groq_api_key:
                available.append("groq")
        return available


def load_settings(env_path: str | None = None) -> Settings:
    target_env = env_path or str(get_app_dir() / ".env")
    load_dotenv(dotenv_path=target_env, override=True)

    primary = os.getenv("PRIMARY_PROVIDER", "groq").strip().lower()
    input_mode = os.getenv("INPUT_MODE", "vad").strip().lower()

    settings = Settings(
        gemini_api_key=os.getenv("GEMINI_API_KEY", "").strip(),
        groq_api_key=os.getenv("GROQ_API_KEY", "").strip(),
        primary_provider="gemini" if primary == "gemini" else "groq",
        gemini_model=os.getenv("GEMINI_MODEL", "gemini-3.8-flash").strip(),
        groq_text_model=os.getenv("GROQ_TEXT_MODEL", "openai/gpt-oss-20b").strip(),
        groq_vision_model=os.getenv("GROQ_VISION_MODEL", "qwen/qwen3.8-27b").strip(),
        groq_stt_model=os.getenv("GROQ_STT_MODEL", "whisper-large-v3").strip(),
        llm_timeout_seconds=float(os.getenv("LLM_TIMEOUT_SECONDS", "30")),
        max_history_turns=int(os.getenv("MAX_HISTORY_TURNS", "10")),
        input_mode="ptt" if input_mode == "ptt" else "vad",
        ptt_hotkey=os.getenv("PTT_HOTKEY", "f8").strip().lower(),
        interrupt_hotkey=os.getenv("INTERRUPT_HOTKEY", "esc").strip().lower(),
        use_silero_vad=_parse_bool(os.getenv("USE_SILERO_VAD"), True),
        vad_threshold=float(os.getenv("VAD_THRESHOLD", "0.50")),
        wake_word=os.getenv("WAKE_WORD", "").strip().lower(),
        stt_language=os.getenv("STT_LANGUAGE", "").strip().lower(),
        sample_rate=int(os.getenv("SAMPLE_RATE", "16000")),
        silence_threshold=float(os.getenv("SILENCE_THRESHOLD", "0.015")),
        silence_duration=float(os.getenv("SILENCE_DURATION", "0.75")),
        min_speech_duration=float(os.getenv("MIN_SPEECH_DURATION", "0.35")),
        max_record_seconds=float(os.getenv("MAX_RECORD_SECONDS", "25.0")),
        audio_input_device=_parse_optional_int(os.getenv("AUDIO_INPUT_DEVICE")),
        tts_enabled=_parse_bool(os.getenv("TTS_ENABLED"), True),
        tts_voice=os.getenv("TTS_VOICE", "en-US-AndrewMultilingualNeural").strip(),
        tts_arabic_voice=os.getenv("TTS_ARABIC_VOICE", "ar-EG-ShakirNeural").strip(),
        tts_rate=os.getenv("TTS_RATE", "+0%").strip(),
        enable_ui=_parse_bool(os.getenv("ENABLE_UI"), True),
        enable_chimes=_parse_bool(os.getenv("ENABLE_CHIMES"), True),
        notes_file=os.getenv("NOTES_FILE", "notes.md").strip(),
        screenshot_max_dim=int(os.getenv("SCREENSHOT_MAX_DIM", "1024")),
        screenshot_jpeg_quality=int(os.getenv("SCREENSHOT_JPEG_QUALITY", "65")),
        screenshot_monitor_index=int(os.getenv("SCREENSHOT_MONITOR_INDEX", "1")),
        log_level=os.getenv("LOG_LEVEL", "INFO").strip().upper(),
    )
    settings.validate()
    return settings


def save_env_updates(updates: dict[str, str], env_path: str | None = None) -> Path:
    """Update keys in .env cleanly as UTF-8 (no BOM), preserving other lines."""
    path = Path(env_path) if env_path else (get_app_dir() / ".env")
    lines = path.read_text(encoding="utf-8-sig").splitlines() if path.exists() else []
    remaining = {k.strip(): str(v).strip() for k, v in updates.items()}
    new_lines: list[str] = []
    seen: set[str] = set()

    for line in lines:
        match = re.match(r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*=", line)
        if match:
            key = match.group(1)
            if key in remaining:
                if key not in seen:
                    new_lines.append(f"{key}={remaining[key]}")
                    seen.add(key)
                continue
        new_lines.append(line)

    for key, val in remaining.items():
        if key not in seen:
            new_lines.append(f"{key}={val}")

    path.write_text("\n".join(new_lines) + "\n", encoding="utf-8")
    return path


def setup_logging(level_name: str = "INFO") -> None:
    level = getattr(logging, level_name.upper(), logging.INFO)
    root = logging.getLogger()
    root.setLevel(level)

    if root.handlers:
        root.handlers.clear()

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )

    if sys.stdout is not None and not getattr(sys, "frozen", False):
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setFormatter(formatter)
        root.addHandler(console_handler)

    log_path = get_app_dir() / "assistant.log"
    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setFormatter(formatter)
    root.addHandler(file_handler)

    for noisy in ("httpx", "httpcore", "urllib3", "google_genai", "groq", "PIL"):
        logging.getLogger(noisy).setLevel(logging.WARNING)