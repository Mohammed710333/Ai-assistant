"""Main entry point for the desktop Voice Assistant app (works via python, pythonw, or .exe)."""

from __future__ import annotations

import argparse
import logging
import os
import re
import signal
import sys
import threading
import time
from typing import Callable

# Prevent crashes when launched windowless (pythonw.exe or PyInstaller --windowed)
if sys.stdout is None:
    sys.stdout = open(os.devnull, "w", encoding="utf-8")
if sys.stderr is None:
    sys.stderr = open(os.devnull, "w", encoding="utf-8")

import sounddevice as sd

from actions import ActionRegistry
from config import Settings, get_app_dir, load_settings, save_env_updates, setup_logging
from llm_failover import FailoverLLMClient
from screen_capture import capture_screen, should_capture_screen
from voice_io import (
    SpeechSynthesizer,
    SpeechTranscriber,
    VoiceRecorder,
    list_audio_input_devices,
    play_chime,
)

logger = logging.getLogger(__name__)

EXIT_COMMAND_PATTERN = re.compile(
    r"^\s*(exit|quit|goodbye|bye|stop assistant|exit assistant|shut down|shutdown|terminate|اقفل المساعد|مع السلامة)\s*[.!?؟]*\s*$",
    re.I,
)
SWITCH_AR_PATTERN = re.compile(
    r"^\s*(switch to arabic|speak arabic|arabic mode|arabic only|حول عربي|حول للعربي|اتكلم عربي|العربية فقط)\s*[.!?؟]*\s*$",
    re.I,
)
SWITCH_EN_PATTERN = re.compile(
    r"^\s*(switch to english|speak english|english mode|english only|حول انجليزي|حول للإنجليزي|اتكلم انجليزي|الانجليزية فقط)\s*[.!?؟]*\s*$",
    re.I,
)
SWITCH_AUTO_PATTERN = re.compile(
    r"^\s*(bilingual mode|auto language|both languages|switch to auto|الوضع المزدوج|عربي وانجليزي)\s*[.!?؟]*\s*$",
    re.I,
)
CLEAR_CHAT_PATTERN = re.compile(
    r"^\s*(clear chat|clear history|new conversation|reset chat|امسح المحادثة|محادثة جديدة)\s*[.!?؟]*\s*$",
    re.I,
)


def is_exit_command(text: str) -> bool:
    return bool(EXIT_COMMAND_PATTERN.match(text.strip()))


def strip_wake_word(text: str, wake_word: str) -> str | None:
    if not wake_word:
        return text
    pattern = re.compile(rf"^(?:hey\s+|ok\s+|okay\s+|يا\s+)?{re.escape(wake_word)}[\s,.:!?؟]*(.*)$", re.I)
    match = pattern.match(text.strip())
    if not match:
        return None
    remainder = match.group(1).strip()
    return remainder or "Hello"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Local Desktop Voice Assistant App")
    parser.add_argument("--mode", choices=["vad", "ptt"], default=None, help="Override INPUT_MODE.")
    parser.add_argument("--text", action="store_true", help="Terminal-only keyboard mode.")
    parser.add_argument("--no-ui", action="store_true", help="Disable desktop UI & tray icon.")
    parser.add_argument("--check-models", action="store_true", help="List live Gemini/Groq models and exit.")
    parser.add_argument("--list-devices", action="store_true", help="List microphone devices and exit.")
    return parser.parse_args()


def run_check_models(settings: Settings) -> int:
    llm = FailoverLLMClient(settings, ActionRegistry())
    models = llm.list_available_models()
    print("\n=== Configured Models ===")
    print(f"  Primary Provider : {settings.primary_provider}")
    print(f"  Gemini Model     : {settings.gemini_model}")
    print(f"  Groq Text Model  : {settings.groq_text_model}")
    print(f"  Groq Vision Model: {settings.groq_vision_model}")
    print(f"  Groq STT Model   : {settings.groq_stt_model}")
    for provider, model_list in models.items():
        print(f"\n=== Live Available {provider.upper()} Models ({len(model_list)}) ===")
        for m in model_list:
            print(f"  - {m}")
    return 0


def run_list_devices() -> int:
    print("\n=== Available Microphone Input Devices ===")
    for idx, name, ch in list_audio_input_devices():
        print(f"  [{idx}] {name} ({ch} ch)")
    return 0


def handle_local_shortcut(
    user_text: str,
    llm: FailoverLLMClient,
    tts: SpeechSynthesizer,
    set_language: Callable[[str], str],
    set_ui: Callable[..., None],
    add_msg: Callable[[str, str, str], None],
) -> bool:
    cleaned = user_text.strip()
    if SWITCH_AR_PATTERN.match(cleaned):
        set_language("ar")
        msg = "تم التحويل إلى اللغة العربية."
        add_msg("assistant", msg, "local")
        set_ui("Speaking", msg)
        tts.speak(msg)
        return True

    if SWITCH_EN_PATTERN.match(cleaned):
        set_language("en")
        msg = "Switched to English."
        add_msg("assistant", msg, "local")
        set_ui("Speaking", msg)
        tts.speak(msg)
        return True

    if SWITCH_AUTO_PATTERN.match(cleaned):
        set_language("")
        msg = "Switched to bilingual English and Arabic mode."
        add_msg("assistant", msg, "local")
        set_ui("Speaking", msg)
        tts.speak(msg)
        return True

    if CLEAR_CHAT_PATTERN.match(cleaned):
        llm.clear_history()
        msg = "Conversation history cleared."
        add_msg("assistant", msg, "local")
        set_ui("Speaking", msg)
        tts.speak(msg)
        return True

    return False


def process_turn(
    user_text: str,
    settings: Settings,
    llm: FailoverLLMClient,
    tts: SpeechSynthesizer,
    stop_event: threading.Event,
    set_language: Callable[[str], str],
    set_ui: Callable[..., None],
    add_msg: Callable[[str, str, str], None],
) -> bool:
    print(f"\nYou: {user_text}")
    add_msg("user", user_text, "")

    if is_exit_command(user_text):
        farewell = "مع السلامة." if re.search(r"[\u0600-\u06FF]", user_text) else "Goodbye! Shutting down."
        print(f"Assistant: {farewell}")
        add_msg("assistant", farewell, "")
        set_ui("Speaking", farewell)
        tts.speak(farewell)
        return False

    if handle_local_shortcut(user_text, llm, tts, set_language, set_ui, add_msg):
        return True

    screenshot = None
    if should_capture_screen(user_text):
        try:
            set_ui("Thinking", "Capturing screen...")
            print("[Capturing screen...]")
            screenshot = capture_screen(
                max_dim=settings.screenshot_max_dim,
                jpeg_quality=settings.screenshot_jpeg_quality,
                monitor_index=settings.screenshot_monitor_index,
            )
        except Exception as exc:
            logger.error("Screen capture failed: %s", exc)

    set_ui("Thinking", user_text)
    tts.reset_for_turn()

    first_sentence_spoken = False

    def on_sentence(sentence: str) -> None:
        nonlocal first_sentence_spoken
        if not first_sentence_spoken:
            first_sentence_spoken = True
            set_ui("Speaking", sentence)
        tts.enqueue(sentence)

    try:
        reply = llm.generate(user_text=user_text, screenshot=screenshot, on_sentence=on_sentence)
    except Exception as exc:
        logger.error("All LLM providers failed: %s", exc)
        err_msg = "Sorry, both AI services failed right now."
        print(f"Assistant: {err_msg}")
        add_msg("assistant", err_msg, "error")
        set_ui("Speaking", err_msg)
        tts.speak(err_msg)
        return True

    tag = f"{reply.provider}:{reply.model}" + (" [FAILOVER]" if reply.failed_over else "")
    print(f"Assistant ({tag}): {reply.text}")
    add_msg("assistant", reply.text, tag)
    tts.wait_until_done()
    return True


def main() -> int:
    # Ensure relative files (.env, notes.md, memory.json, logs) stay next to script/.exe
    os.chdir(get_app_dir())
    args = parse_args()

    if args.list_devices:
        return run_list_devices()

    try:
        settings = load_settings()
    except Exception as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 1

    if args.mode:
        settings = Settings(**{**settings.__dict__, "input_mode": args.mode})

    setup_logging(settings.log_level)

    if args.check_models:
        return run_check_models(settings)

    stop_event = threading.Event()
    turn_lock = threading.Lock()
    tts = SpeechSynthesizer(settings, stop_event)

    use_ui = settings.enable_ui and not args.text and not args.no_ui
    ui = None

    def set_ui(state: str, subtitle: str = "", badge: str | None = None) -> None:
        if ui is not None:
            ui.set_state(state, subtitle, badge)

    def add_msg(role: str, text: str, meta: str = "") -> None:
        if ui is not None:
            ui.add_message(role, text, meta)

    def on_timer_done(msg: str) -> None:
        print(f"\n[TIMER] {msg}")
        add_msg("system", msg)
        play_chime("timer", settings.enable_chimes)
        tts.speak(msg)

    actions = ActionRegistry(notes_file=settings.notes_file, on_timer_done=on_timer_done)
    llm = FailoverLLMClient(settings, actions)
    recorder = VoiceRecorder(settings)
    transcriber = SpeechTranscriber(settings, llm)

    def current_badge() -> str:
        return f"{recorder.input_mode.upper()} · {transcriber.language_label}"

    def set_language(lang: str) -> str:
        applied = transcriber.set_language(lang)
        set_ui("Listening", f"Language: {transcriber.language_label}", badge=current_badge())
        logger.info("STT language changed to: %s", transcriber.language_label)
        return applied

    def shutdown() -> None:
        if not stop_event.is_set():
            print("\nShutting down gracefully...")
            stop_event.set()
            actions.cancel_all_timers()
            tts.close()
            try:
                sd.stop()
            except Exception:
                pass
            if ui is not None:
                ui.close()

    signal.signal(signal.SIGINT, lambda _s, _f: shutdown())

    providers_str = " -> ".join(settings.provider_order())
    logger.info(
        "Assistant app started | providers=%s | mode=%s | lang=%s",
        providers_str,
        "text" if args.text else recorder.input_mode,
        transcriber.language_label,
    )

    if args.text:
        print(f"Assistant ready | Failover: {providers_str} | Lang: {transcriber.language_label}")
        while not stop_event.is_set():
            try:
                user_text = input("\nYou> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not user_text:
                continue
            if not process_turn(user_text, settings, llm, tts, stop_event, set_language, set_ui, add_msg):
                break
        shutdown()
        return 0

    def voice_loop() -> None:
        if recorder.input_mode == "vad":
            recorder.calibrate_ambient_noise()
        add_msg("system", f"Ready · Failover: {providers_str} · Press Esc to stop speech.")
        set_ui("Speaking", "Assistant ready.", badge=current_badge())
        tts.speak("Assistant ready.")

        while not stop_event.is_set():
            try:
                while not stop_event.is_set() and (tts.is_speaking or turn_lock.locked()):
                    time.sleep(0.08)
                time.sleep(0.25)

                mode_hint = f"Hold {settings.ptt_hotkey.upper()}" if recorder.input_mode == "ptt" else "Listening..."
                set_ui("Listening", mode_hint, badge=current_badge())
                wav_bytes = recorder.capture(
                    stop_event,
                    on_speech_start=lambda: set_ui("Recording", "Hearing you..."),
                )
                if stop_event.is_set() or not wav_bytes:
                    continue

                set_ui("Thinking", "Transcribing...")
                transcript = transcriber.transcribe(wav_bytes)
                if not transcript:
                    continue

                command = strip_wake_word(transcript, settings.wake_word)
                if command is None:
                    logger.debug("Ignored speech without wake word '%s': %r", settings.wake_word, transcript)
                    continue

                with turn_lock:
                    keep_going = process_turn(
                        command, settings, llm, tts, stop_event, set_language, set_ui, add_msg
                    )
                if not keep_going:
                    shutdown()
                    break
            except Exception as exc:
                logger.exception("Recovered from voice loop error: %s", exc)
        logger.info("Assistant stopped cleanly.")

    if use_ui:
        from ui import AssistantUI

        def send_text_from_ui(text: str) -> None:
            def _worker() -> None:
                with turn_lock:
                    keep_going = process_turn(
                        text, settings, llm, tts, stop_event, set_language, set_ui, add_msg
                    )
                if not keep_going:
                    shutdown()
                else:
                    set_ui("Listening", "Listening...", badge=current_badge())

            threading.Thread(target=_worker, daemon=True).start()

        def toggle_mode() -> str:
            recorder.input_mode = "ptt" if recorder.input_mode == "vad" else "vad"
            set_ui("Listening", f"Switched to {recorder.input_mode.upper()}", badge=current_badge())
            return recorder.input_mode

        def toggle_mute() -> bool:
            tts.enabled = not tts.enabled
            if not tts.enabled:
                tts.interrupt()
            set_ui("Idle", "Voice Muted" if not tts.enabled else "Voice Unmuted")
            return tts.enabled

        def clear_history() -> None:
            llm.clear_history()
            set_ui("Listening", "Chat history cleared")

        def save_settings_from_ui(updates: dict[str, str]) -> None:
            save_env_updates(updates)
            if "STT_LANGUAGE" in updates:
                set_language(updates["STT_LANGUAGE"])

        ui = AssistantUI(
            settings=settings,
            initial_badge=current_badge(),
            on_send_text=send_text_from_ui,
            on_toggle_mode=toggle_mode,
            on_set_language=set_language,
            on_get_language=lambda: transcriber.language,
            on_toggle_mute=toggle_mute,
            on_clear_history=clear_history,
            on_stop_speaking=tts.interrupt,
            on_save_settings=save_settings_from_ui,
            on_list_devices=list_audio_input_devices,
            on_quit=shutdown,
        )
        threading.Thread(target=voice_loop, daemon=True).start()
        ui.run()
    else:
        voice_loop()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())