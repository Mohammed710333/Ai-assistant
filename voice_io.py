"""Studio-cleaned mic capture (Silero VAD & PTT), EN/AR STT, chimes, and pipelined TTS with barge-in."""

from __future__ import annotations

import asyncio
import collections
import io
import logging
import queue
import re
import threading
import time
import urllib.request
import wave
from pathlib import Path
from typing import TYPE_CHECKING, Callable

import edge_tts
import numpy as np
import sounddevice as sd
import soundfile as sf
from groq import Groq
from pynput import keyboard as pynput_keyboard

from config import Settings

if TYPE_CHECKING:
    from llm_failover import FailoverLLMClient

logger = logging.getLogger(__name__)

SILERO_ONNX_URL = "https://github.com/snakers4/silero-vad/raw/master/src/silero_vad/data/silero_vad.onnx"
SILERO_ONNX_PATH = Path(__file__).resolve().parent / "silero_vad.onnx"

WHISPER_HALLUCINATIONS = {
    "thank you",
    "thank you.",
    "thanks for watching",
    "thanks for watching.",
    "please subscribe",
    "you",
    "bye",
    "bye.",
    ".",
    "...",
    "شكرا",
    "شكرا.",
    "شكرا لك",
    "شكرا للمشاهدة",
    "شكراً للمشاهدة",
    "اشتركوا في القناة",
    "لا تنسوا الاشتراك في القناة",
}

WHISPER_HALLUCINATION_SUBSTRINGS = (
    "ترجمة نانسي",
    "اشتركوا في القناة",
    "subtitles by",
    "amara.org",
)


def clean_text_for_speech(text: str) -> str:
    """Strip markdown, URLs, emojis, and unsupported scripts so Edge-TTS never fails on empty text."""
    if not text:
        return ""
    cleaned = text
    cleaned = re.sub(r"```[\s\S]*?```", " I have printed the code snippet in your terminal. ", cleaned)
    cleaned = re.sub(r"\[([^\]]+)\]\((https?://[^)]+)\)", r"\1", cleaned)
    cleaned = re.sub(r"https?://\S+", "", cleaned)
    cleaned = re.sub(r"[`*_~|<>]+", " ", cleaned)
    cleaned = re.sub(r"^\s{0,3}(#{1,6}|>+|\-{3,}|\*{3,})\s*", "", cleaned, flags=re.M)
    cleaned = re.sub(r"^\s*[-•+]\s+", "", cleaned, flags=re.M)
    cleaned = re.sub(r"[^\w\s\u0600-\u06FF.,!?؟،:;'\-()]", " ", cleaned)
    cleaned = re.sub(r"\n+", ". ", cleaned)
    cleaned = re.sub(r"\s{2,}", " ", cleaned)
    cleaned = re.sub(r"(\.\s*){2,}", ". ", cleaned).strip()

    if not re.search(r"[A-Za-z0-9\u0600-\u06FF]", cleaned):
        return ""
    return cleaned


def _highpass_filter(samples: np.ndarray, sample_rate: int, cutoff_hz: float = 80.0) -> np.ndarray:
    """Fast vectorized ~80 Hz high-pass filter to remove DC offset, PC fan hum, and AC rumble."""
    win = max(3, int(sample_rate / cutoff_hz))
    if len(samples) <= win:
        return (samples - np.mean(samples)).astype(np.float32)
    pad_left = win // 2
    pad_right = win - 1 - pad_left
    padded = np.pad(samples.astype(np.float64), (pad_left, pad_right), mode="edge")
    csum = np.cumsum(np.insert(padded, 0, 0.0))
    low_freq = (csum[win:] - csum[:-win]) / float(win)
    return (samples - low_freq).astype(np.float32)


def play_chime(kind: str, enabled: bool = True) -> None:
    """Play a soft synthesized cue (no external WAV files needed)."""
    if not enabled:
        return
    try:
        sr = 24000
        if kind == "start":
            freqs, dur = (520.0, 740.0), 0.07
        elif kind == "stop":
            freqs, dur = (640.0, 440.0), 0.06
        else:
            freqs, dur = (880.0, 1175.0, 880.0), 0.11

        parts: list[np.ndarray] = []
        for f in freqs:
            t = np.linspace(0, dur, int(sr * dur), endpoint=False, dtype=np.float32)
            env = np.sin(np.pi * t / dur)
            parts.append((0.10 * env * np.sin(2 * np.pi * f * t)).astype(np.float32))
        tone = np.concatenate(parts)
        sd.play(tone, sr)
        sd.wait()
    except Exception:
        pass


def _pcm_float_to_wav_bytes(samples: np.ndarray, sample_rate: int) -> bytes:
    filtered = _highpass_filter(samples, sample_rate, cutoff_hz=80.0)
    peak = float(np.max(np.abs(filtered)))
    if peak > 0.005:
        filtered = filtered * min(0.88 / peak, 8.0)

    clipped = np.clip(filtered, -1.0, 1.0)
    pcm16 = (clipped * 32767.0).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16.tobytes())

    wav_bytes = buf.getvalue()
    try:
        with open("debug_last_mic.wav", "wb") as f:
            f.write(wav_bytes)
    except OSError:
        pass
    return wav_bytes


def list_audio_input_devices() -> list[tuple[int, str, int]]:
    devices: list[tuple[int, str, int]] = []
    for idx, dev in enumerate(sd.query_devices()):
        if dev.get("max_input_channels", 0) > 0:
            devices.append((idx, str(dev["name"]), int(dev["max_input_channels"])))
    return devices


class SileroVADEngine:
    """Lightweight Silero VAD v5 ONNX runner (16 kHz, 512-sample frames)."""

    def __init__(self, model_path: Path = SILERO_ONNX_PATH) -> None:
        import onnxruntime as ort

        if not model_path.exists():
            logger.info("Downloading Silero VAD ONNX model (~2 MB)...")
            urllib.request.urlretrieve(SILERO_ONNX_URL, str(model_path))

        opts = ort.SessionOptions()
        opts.inter_op_num_threads = 1
        opts.intra_op_num_threads = 1
        self._session = ort.InferenceSession(
            str(model_path), sess_options=opts, providers=["CPUExecutionProvider"]
        )
        self._sr = np.array(16000, dtype=np.int64)
        self.reset()

    def reset(self) -> None:
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._context = np.zeros((1, 64), dtype=np.float32)

    def speech_probability(self, chunk: np.ndarray, sample_rate: int) -> float:
        if sample_rate != 16000:
            target_len = 512
            x_old = np.linspace(0.0, 1.0, len(chunk), endpoint=False)
            x_new = np.linspace(0.0, 1.0, target_len, endpoint=False)
            audio = np.interp(x_new, x_old, chunk).astype(np.float32)
        else:
            audio = chunk.astype(np.float32)
            if len(audio) < 512:
                audio = np.pad(audio, (0, 512 - len(audio)))
            elif len(audio) > 512:
                audio = audio[:512]

        x = np.concatenate((self._context, audio.reshape(1, 512)), axis=1)
        out, self._state = self._session.run(
            None, {"input": x, "state": self._state, "sr": self._sr}
        )
        self._context = x[:, -64:]
        return float(out[0][0])


class VoiceRecorder:
    """Captures microphone speech via Silero/RMS VAD or Push-to-Talk hotkey."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.chunk_duration = 0.032
        self.block_size = int(round(settings.sample_rate * self.chunk_duration))
        self.dynamic_threshold = settings.silence_threshold
        self.input_mode = settings.input_mode
        self._silero: SileroVADEngine | None = None

        if settings.use_silero_vad:
            try:
                self._silero = SileroVADEngine()
                logger.info("Silero VAD ONNX enabled (threshold=%.2f)", settings.vad_threshold)
            except Exception as exc:
                logger.warning("Silero VAD unavailable (%s); falling back to RMS VAD", exc)

    def calibrate_ambient_noise(self, duration: float = 0.6) -> float:
        if self._silero is not None:
            return self.settings.vad_threshold
        frames = int(self.settings.sample_rate * duration)
        logger.info("Calibrating microphone noise floor (%.1fs)...", duration)
        try:
            recording = sd.rec(
                frames,
                samplerate=self.settings.sample_rate,
                channels=1,
                dtype="float32",
                device=self.settings.audio_input_device,
            )
            sd.wait()
            ambient_rms = float(np.sqrt(np.mean(np.square(recording))))
            self.dynamic_threshold = max(self.settings.silence_threshold, ambient_rms * 2.2)
            logger.info("Ambient RMS=%.4f | Active RMS threshold=%.4f", ambient_rms, self.dynamic_threshold)
        except Exception as exc:
            logger.warning("Ambient calibration skipped (%s)", exc)
        return self.dynamic_threshold

    def capture(
        self,
        stop_event: threading.Event,
        on_speech_start: Callable[[], None] | None = None,
    ) -> bytes | None:
        if self.input_mode == "ptt":
            return self._record_ptt(stop_event, on_speech_start)
        return self._record_vad(stop_event, on_speech_start)

    def _is_speech(self, chunk: np.ndarray, already_speaking: bool) -> bool:
        if self._silero is not None:
            prob = self._silero.speech_probability(chunk, self.settings.sample_rate)
            thresh = self.settings.vad_threshold * (0.72 if already_speaking else 1.0)
            return prob >= thresh
        rms = float(np.sqrt(np.mean(np.square(chunk))))
        thresh = self.dynamic_threshold * (0.75 if already_speaking else 1.0)
        return rms >= thresh

    def _record_vad(
        self,
        stop_event: threading.Event,
        on_speech_start: Callable[[], None] | None,
    ) -> bytes | None:
        audio_q: queue.Queue[np.ndarray] = queue.Queue()
        # 500ms pre-roll ensures the first syllable is never clipped
        pre_roll = collections.deque(maxlen=max(1, int(0.50 / self.chunk_duration)))
        if self._silero is not None:
            self._silero.reset()

        def callback(indata: np.ndarray, _frames: int, _t: object, _status: sd.CallbackFlags) -> None:
            audio_q.put(indata[:, 0].copy())

        captured: list[np.ndarray] = []
        speaking = False
        speech_chunks = 0
        silent_chunks = 0
        max_chunks = int(self.settings.max_record_seconds / self.chunk_duration)
        silence_limit = max(1, int(self.settings.silence_duration / self.chunk_duration))
        min_speech_chunks = max(1, int(self.settings.min_speech_duration / self.chunk_duration))

        with sd.InputStream(
            samplerate=self.settings.sample_rate,
            channels=1,
            dtype="float32",
            blocksize=self.block_size,
            device=self.settings.audio_input_device,
            callback=callback,
        ):
            mode_label = "Silero VAD" if self._silero else "RMS VAD"
            wake_hint = f" (say '{self.settings.wake_word}')" if self.settings.wake_word else ""
            print(f"\n[Listening | {mode_label}{wake_hint}] Speak naturally (Ctrl+C to quit).")
            while not stop_event.is_set() and self.input_mode == "vad":
                try:
                    chunk = audio_q.get(timeout=0.1)
                except queue.Empty:
                    continue

                is_voice = self._is_speech(chunk, speaking)
                if not speaking:
                    pre_roll.append(chunk)
                    if is_voice:
                        speaking = True
                        captured.extend(pre_roll)
                        speech_chunks = 1
                        silent_chunks = 0
                        print("[Recording...]", end="\r", flush=True)
                        if on_speech_start:
                            on_speech_start()
                else:
                    captured.append(chunk)
                    if is_voice:
                        speech_chunks += 1
                        silent_chunks = 0
                    else:
                        silent_chunks += 1

                    if silent_chunks >= silence_limit or len(captured) >= max_chunks:
                        break

        if stop_event.is_set() or speech_chunks < min_speech_chunks or not captured:
            return None

        # Trim excess trailing silence (keep ~190ms tail) to cut Whisper hallucinations
        keep_tail = 6
        if silent_chunks > keep_tail and len(captured) > silent_chunks:
            captured = captured[: -(silent_chunks - keep_tail)]

        audio = np.concatenate(captured)
        if float(np.sqrt(np.mean(np.square(audio)))) < 0.0018:
            return None

        play_chime("stop", self.settings.enable_chimes)
        return _pcm_float_to_wav_bytes(audio, self.settings.sample_rate)

    def _normalize_key_name(self, key: pynput_keyboard.Key | pynput_keyboard.KeyCode) -> str:
        if isinstance(key, pynput_keyboard.KeyCode) and key.char:
            return key.char.lower()
        return str(getattr(key, "name", "")).lower()

    def _record_ptt(
        self,
        stop_event: threading.Event,
        on_speech_start: Callable[[], None] | None,
    ) -> bytes | None:
        target_key = self.settings.ptt_hotkey.lower()
        pressed_event = threading.Event()
        released_event = threading.Event()
        audio_q: queue.Queue[np.ndarray] = queue.Queue()

        def on_press(key: pynput_keyboard.Key | pynput_keyboard.KeyCode) -> None:
            if self._normalize_key_name(key) == target_key and not pressed_event.is_set():
                pressed_event.set()

        def on_release(key: pynput_keyboard.Key | pynput_keyboard.KeyCode) -> None:
            if self._normalize_key_name(key) == target_key and pressed_event.is_set():
                released_event.set()

        def callback(indata: np.ndarray, _frames: int, _t: object, _status: sd.CallbackFlags) -> None:
            if pressed_event.is_set() and not released_event.is_set():
                audio_q.put(indata[:, 0].copy())

        print(f"\n[Push-to-Talk] Hold [{target_key.upper()}] to speak, release to send (Ctrl+C to quit).")
        captured: list[np.ndarray] = []

        with pynput_keyboard.Listener(on_press=on_press, on_release=on_release):
            while not stop_event.is_set() and not pressed_event.is_set() and self.input_mode == "ptt":
                time.sleep(0.05)

            if stop_event.is_set() or self.input_mode != "ptt":
                return None

            play_chime("start", self.settings.enable_chimes)
            print("[Recording... release key when finished]", end="\r", flush=True)
            if on_speech_start:
                on_speech_start()
            start_time = time.monotonic()

            with sd.InputStream(
                samplerate=self.settings.sample_rate,
                channels=1,
                dtype="float32",
                blocksize=self.block_size,
                device=self.settings.audio_input_device,
                callback=callback,
            ):
                while not stop_event.is_set() and not released_event.is_set():
                    if time.monotonic() - start_time >= self.settings.max_record_seconds:
                        break
                    try:
                        captured.append(audio_q.get(timeout=0.05))
                    except queue.Empty:
                        continue

                while not audio_q.empty():
                    captured.append(audio_q.get_nowait())

        if stop_event.is_set() or not captured:
            return None

        audio = np.concatenate(captured)
        if len(audio) < int(self.settings.sample_rate * self.settings.min_speech_duration):
            return None
        play_chime("stop", self.settings.enable_chimes)
        return _pcm_float_to_wav_bytes(audio, self.settings.sample_rate)


class SpeechTranscriber:
    """Groq Whisper transcription restricted strictly to English & Arabic, with live language switching."""

    def __init__(self, settings: Settings, llm_client: FailoverLLMClient) -> None:
        self.settings = settings
        self.llm_client = llm_client
        self.language: str = settings.stt_language if settings.stt_language in ("en", "ar") else ""
        self._groq_client: Groq | None = (
            Groq(api_key=settings.groq_api_key, timeout=settings.llm_timeout_seconds, max_retries=1)
            if settings.groq_api_key
            else None
        )

    def set_language(self, lang: str) -> str:
        normalized = lang.strip().lower()
        self.language = normalized if normalized in ("en", "ar") else ""
        return self.language

    @property
    def language_label(self) -> str:
        return {"en": "EN", "ar": "AR"}.get(self.language, "EN+AR")

    @staticmethod
    def _is_likely_noise(verbose_result: object) -> bool:
        segments = getattr(verbose_result, "segments", None) or []
        if not segments:
            return False
        probs: list[float] = []
        for seg in segments:
            prob = seg.get("no_speech_prob") if isinstance(seg, dict) else getattr(seg, "no_speech_prob", None)
            if prob is not None:
                probs.append(float(prob))
        return bool(probs) and (sum(probs) / len(probs)) > 0.72

    @staticmethod
    def _is_hallucination(text: str) -> bool:
        low = text.lower().strip()
        if not low or low in WHISPER_HALLUCINATIONS:
            return True
        return any(sub in low for sub in WHISPER_HALLUCINATION_SUBSTRINGS)

    def transcribe(self, wav_bytes: bytes) -> str:
        text = ""
        active_lang = self.language
        if self._groq_client is not None:
            try:
                kwargs: dict[str, object] = {
                    "file": ("speech.wav", wav_bytes),
                    "model": self.settings.groq_stt_model,
                    "response_format": "verbose_json",
                    "temperature": 0.0,
                }
                if active_lang in ("en", "ar"):
                    kwargs["language"] = active_lang

                result = self._groq_client.audio.transcriptions.create(**kwargs)

                if self._is_likely_noise(result):
                    logger.debug("Ignored non-speech clip (high no_speech_prob).")
                    return ""

                detected = str(getattr(result, "language", "")).strip().lower()
                text = str(getattr(result, "text", "")).strip()

                if not active_lang and detected and detected not in {"english", "arabic", "en", "ar"}:
                    fallback_lang = "ar" if re.search(r"[\u0600-\u06FF]", text) else "en"
                    logger.info("Blocked non-EN/AR language '%s'; retrying as %s.", detected, fallback_lang)
                    retry = self._groq_client.audio.transcriptions.create(
                        file=("speech.wav", wav_bytes),
                        model=self.settings.groq_stt_model,
                        language=fallback_lang,
                        response_format="text",
                        temperature=0.0,
                    )
                    text = str(retry).strip()

                logger.info(
                    "STT answered | provider=groq | model=%s | lang=%s",
                    self.settings.groq_stt_model,
                    detected or active_lang or "auto",
                )
            except Exception as exc:
                logger.warning("Groq Whisper STT failed (%s) -> falling back to Gemini STT", exc)
                text = self._fallback_gemini(wav_bytes)
        else:
            text = self._fallback_gemini(wav_bytes)

        if self._is_hallucination(text):
            return ""
        return text

    def _fallback_gemini(self, wav_bytes: bytes) -> str:
        try:
            text = self.llm_client.transcribe_audio_with_gemini(wav_bytes)
            logger.info("STT answered | provider=gemini | model=%s", self.settings.gemini_model)
            return text
        except Exception as exc:
            logger.error("Gemini STT fallback failed: %s", exc)
            return ""


class SpeechSynthesizer:
    """Pipelined 2-thread TTS: pre-fetches next sentence while current sentence plays + instant Esc barge-in."""

    def __init__(self, settings: Settings, stop_event: threading.Event) -> None:
        self.settings = settings
        self.enabled = settings.tts_enabled
        self._stop_event = stop_event
        self._interrupt_event = threading.Event()
        self._speaking_event = threading.Event()

        self._cond = threading.Condition()
        self._turn_id = 0
        self._pending = 0

        self._text_queue: queue.Queue[tuple[int, str] | None] = queue.Queue()
        self._audio_queue: queue.Queue[tuple[int, bytes | None, str] | None] = queue.Queue()

        self._synth_thread = threading.Thread(target=self._synth_loop, daemon=True)
        self._play_thread = threading.Thread(target=self._play_loop, daemon=True)
        self._synth_thread.start()
        self._play_thread.start()

        self._barge_listener: pynput_keyboard.Listener | None = None
        if settings.interrupt_hotkey:
            self._start_barge_in_listener(settings.interrupt_hotkey.lower())

    @property
    def is_speaking(self) -> bool:
        with self._cond:
            return self._speaking_event.is_set() or self._pending > 0

    def _start_barge_in_listener(self, target_key: str) -> None:
        def on_press(key: pynput_keyboard.Key | pynput_keyboard.KeyCode) -> None:
            name = (
                key.char.lower()
                if isinstance(key, pynput_keyboard.KeyCode) and key.char
                else str(getattr(key, "name", "")).lower()
            )
            if name == target_key and self.is_speaking:
                logger.info("Barge-in triggered via [%s]", target_key.upper())
                self.interrupt()

        try:
            self._barge_listener = pynput_keyboard.Listener(on_press=on_press)
            self._barge_listener.daemon = True
            self._barge_listener.start()
        except Exception as exc:
            logger.warning("Could not start barge-in hotkey listener: %s", exc)

    def reset_for_turn(self) -> None:
        with self._cond:
            self._turn_id += 1
            self._interrupt_event.clear()

    def enqueue(self, sentence: str) -> None:
        if not self.enabled or self._stop_event.is_set() or self._interrupt_event.is_set():
            return
        clean = clean_text_for_speech(sentence)
        if not clean:
            return
        with self._cond:
            tid = self._turn_id
            self._pending += 1
        self._text_queue.put((tid, clean))

    def speak(self, raw_text: str, stop_event: threading.Event | None = None) -> None:
        self.reset_for_turn()
        self.enqueue(raw_text)
        self.wait_until_done()

    def wait_until_done(self) -> None:
        with self._cond:
            while not self._stop_event.is_set() and (self._pending > 0 or self._speaking_event.is_set()):
                self._cond.wait(timeout=0.08)

    def _decrement_pending(self, count: int = 1) -> None:
        with self._cond:
            self._pending = max(0, self._pending - count)
            self._cond.notify_all()

    def interrupt(self) -> None:
        with self._cond:
            self._turn_id += 1
            self._interrupt_event.set()

        drained = 0
        for q in (self._text_queue, self._audio_queue):
            while True:
                try:
                    item = q.get_nowait()
                    if item is not None:
                        drained += 1
                except queue.Empty:
                    break

        if drained:
            self._decrement_pending(drained)

        try:
            sd.stop()
        except Exception:
            pass

    def close(self) -> None:
        self.interrupt()
        self._text_queue.put(None)
        self._audio_queue.put(None)
        if self._barge_listener:
            self._barge_listener.stop()

    def _synth_loop(self) -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            while not self._stop_event.is_set():
                try:
                    item = self._text_queue.get(timeout=0.1)
                except queue.Empty:
                    continue
                if item is None:
                    break

                tid, sentence = item
                handed_off = False
                try:
                    with self._cond:
                        if tid != self._turn_id or self._interrupt_event.is_set():
                            continue

                    mp3_bytes: bytes | None = None
                    try:
                        mp3_bytes = loop.run_until_complete(self._generate_edge_tts_mp3(sentence))
                    except Exception as exc:
                        logger.warning("Edge-TTS failed after retry (%s)", exc)

                    with self._cond:
                        if tid != self._turn_id or self._interrupt_event.is_set():
                            continue

                    self._audio_queue.put((tid, mp3_bytes, sentence))
                    handed_off = True
                finally:
                    if not handed_off:
                        self._decrement_pending(1)
        finally:
            loop.close()

    def _play_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                item = self._audio_queue.get(timeout=0.1)
            except queue.Empty:
                continue
            if item is None:
                break

            tid, mp3_bytes, sentence = item
            try:
                with self._cond:
                    if tid != self._turn_id or self._interrupt_event.is_set():
                        continue

                self._speaking_event.set()
                if mp3_bytes:
                    self._play_audio_bytes(mp3_bytes, tid)
                elif not re.search(r"[\u0600-\u06FF]", sentence):
                    self._speak_local_fallback(sentence)
            except Exception as exc:
                logger.warning("Audio playback error: %s", exc)
            finally:
                self._speaking_event.clear()
                self._decrement_pending(1)

    async def _generate_edge_tts_mp3(self, text: str) -> bytes:
        has_arabic = bool(re.search(r"[\u0600-\u06FF]", text))
        voice = self.settings.tts_arabic_voice if has_arabic else self.settings.tts_voice
        rate = self.settings.tts_rate if re.match(r"^[+-]\d+%$", self.settings.tts_rate) else "+0%"

        last_err: Exception | None = None
        for attempt in range(2):
            try:
                communicate = edge_tts.Communicate(text=text, voice=voice, rate=rate)
                chunks: list[bytes] = []
                async for chunk in communicate.stream():
                    if chunk["type"] == "audio":
                        chunks.append(chunk["data"])
                if chunks:
                    return b"".join(chunks)
                last_err = RuntimeError("Edge-TTS returned zero audio bytes.")
            except Exception as exc:
                last_err = exc
            await asyncio.sleep(0.25 * (attempt + 1))

        raise last_err or RuntimeError("Edge-TTS failed.")

    def _play_audio_bytes(self, audio_bytes: bytes, tid: int) -> None:
        data, samplerate = sf.read(io.BytesIO(audio_bytes), dtype="float32")
        sd.play(data, samplerate)
        duration = len(data) / float(samplerate)
        deadline = time.monotonic() + duration + 0.06
        while time.monotonic() < deadline:
            with self._cond:
                cancelled = tid != self._turn_id or self._interrupt_event.is_set()
            if self._stop_event.is_set() or cancelled:
                sd.stop()
                return
            time.sleep(0.025)
        sd.wait()

    def _speak_local_fallback(self, text: str) -> None:
        try:
            import pyttsx3

            engine = pyttsx3.init()
            engine.setProperty("rate", 185)
            engine.say(text)
            engine.runAndWait()
        except Exception as exc:
            logger.error("Local pyttsx3 fallback failed: %s", exc)