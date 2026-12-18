"""On-demand desktop screen vision capture and intent detection."""

from __future__ import annotations

import base64
import io
import logging
import re
from dataclasses import dataclass

import mss
from PIL import Image

logger = logging.getLogger(__name__)

# Patterns that signal the user is referring to something currently visible on screen.
SCREEN_TRIGGER_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(my screen|on screen|on the screen|screenshot|capture screen)\b", re.I),
    re.compile(r"\b(look at|see|check|inspect|read)\s+(this|that|my)\b", re.I),
    re.compile(r"\bhow\s+(do i|to|can i)\s+(create|build|make|design|recreate|clone|code)\s+(this|that)\b", re.I),
    re.compile(r"\b(what('?s| is)|explain|fix|debug|solve|review)\s+(this|that)\s*(error|bug|exception|warning|code|ui|layout|design|page|window|screen|diagram|chart|message)?\b", re.I),
    re.compile(r"\b(this|that)\s+(error|traceback|exception|window|dialog|popup|button|menu|website|app|code|ui|interface)\b", re.I),
    re.compile(r"\bwhat am i looking at\b", re.I),
    re.compile(r"\bwhat('?s| is) happening (here|on my)\b", re.I),
)


@dataclass(frozen=True)
class ScreenCaptureResult:
    jpeg_bytes: bytes
    base64_str: str
    width: int
    height: int
    original_size: tuple[int, int]
    size_kb: float


def should_capture_screen(user_text: str) -> bool:
    """Return True only when the user's utterance implies screen context."""
    cleaned = user_text.strip()
    if not cleaned:
        return False

    for pattern in SCREEN_TRIGGER_PATTERNS:
        match = pattern.search(cleaned)
        if match:
            logger.info("Screen vision triggered by phrase: %r", match.group(0))
            return True
    return False


def capture_screen(
    max_dim: int = 1600,
    jpeg_quality: int = 80,
    monitor_index: int = 1,
) -> ScreenCaptureResult:
    """Capture the target monitor, downscale smartly for readability/latency, and return JPEG data."""
    with mss.mss() as sct:
        monitors = sct.monitors
        # monitors[0] is the virtual bounding box of all monitors; monitors[1] is primary.
        if monitor_index < 0 or monitor_index >= len(monitors):
            logger.warning(
                "Monitor index %d out of range (available: 0..%d). Falling back to primary monitor 1.",
                monitor_index,
                len(monitors) - 1,
            )
            monitor_index = 1 if len(monitors) > 1 else 0

        monitor = monitors[monitor_index]
        raw = sct.grab(monitor)

    image = Image.frombytes("RGB", raw.size, raw.bgra, "raw", "BGRX")
    original_size = image.size

    if max(image.size) > max_dim:
        image.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)

    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=jpeg_quality, optimize=True)
    jpeg_bytes = buffer.getvalue()
    b64_str = base64.b64encode(jpeg_bytes).decode("ascii")
    size_kb = len(jpeg_bytes) / 1024.0

    logger.info(
        "Captured monitor %d: %dx%d -> %dx%d (%.1f KB JPEG)",
        monitor_index,
        original_size[0],
        original_size[1],
        image.width,
        image.height,
        size_kb,
    )
    return ScreenCaptureResult(
        jpeg_bytes=jpeg_bytes,
        base64_str=b64_str,
        width=image.width,
        height=image.height,
        original_size=original_size,
        size_kb=size_kb,
    )