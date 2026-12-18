"""Allowlisted, safe desktop actions: apps, close apps, fuzzy file opener, web/YouTube search, memory, timers, media."""

from __future__ import annotations

import ctypes
import datetime
import difflib
import json
import logging
import os
import platform
import shutil
import subprocess
import threading
import webbrowser
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable
from urllib.parse import quote_plus, urlparse

import pyperclip

logger = logging.getLogger(__name__)

ALLOWED_APPS: dict[str, dict[str, list[list[str]]]] = {
    "vscode": {
        "Windows": [["code.cmd"], ["code"]],
        "Darwin": [["open", "-a", "Visual Studio Code"]],
        "Linux": [["code"]],
    },
    "notepad": {
        "Windows": [["notepad.exe"]],
        "Darwin": [["open", "-a", "TextEdit"]],
        "Linux": [["gedit"], ["kate"], ["mousepad"]],
    },
    "calculator": {
        "Windows": [["calc.exe"]],
        "Darwin": [["open", "-a", "Calculator"]],
        "Linux": [["gnome-calculator"], ["kcalc"]],
    },
    "terminal": {
        "Windows": [["wt.exe"], ["powershell.exe"]],
        "Darwin": [["open", "-a", "Terminal"]],
        "Linux": [["gnome-terminal"], ["konsole"], ["x-terminal-emulator"]],
    },
    "browser": {
        "Windows": [["brave.exe"], ["msedge.exe"], ["chrome.exe"]],
        "Darwin": [["open", "-a", "Brave Browser"], ["open", "-a", "Safari"]],
        "Linux": [["brave-browser"], ["google-chrome"], ["firefox"]],
    },
    "file_explorer": {
        "Windows": [["explorer.exe"]],
        "Darwin": [["open", "."]],
        "Linux": [["xdg-open", "."]],
    },
    "spotify": {
        "Windows": [["spotify.exe"]],
        "Darwin": [["open", "-a", "Spotify"]],
        "Linux": [["spotify"]],
    },
    "discord": {
        "Windows": [["discord.exe"]],
        "Darwin": [["open", "-a", "Discord"]],
        "Linux": [["discord"]],
    },
}

CLOSEABLE_WINDOWS_IMAGES: dict[str, list[str]] = {
    "notepad": ["notepad.exe"],
    "calculator": ["CalculatorApp.exe", "calc.exe"],
    "spotify": ["Spotify.exe"],
    "discord": ["Discord.exe"],
    "browser": ["brave.exe", "msedge.exe", "chrome.exe"],
    "vscode": ["Code.exe"],
}

ALLOWED_UTILITIES: dict[str, dict[str, list[list[str]]]] = {
    "settings": {
        "Windows": [["explorer.exe", "ms-settings:"]],
        "Darwin": [["open", "x-apple.systempreferences:"]],
        "Linux": [["gnome-control-center"]],
    },
    "task_manager": {
        "Windows": [["taskmgr.exe"]],
        "Darwin": [["open", "-a", "Activity Monitor"]],
        "Linux": [["gnome-system-monitor"], ["ksysguard"]],
    },
    "snipping_tool": {
        "Windows": [["explorer.exe", "ms-screenclip:"]],
        "Darwin": [["open", "-a", "Screenshot"]],
        "Linux": [["gnome-screenshot", "-i"]],
    },
}

APP_ALIASES: dict[str, str] = {
    "vs code": "vscode",
    "visual studio code": "vscode",
    "code": "vscode",
    "calc": "calculator",
    "cmd": "terminal",
    "powershell": "terminal",
    "windows terminal": "terminal",
    "explorer": "file_explorer",
    "file explorer": "file_explorer",
    "files": "file_explorer",
    "brave": "browser",
    "chrome": "browser",
    "edge": "browser",
}

ALLOWED_URL_SCHEMES = {"http", "https"}

SAFE_OPEN_EXTENSIONS = {
    ".txt", ".md", ".pdf", ".doc", ".docx", ".xls", ".xlsx", ".ppt", ".pptx", ".csv",
    ".png", ".jpg", ".jpeg", ".webp", ".gif", ".mp3", ".wav", ".mp4", ".mkv",
    ".json", ".py", ".cs", ".ts", ".tsx", ".js", ".jsx", ".html", ".css",
}

SKIP_SEARCH_DIRS = {".git", ".venv", "venv", "node_modules", "__pycache__", "bin", "obj"}

WIN_MEDIA_VK: dict[str, int] = {
    "play_pause": 0xB3,
    "next": 0xB0,
    "previous": 0xB1,
    "stop": 0xB2,
    "mute": 0xAD,
    "volume_down": 0xAE,
    "volume_up": 0xAF,
}

TOOL_SPECS: list[dict[str, Any]] = [
    {
        "name": "open_application",
        "description": (
            "Launch an allowlisted desktop application. "
            f"Supported apps: {', '.join(sorted(ALLOWED_APPS.keys()))}."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "app_name": {
                    "type": "string",
                    "description": "Canonical name of the app to open (e.g. 'vscode', 'calculator', 'browser').",
                }
            },
            "required": ["app_name"],
        },
    },
    {
        "name": "close_application",
        "description": (
            "Safely close an open allowlisted application window. "
            "Supported: file_explorer, notepad, calculator, spotify, discord, browser, vscode."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "app_name": {
                    "type": "string",
                    "description": "Name of the app to close (e.g. 'file_explorer', 'notepad', 'calculator').",
                }
            },
            "required": ["app_name"],
        },
    },
    {
        "name": "open_url",
        "description": "Open a safe http or https URL in the user's default web browser.",
        "parameters": {
            "type": "object",
            "properties": {
                "url": {
                    "type": "string",
                    "description": "Full http:// or https:// URL to open (e.g. 'https://github.com').",
                }
            },
            "required": ["url"],
        },
    },
    {
        "name": "search_youtube",
        "description": "Search YouTube in the browser for a song, video, tutorial, or channel.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "The song, video, or topic to search on YouTube.",
                }
            },
            "required": ["query"],
        },
    },
    {
        "name": "search_web",
        "description": "Open a Google web search in the browser for the given query.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "The search query.",
                }
            },
            "required": ["query"],
        },
    },
    {
        "name": "find_and_open_file",
        "description": (
            "Search the user's Desktop, Documents, and Downloads folders for a document, image, "
            "code, or media file by name (supports fuzzy matching) and open it."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "filename": {
                    "type": "string",
                    "description": "Approximate or exact filename to find (e.g. 'nova.docx' or 'resume').",
                }
            },
            "required": ["filename"],
        },
    },
    {
        "name": "open_system_utility",
        "description": (
            "Open an allowlisted OS utility. "
            f"Supported utilities: {', '.join(sorted(ALLOWED_UTILITIES.keys()))}."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "utility_name": {
                    "type": "string",
                    "description": "Name of the utility ('settings', 'task_manager', or 'snipping_tool').",
                }
            },
            "required": ["utility_name"],
        },
    },
    {
        "name": "get_system_info",
        "description": "Get the current local date, time, and operating system summary.",
        "parameters": {"type": "object", "properties": {}, "required": []},
    },
    {
        "name": "read_clipboard",
        "description": "Read the current text copied to the user's clipboard (e.g. code, errors, or notes).",
        "parameters": {"type": "object", "properties": {}, "required": []},
    },
    {
        "name": "write_clipboard",
        "description": "Copy short text or a code snippet onto the user's clipboard.",
        "parameters": {
            "type": "object",
            "properties": {
                "text": {"type": "string", "description": "The text to place on the clipboard."}
            },
            "required": ["text"],
        },
    },
    {
        "name": "set_timer",
        "description": "Start a background countdown timer that speaks an alert when finished.",
        "parameters": {
            "type": "object",
            "properties": {
                "seconds": {
                    "type": "integer",
                    "description": "Total duration in seconds (e.g. 300 for 5 minutes).",
                },
                "label": {
                    "type": "string",
                    "description": "Short label for what the timer is for (e.g. 'focus session').",
                },
            },
            "required": ["seconds"],
        },
    },
    {
        "name": "media_control",
        "description": (
            "Control system media playback or volume. "
            "Supported actions: play_pause, next, previous, stop, mute, volume_up, volume_down."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "description": "One of: play_pause, next, previous, stop, mute, volume_up, volume_down.",
                },
                "steps": {
                    "type": "integer",
                    "description": "For volume_up/volume_down, number of steps (1-15, default 3).",
                },
            },
            "required": ["action"],
        },
    },
    {
        "name": "save_note",
        "description": "Append a timestamped note or to-do item to the user's local notes file.",
        "parameters": {
            "type": "object",
            "properties": {
                "content": {"type": "string", "description": "The note text to save."}
            },
            "required": ["content"],
        },
    },
    {
        "name": "read_notes",
        "description": "Read the user's most recent saved notes from the local notes file.",
        "parameters": {
            "type": "object",
            "properties": {
                "limit": {
                    "type": "integer",
                    "description": "Maximum number of recent lines to return (default 10).",
                }
            },
            "required": [],
        },
    },
    {
        "name": "remember_fact",
        "description": "Save a persistent personal fact or preference to remember across future restarts.",
        "parameters": {
            "type": "object",
            "properties": {
                "key": {"type": "string", "description": "Short topic key (e.g. 'favorite_editor', 'project_name')."},
                "value": {"type": "string", "description": "The fact to remember."},
            },
            "required": ["key", "value"],
        },
    },
    {
        "name": "recall_memory",
        "description": "Retrieve all saved persistent facts and preferences remembered from past sessions.",
        "parameters": {"type": "object", "properties": {}, "required": []},
    },
]


@dataclass(frozen=True)
class ToolResult:
    ok: bool
    message: str
    data: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {"ok": self.ok, "message": self.message, "data": self.data}


def _resolve_windows_extra_paths(executable: str) -> str | None:
    if platform.system() != "Windows":
        return None
    local_app_data = os.environ.get("LOCALAPPDATA", "")
    program_files = os.environ.get("ProgramFiles", "")
    candidates = {
        "code.cmd": [os.path.join(local_app_data, "Programs", "Microsoft VS Code", "bin", "code.cmd")],
        "brave.exe": [
            os.path.join(program_files, "BraveSoftware", "Brave-Browser", "Application", "brave.exe"),
            os.path.join(local_app_data, "BraveSoftware", "Brave-Browser", "Application", "brave.exe"),
        ],
        "chrome.exe": [os.path.join(program_files, "Google", "Chrome", "Application", "chrome.exe")],
        "spotify.exe": [os.path.join(os.environ.get("APPDATA", ""), "Spotify", "Spotify.exe")],
    }
    for path in candidates.get(executable.lower(), []):
        if path and os.path.isfile(path):
            return path
    return None


def _launch_candidate_commands(candidates: list[list[str]]) -> tuple[bool, str]:
    for cmd in candidates:
        exe = cmd[0]
        resolved = shutil.which(exe) or _resolve_windows_extra_paths(exe)
        if not resolved:
            continue

        launch_cmd = [resolved, *cmd[1:]]
        creation_flags = (
            subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP
            if platform.system() == "Windows"
            else 0
        )
        subprocess.Popen(
            launch_cmd,
            shell=False,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=creation_flags,
        )
        return True, resolved
    return False, ""


def _close_windows_file_explorer_windows() -> int:
    """Close open File Explorer folder windows cleanly via WM_CLOSE without touching the taskbar."""
    user32 = ctypes.windll.user32
    WM_CLOSE = 0x0010
    closed = 0

    EnumWindowsProc = ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)
    buf = ctypes.create_unicode_buffer(256)

    def _callback(hwnd: int, _lparam: int) -> bool:
        nonlocal closed
        if user32.IsWindowVisible(hwnd):
            user32.GetClassNameW(hwnd, buf, 256)
            if buf.value in ("CabinetWClass", "ExploreWClass"):
                user32.PostMessageW(hwnd, WM_CLOSE, 0, 0)
                closed += 1
        return True

    user32.EnumWindows(EnumWindowsProc(_callback), 0)
    return closed


class ActionRegistry:
    """Executes only strictly allowlisted tools with audit logging."""

    def __init__(
        self,
        notes_file: str = "notes.md",
        memory_file: str = "memory.json",
        on_timer_done: Callable[[str], None] | None = None,
    ) -> None:
        self._os_name = platform.system()
        self._notes_path = Path(notes_file)
        self._memory_path = Path(memory_file)
        self._on_timer_done = on_timer_done
        self._active_timers: list[threading.Timer] = []

    def cancel_all_timers(self) -> None:
        for t in self._active_timers:
            t.cancel()
        self._active_timers.clear()

    def execute(self, tool_name: str, arguments: dict[str, Any] | None) -> dict[str, Any]:
        args = arguments if isinstance(arguments, dict) else {}
        logger.info("TOOL AUDIT | requested=%s | args=%s", tool_name, args)

        handlers = {
            "open_application": self._open_application,
            "close_application": self._close_application,
            "open_url": self._open_url,
            "search_youtube": self._search_youtube,
            "search_web": self._search_web,
            "find_and_open_file": self._find_and_open_file,
            "open_system_utility": self._open_system_utility,
            "get_system_info": self._get_system_info,
            "read_clipboard": self._read_clipboard,
            "write_clipboard": self._write_clipboard,
            "set_timer": self._set_timer,
            "media_control": self._media_control,
            "save_note": self._save_note,
            "read_notes": self._read_notes,
            "remember_fact": self._remember_fact,
            "recall_memory": self._recall_memory,
        }
        handler = handlers.get(tool_name)
        if handler is None:
            result = ToolResult(ok=False, message=f"Blocked: '{tool_name}' is not allowlisted.", data={})
            logger.warning("TOOL BLOCKED | unknown tool=%s", tool_name)
            return result.to_dict()

        try:
            result = handler(args)
        except Exception as exc:
            logger.exception("TOOL ERROR | tool=%s | err=%s", tool_name, exc)
            result = ToolResult(ok=False, message=f"Action failed safely: {exc}", data={})

        logger.info("TOOL RESULT | tool=%s | ok=%s | msg=%s", tool_name, result.ok, result.message)
        return result.to_dict()

    def _open_application(self, args: dict[str, Any]) -> ToolResult:
        raw_name = str(args.get("app_name", "")).strip().lower()
        canonical = APP_ALIASES.get(raw_name, raw_name)
        if canonical not in ALLOWED_APPS:
            allowed = ", ".join(sorted(ALLOWED_APPS.keys()))
            return ToolResult(ok=False, message=f"'{raw_name}' is not allowlisted. Allowed: {allowed}.", data={})

        launched, resolved = _launch_candidate_commands(ALLOWED_APPS[canonical].get(self._os_name, []))
        if not launched:
            return ToolResult(ok=False, message=f"Could not find '{canonical}' on {self._os_name}.", data={})
        return ToolResult(ok=True, message=f"Opened {canonical}.", data={"executable": resolved})

    def _close_application(self, args: dict[str, Any]) -> ToolResult:
        raw_name = str(args.get("app_name", "")).strip().lower()
        canonical = APP_ALIASES.get(raw_name, raw_name)
        if self._os_name != "Windows":
            return ToolResult(ok=False, message="Closing apps is currently implemented for Windows.", data={})

        if canonical == "file_explorer":
            count = _close_windows_file_explorer_windows()
            if count == 0:
                return ToolResult(ok=True, message="No File Explorer windows were open.", data={"closed": 0})
            return ToolResult(ok=True, message=f"Closed {count} File Explorer window(s).", data={"closed": count})

        images = CLOSEABLE_WINDOWS_IMAGES.get(canonical)
        if not images:
            return ToolResult(ok=False, message=f"Closing '{raw_name}' is not allowlisted.", data={})

        closed_any = False
        for img in images:
            res = subprocess.run(
                ["taskkill", "/IM", img],
                shell=False,
                capture_output=True,
                text=True,
            )
            if res.returncode == 0:
                closed_any = True

        if not closed_any:
            return ToolResult(ok=False, message=f"'{canonical}' does not appear to be running.", data={})
        return ToolResult(ok=True, message=f"Closed {canonical}.", data={"app": canonical})

    def _open_url(self, args: dict[str, Any]) -> ToolResult:
        raw_url = str(args.get("url", "")).strip()
        if not raw_url:
            return ToolResult(ok=False, message="No URL provided.", data={})
        if "://" not in raw_url and "." in raw_url and " " not in raw_url:
            raw_url = f"https://{raw_url}"

        parsed = urlparse(raw_url)
        if parsed.scheme.lower() not in ALLOWED_URL_SCHEMES:
            return ToolResult(ok=False, message=f"Blocked unsafe URL scheme '{parsed.scheme}'.", data={})
        if not parsed.netloc or any(ch in raw_url for ch in ("\n", "\r", "\t", " ")):
            return ToolResult(ok=False, message="Malformed URL.", data={})

        if not webbrowser.open(raw_url, new=2):
            return ToolResult(ok=False, message="Could not open browser.", data={})
        return ToolResult(ok=True, message=f"Opened {raw_url}.", data={"url": raw_url})

    def _search_youtube(self, args: dict[str, Any]) -> ToolResult:
        query = str(args.get("query", "")).strip()
        if not query:
            return ToolResult(ok=False, message="No YouTube search query provided.", data={})
        url = f"https://www.youtube.com/results?search_query={quote_plus(query)}"
        webbrowser.open(url, new=2)
        return ToolResult(ok=True, message=f"Opened YouTube search for '{query}'.", data={"url": url})

    def _search_web(self, args: dict[str, Any]) -> ToolResult:
        query = str(args.get("query", "")).strip()
        if not query:
            return ToolResult(ok=False, message="No web search query provided.", data={})
        url = f"https://www.google.com/search?q={quote_plus(query)}"
        webbrowser.open(url, new=2)
        return ToolResult(ok=True, message=f"Opened web search for '{query}'.", data={"url": url})

    def _find_and_open_file(self, args: dict[str, Any]) -> ToolResult:
        query = str(args.get("filename", "")).strip().lower()
        if not query:
            return ToolResult(ok=False, message="No filename provided.", data={})

        home = Path.home()
        search_roots = [
            home / "Desktop",
            home / "Documents",
            home / "Downloads",
            home / "OneDrive" / "Desktop",
            home / "OneDrive" / "Documents",
        ]
        seen_roots: set[Path] = set()
        best_score = 0.0
        best_path: Path | None = None
        query_stem = Path(query).stem

        for root in search_roots:
            if not root.exists():
                continue
            resolved_root = root.resolve()
            if resolved_root in seen_roots:
                continue
            seen_roots.add(resolved_root)

            root_depth = len(resolved_root.parts)
            for dirpath, dirnames, filenames in os.walk(resolved_root):
                current = Path(dirpath)
                if len(current.parts) - root_depth >= 3:
                    dirnames[:] = []
                else:
                    dirnames[:] = [d for d in dirnames if not d.startswith(".") and d not in SKIP_SEARCH_DIRS]

                for fname in filenames:
                    p = current / fname
                    if p.suffix.lower() not in SAFE_OPEN_EXTENSIONS:
                        continue
                    low_name = fname.lower()
                    low_stem = p.stem.lower()
                    if low_name == query or low_stem == query_stem:
                        score = 1.0
                    elif query_stem and query_stem in low_stem:
                        score = 0.88
                    else:
                        score = max(
                            difflib.SequenceMatcher(None, query, low_name).ratio(),
                            difflib.SequenceMatcher(None, query_stem, low_stem).ratio(),
                        )
                    if score > best_score:
                        best_score = score
                        best_path = p

        if best_path is None or best_score < 0.62:
            return ToolResult(
                ok=False,
                message=f"Could not find a safe file matching '{query}' in Desktop, Documents, or Downloads.",
                data={},
            )

        if self._os_name == "Windows":
            os.startfile(str(best_path))  # type: ignore[attr-defined]
        else:
            webbrowser.open(best_path.as_uri())

        return ToolResult(
            ok=True,
            message=f"Opened {best_path.name}.",
            data={"path": str(best_path), "match_score": round(best_score, 2)},
        )

    def _open_system_utility(self, args: dict[str, Any]) -> ToolResult:
        util = str(args.get("utility_name", "")).strip().lower().replace(" ", "_")
        if util not in ALLOWED_UTILITIES:
            allowed = ", ".join(sorted(ALLOWED_UTILITIES.keys()))
            return ToolResult(ok=False, message=f"'{util}' is not allowlisted. Allowed: {allowed}.", data={})

        launched, resolved = _launch_candidate_commands(ALLOWED_UTILITIES[util].get(self._os_name, []))
        if not launched:
            return ToolResult(ok=False, message=f"Utility '{util}' unavailable on {self._os_name}.", data={})
        return ToolResult(ok=True, message=f"Opened {util.replace('_', ' ')}.", data={"executable": resolved})

    def _get_system_info(self, _args: dict[str, Any]) -> ToolResult:
        now = datetime.datetime.now().astimezone()
        return ToolResult(
            ok=True,
            message="Retrieved current local time and system info.",
            data={
                "date": now.strftime("%A, %B %d, %Y"),
                "time": now.strftime("%I:%M %p %Z"),
                "os": f"{platform.system()} {platform.release()}",
            },
        )

    def _read_clipboard(self, _args: dict[str, Any]) -> ToolResult:
        text = pyperclip.paste() or ""
        if not text.strip():
            return ToolResult(ok=True, message="Clipboard is currently empty.", data={"text": ""})
        return ToolResult(
            ok=True,
            message="Read clipboard content.",
            data={"text": text[:4000], "truncated": len(text) > 4000},
        )

    def _write_clipboard(self, args: dict[str, Any]) -> ToolResult:
        text = str(args.get("text", ""))
        if not text:
            return ToolResult(ok=False, message="Nothing to copy.", data={})
        pyperclip.copy(text)
        return ToolResult(ok=True, message="Copied to clipboard.", data={"length": len(text)})

    def _set_timer(self, args: dict[str, Any]) -> ToolResult:
        seconds = int(args.get("seconds", 0))
        label = str(args.get("label", "Timer")).strip() or "Timer"
        if seconds <= 0 or seconds > 86400:
            return ToolResult(ok=False, message="Timer must be between 1 second and 24 hours.", data={})

        def _fire() -> None:
            msg = f"Time is up for your {label} timer."
            logger.info("TIMER FINISHED | %s", msg)
            if self._on_timer_done:
                self._on_timer_done(msg)

        timer = threading.Timer(seconds, _fire)
        timer.daemon = True
        timer.start()
        self._active_timers.append(timer)
        return ToolResult(
            ok=True,
            message=f"Started a {seconds}-second timer labeled '{label}'.",
            data={"seconds": seconds, "label": label},
        )

    def _media_control(self, args: dict[str, Any]) -> ToolResult:
        action = str(args.get("action", "")).strip().lower()
        steps = max(1, min(int(args.get("steps", 3) or 3), 15))
        if action not in WIN_MEDIA_VK:
            return ToolResult(ok=False, message=f"Unsupported media action '{action}'.", data={})
        if self._os_name != "Windows":
            return ToolResult(ok=False, message="Media keys are currently implemented for Windows.", data={})

        vk = WIN_MEDIA_VK[action]
        repeat = steps if action in ("volume_up", "volume_down") else 1
        user32 = ctypes.windll.user32
        for _ in range(repeat):
            user32.keybd_event(vk, 0, 0, 0)
            user32.keybd_event(vk, 0, 2, 0)
        return ToolResult(ok=True, message=f"Executed media control: {action}.", data={"action": action})

    def _save_note(self, args: dict[str, Any]) -> ToolResult:
        content = str(args.get("content", "")).strip()
        if not content:
            return ToolResult(ok=False, message="Note content was empty.", data={})
        stamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
        with self._notes_path.open("a", encoding="utf-8") as f:
            f.write(f"- [{stamp}] {content}\n")
        return ToolResult(ok=True, message="Saved note.", data={"file": str(self._notes_path)})

    def _read_notes(self, args: dict[str, Any]) -> ToolResult:
        limit = max(1, min(int(args.get("limit", 10) or 10), 50))
        if not self._notes_path.exists():
            return ToolResult(ok=True, message="You have no saved notes yet.", data={"notes": []})
        lines = [ln.strip() for ln in self._notes_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        recent = lines[-limit:]
        return ToolResult(ok=True, message=f"Found {len(recent)} recent notes.", data={"notes": recent})

    def _load_memory_dict(self) -> dict[str, str]:
        if not self._memory_path.exists():
            return {}
        try:
            data = json.loads(self._memory_path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}

    def _remember_fact(self, args: dict[str, Any]) -> ToolResult:
        key = str(args.get("key", "")).strip()
        value = str(args.get("value", "")).strip()
        if not key or not value:
            return ToolResult(ok=False, message="Both key and value are required.", data={})
        mem = self._load_memory_dict()
        mem[key] = value
        self._memory_path.write_text(json.dumps(mem, ensure_ascii=False, indent=2), encoding="utf-8")
        return ToolResult(ok=True, message=f"Remembered {key}.", data={"key": key, "value": value})

    def _recall_memory(self, _args: dict[str, Any]) -> ToolResult:
        mem = self._load_memory_dict()
        if not mem:
            return ToolResult(ok=True, message="No saved memories yet.", data={"memory": {}})
        return ToolResult(ok=True, message=f"Loaded {len(mem)} remembered facts.", data={"memory": mem})