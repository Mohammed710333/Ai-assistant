"""Minimalist dark-navy desktop app UI + floating mini pill + Windows system tray + Settings modal."""

from __future__ import annotations

import datetime
import queue
import threading
import tkinter as tk
from tkinter import messagebox, ttk
from typing import Any, Callable

from PIL import Image, ImageDraw
import pystray

from config import Settings, get_app_dir

BG_MAIN = "#0B1120"
BG_SURFACE = "#0F172A"
BG_CARD = "#1E293B"
BG_HOVER = "#334155"
BORDER = "#1E293B"
TEXT_PRIMARY = "#F8FAFC"
TEXT_MUTED = "#94A3B8"
ACCENT = "#38BDF8"
DANGER = "#EF4444"

STATE_COLORS: dict[str, str] = {
    "Idle": "#64748B",
    "Listening": "#10B981",
    "Recording": "#EF4444",
    "Thinking": "#F59E0B",
    "Speaking": "#38BDF8",
}


def _create_tray_icon_image(dot_color: str = ACCENT) -> Image.Image:
    img = Image.new("RGBA", (64, 64), (11, 17, 32, 255))
    draw = ImageDraw.Draw(img)
    draw.rounded_rectangle((4, 4, 60, 60), radius=14, fill=(15, 23, 42, 255), outline=(56, 189, 248, 255), width=3)
    draw.ellipse((18, 18, 46, 46), fill=dot_color)
    return img


class AssistantUI:
    """Full desktop application window with mini floating pill and system tray."""

    def __init__(
        self,
        settings: Settings,
        initial_badge: str,
        on_send_text: Callable[[str], None],
        on_toggle_mode: Callable[[], str],
        on_set_language: Callable[[str], str],
        on_get_language: Callable[[], str],
        on_toggle_mute: Callable[[], bool],
        on_clear_history: Callable[[], None],
        on_stop_speaking: Callable[[], None],
        on_save_settings: Callable[[dict[str, str]], None],
        on_list_devices: Callable[[], list[tuple[int, str, int]]],
        on_quit: Callable[[], None],
    ) -> None:
        self._settings = settings
        self._on_send_text = on_send_text
        self._on_toggle_mode = on_toggle_mode
        self._on_set_language = on_set_language
        self._on_get_language = on_get_language
        self._on_toggle_mute = on_toggle_mute
        self._on_clear_history = on_clear_history
        self._on_stop_speaking = on_stop_speaking
        self._on_save_settings = on_save_settings
        self._on_list_devices = on_list_devices
        self._on_quit = on_quit

        self._events: queue.Queue[tuple[str, Any]] = queue.Queue()
        self._closed = False
        self._pill_visible = False
        self._drag_offset = (0, 0)
        self._muted = not settings.tts_enabled
        self._settings_win: tk.Toplevel | None = None

        self._root = tk.Tk()
        self._root.title("Voice Assistant")
        self._root.geometry("540x660")
        self._root.minsize(420, 480)
        self._root.configure(bg=BG_MAIN)
        self._root.protocol("WM_DELETE_WINDOW", self._minimize_to_pill)

        icon_path = get_app_dir() / "app_icon.ico"
        if icon_path.exists():
            try:
                self._root.iconbitmap(str(icon_path))
            except Exception:
                pass

        self._build_main_window(initial_badge)
        self._build_floating_pill(initial_badge)
        self._tray = self._build_tray()
        threading.Thread(target=self._tray.run, daemon=True).start()

    # ── Main Desktop Window ──────────────────────────────────────────────────

    def _build_main_window(self, initial_badge: str) -> None:
        # Clean single-row header
        header = tk.Frame(self._root, bg=BG_SURFACE, padx=16, pady=12)
        header.pack(fill="x")

        left = tk.Frame(header, bg=BG_SURFACE)
        left.pack(side="left", fill="x", expand=True)

        self._main_dot_canvas = tk.Canvas(left, width=12, height=12, bg=BG_SURFACE, highlightthickness=0)
        self._main_dot = self._main_dot_canvas.create_oval(1, 1, 11, 11, fill="#64748B", outline="")
        self._main_dot_canvas.pack(side="left", padx=(0, 10))

        self._main_state_lbl = tk.Label(
            left, text="Idle", fg=TEXT_PRIMARY, bg=BG_SURFACE, font=("Segoe UI", 11, "bold")
        )
        self._main_state_lbl.pack(side="left")

        self._main_badge_lbl = tk.Label(
            left,
            text=initial_badge,
            fg=ACCENT,
            bg=BG_CARD,
            font=("Segoe UI", 8, "bold"),
            padx=8,
            pady=2,
        )
        self._main_badge_lbl.pack(side="left", padx=(10, 0))

        right = tk.Frame(header, bg=BG_SURFACE)
        right.pack(side="right")

        self._make_btn(right, "Mini Pill", self._minimize_to_pill, bg=BG_CARD).pack(side="left", padx=(0, 6))
        self._make_btn(right, "Settings", self._open_settings_dialog, bg=BG_CARD).pack(side="left")

        tk.Frame(self._root, bg=BORDER, height=1).pack(fill="x")

        # Scrollable conversation area
        chat_wrap = tk.Frame(self._root, bg=BG_MAIN, padx=14, pady=12)
        chat_wrap.pack(fill="both", expand=True)

        self._chat = tk.Text(
            chat_wrap,
            bg=BG_MAIN,
            fg=TEXT_PRIMARY,
            insertbackground=TEXT_PRIMARY,
            bd=0,
            highlightthickness=0,
            wrap="word",
            font=("Segoe UI", 10),
            state="disabled",
            cursor="arrow",
            padx=4,
            pady=4,
        )
        scrollbar = ttk.Scrollbar(chat_wrap, orient="vertical", command=self._chat.yview)
        self._chat.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side="right", fill="y")
        self._chat.pack(side="left", fill="both", expand=True)

        self._chat.tag_config("user_label", foreground=ACCENT, font=("Segoe UI", 9, "bold"), spacing1=10)
        self._chat.tag_config("user_body", foreground=TEXT_PRIMARY, font=("Segoe UI", 10), lmargin1=8, lmargin2=8, spacing3=4)
        self._chat.tag_config("ai_label", foreground="#10B981", font=("Segoe UI", 9, "bold"), spacing1=10)
        self._chat.tag_config("ai_meta", foreground=TEXT_MUTED, font=("Segoe UI", 8))
        self._chat.tag_config("ai_body", foreground="#E2E8F0", font=("Segoe UI", 10), lmargin1=8, lmargin2=8, spacing3=6)
        self._chat.tag_config("sys_msg", foreground=TEXT_MUTED, font=("Segoe UI", 9, "italic"), spacing1=6, spacing3=4)

        # Text input bar (type anytime alongside voice)
        input_bar = tk.Frame(self._root, bg=BG_SURFACE, padx=14, pady=10)
        input_bar.pack(fill="x")

        self._entry = tk.Entry(
            input_bar,
            bg=BG_CARD,
            fg=TEXT_PRIMARY,
            insertbackground=TEXT_PRIMARY,
            bd=0,
            highlightthickness=1,
            highlightbackground="#334155",
            highlightcolor=ACCENT,
            font=("Segoe UI", 10),
        )
        self._entry.pack(side="left", fill="x", expand=True, ipady=8, padx=(0, 8))
        self._entry.bind("<Return>", self._submit_text)

        self._make_btn(input_bar, "Send", self._submit_text, bg="#0284C7", fg=TEXT_PRIMARY, padx=14).pack(side="right")

        # Bottom quick control bar
        controls = tk.Frame(self._root, bg=BG_MAIN, padx=14, pady=10)
        controls.pack(fill="x")

        self._mode_btn = self._make_btn(controls, f"Mode: {self._settings.input_mode.upper()}", self._handle_toggle_mode)
        self._mode_btn.pack(side="left", padx=(0, 6))

        self._lang_btn = self._make_btn(controls, f"Lang: {self._lang_label()}", self._cycle_language)
        self._lang_btn.pack(side="left", padx=(0, 6))

        self._mute_btn = self._make_btn(controls, "Muted" if self._muted else "Voice: On", self._handle_toggle_mute)
        self._mute_btn.pack(side="left", padx=(0, 6))

        self._make_btn(controls, "Clear", self._handle_clear).pack(side="left")

        self._make_btn(controls, "Stop (Esc)", self._on_stop_speaking, bg="#7F1D1D", fg=TEXT_PRIMARY).pack(side="right")

    def _make_btn(
        self,
        parent: tk.Widget,
        text: str,
        command: Callable[..., Any],
        bg: str = BG_CARD,
        fg: str = TEXT_PRIMARY,
        padx: int = 10,
    ) -> tk.Button:
        return tk.Button(
            parent,
            text=text,
            command=command,
            bg=bg,
            fg=fg,
            activebackground=BG_HOVER,
            activeforeground=TEXT_PRIMARY,
            bd=0,
            font=("Segoe UI", 8, "bold"),
            cursor="hand2",
            padx=padx,
            pady=5,
        )

    # ── Floating Mini Pill ───────────────────────────────────────────────────

    def _build_floating_pill(self, initial_badge: str) -> None:
        self._pill = tk.Toplevel(self._root)
        self._pill.overrideredirect(True)
        self._pill.attributes("-topmost", True)
        self._pill.attributes("-alpha", 0.95)
        self._pill.configure(bg=BG_SURFACE)

        width, height = 330, 56
        screen_w = self._root.winfo_screenwidth()
        self._pill.geometry(f"{width}x{height}+{screen_w - width - 24}+24")

        frame = tk.Frame(
            self._pill,
            bg=BG_SURFACE,
            highlightbackground="#334155",
            highlightthickness=1,
            padx=12,
            pady=8,
        )
        frame.pack(fill="both", expand=True)

        self._pill_dot_canvas = tk.Canvas(frame, width=12, height=12, bg=BG_SURFACE, highlightthickness=0)
        self._pill_dot = self._pill_dot_canvas.create_oval(2, 2, 10, 10, fill="#64748B", outline="")
        self._pill_dot_canvas.pack(side="left", padx=(0, 10))

        text_box = tk.Frame(frame, bg=BG_SURFACE)
        text_box.pack(side="left", fill="both", expand=True)

        header_row = tk.Frame(text_box, bg=BG_SURFACE)
        header_row.pack(fill="x")

        self._pill_title = tk.Label(
            header_row, text="Idle", fg=TEXT_PRIMARY, bg=BG_SURFACE, font=("Segoe UI", 9, "bold"), anchor="w"
        )
        self._pill_title.pack(side="left")

        self._pill_badge = tk.Label(
            header_row, text=initial_badge, fg=ACCENT, bg=BG_CARD, font=("Segoe UI", 7, "bold"), padx=5, pady=1
        )
        self._pill_badge.pack(side="left", padx=(8, 0))

        self._pill_sub = tk.Label(
            text_box, text="Ready", fg=TEXT_MUTED, bg=BG_SURFACE, font=("Segoe UI", 8), anchor="w"
        )
        self._pill_sub.pack(fill="x")

        expand_btn = tk.Button(
            frame, text="⤢", command=self._show_main_window, fg=TEXT_MUTED, bg=BG_SURFACE,
            activeforeground=TEXT_PRIMARY, activebackground=BG_CARD, bd=0, font=("Segoe UI", 9, "bold"), cursor="hand2", padx=4
        )
        expand_btn.pack(side="right")

        stop_btn = tk.Button(
            frame, text="✕", command=self._on_stop_speaking, fg=TEXT_MUTED, bg=BG_SURFACE,
            activeforeground=TEXT_PRIMARY, activebackground=BG_CARD, bd=0, font=("Segoe UI", 9, "bold"), cursor="hand2", padx=4
        )
        stop_btn.pack(side="right")

        for w in (frame, text_box, header_row, self._pill_title, self._pill_badge, self._pill_sub, self._pill_dot_canvas):
            w.bind("<Button-1>", self._start_drag)
            w.bind("<B1-Motion>", self._on_drag)
            w.bind("<Double-Button-1>", lambda _e: self._show_main_window())

        # Start with main window open and pill hidden
        self._pill.withdraw()

    def _start_drag(self, event: Any) -> None:
        self._drag_offset = (event.x_root - self._pill.winfo_x(), event.y_root - self._pill.winfo_y())

    def _on_drag(self, event: Any) -> None:
        x = event.x_root - self._drag_offset[0]
        y = event.y_root - self._drag_offset[1]
        self._pill.geometry(f"+{x}+{y}")

    # ── Settings Dialog ──────────────────────────────────────────────────────

    def _open_settings_dialog(self) -> None:
        if self._settings_win is not None and self._settings_win.winfo_exists():
            self._settings_win.lift()
            return

        win = tk.Toplevel(self._root)
        win.title("Assistant Settings")
        win.geometry("460x490")
        win.configure(bg=BG_MAIN)
        win.transient(self._root)
        self._settings_win = win

        body = tk.Frame(win, bg=BG_MAIN, padx=18, pady=14)
        body.pack(fill="both", expand=True)

        tk.Label(
            body, text="Settings (.env)", fg=TEXT_PRIMARY, bg=BG_MAIN, font=("Segoe UI", 12, "bold")
        ).pack(anchor="w", pady=(0, 10))

        devices = self._on_list_devices()
        dev_hint = ", ".join(f"[{i}] {name[:24]}" for i, name, _ in devices[:4]) or "Default"

        fields: list[tuple[str, str, str, bool]] = [
            ("PRIMARY_PROVIDER", "Primary Provider (groq / gemini)", self._settings.primary_provider, False),
            ("STT_LANGUAGE", "STT Language (blank=EN+AR, en, ar)", self._on_get_language(), False),
            ("TTS_VOICE", "English TTS Voice", self._settings.tts_voice, False),
            ("TTS_ARABIC_VOICE", "Arabic TTS Voice", self._settings.tts_arabic_voice, False),
            ("WAKE_WORD", "Wake Word (blank = always listen)", self._settings.wake_word, False),
            ("AUDIO_INPUT_DEVICE", f"Mic Index (blank=Default | {dev_hint})", "" if self._settings.audio_input_device is None else str(self._settings.audio_input_device), False),
            ("GROQ_API_KEY", "Groq API Key", self._settings.groq_api_key, True),
            ("GEMINI_API_KEY", "Gemini API Key", self._settings.gemini_api_key, True),
        ]

        entries: dict[str, tk.Entry] = {}
        for key, label, initial, secret in fields:
            tk.Label(body, text=label, fg=TEXT_MUTED, bg=BG_MAIN, font=("Segoe UI", 8)).pack(anchor="w", pady=(4, 1))
            ent = tk.Entry(
                body,
                bg=BG_CARD,
                fg=TEXT_PRIMARY,
                insertbackground=TEXT_PRIMARY,
                bd=0,
                highlightthickness=1,
                highlightbackground="#334155",
                show="*" if secret else "",
                font=("Segoe UI", 9),
            )
            ent.insert(0, initial)
            ent.pack(fill="x", ipady=4)
            entries[key] = ent

        def _save() -> None:
            updates = {k: e.get().strip() for k, e in entries.items()}
            try:
                self._on_save_settings(updates)
                messagebox.showinfo(
                    "Saved",
                    "Settings saved to .env.\nLanguage changes apply now; restart the app for API key, mic, or voice changes.",
                    parent=win,
                )
                win.destroy()
            except Exception as exc:
                messagebox.showerror("Save Failed", str(exc), parent=win)

        footer = tk.Frame(body, bg=BG_MAIN, pady=12)
        footer.pack(fill="x")
        self._make_btn(footer, "Save Settings", _save, bg="#0284C7", padx=14).pack(side="right")
        self._make_btn(footer, "Cancel", win.destroy).pack(side="right", padx=(0, 8))

    # ── System Tray ──────────────────────────────────────────────────────────

    def _build_tray(self) -> pystray.Icon:
        lang_menu = pystray.Menu(
            pystray.MenuItem(
                "Auto (English + Arabic)",
                lambda _i, _m: self._apply_lang(""),
                checked=lambda _item: self._on_get_language() == "",
                radio=True,
            ),
            pystray.MenuItem(
                "English Only",
                lambda _i, _m: self._apply_lang("en"),
                checked=lambda _item: self._on_get_language() == "en",
                radio=True,
            ),
            pystray.MenuItem(
                "Arabic Only (العربية)",
                lambda _i, _m: self._apply_lang("ar"),
                checked=lambda _item: self._on_get_language() == "ar",
                radio=True,
            ),
        )
        menu = pystray.Menu(
            pystray.MenuItem("Open Assistant Window", lambda _i, _m: self._root.after(0, self._show_main_window), default=True),
            pystray.MenuItem("Show / Hide Mini Pill", lambda _i, _m: self._root.after(0, self._toggle_pill)),
            pystray.MenuItem("Switch VAD / Push-to-Talk", lambda _i, _m: self._root.after(0, self._handle_toggle_mode)),
            pystray.MenuItem("Language", lang_menu),
            pystray.MenuItem("Mute / Unmute Voice", lambda _i, _m: self._root.after(0, self._handle_toggle_mute)),
            pystray.MenuItem("Clear Chat History", lambda _i, _m: self._root.after(0, self._handle_clear)),
            pystray.MenuItem("Stop Speaking (Esc)", lambda _i, _m: self._on_stop_speaking()),
            pystray.Menu.SEPARATOR,
            pystray.MenuItem("Quit Assistant", lambda _i, _m: self._trigger_quit()),
        )
        return pystray.Icon("voice_assistant", _create_tray_icon_image(), "Voice Assistant", menu)

    # ── UI Actions & Thread-Safe Event Queue ─────────────────────────────────

    def _lang_label(self) -> str:
        return {"en": "EN", "ar": "AR"}.get(self._on_get_language(), "EN+AR")

    def _submit_text(self, _event: Any = None) -> None:
        text = self._entry.get().strip()
        if not text:
            return
        self._entry.delete(0, tk.END)
        self._on_send_text(text)

    def _handle_toggle_mode(self) -> None:
        new_mode = self._on_toggle_mode()
        self._mode_btn.config(text=f"Mode: {new_mode.upper()}")

    def _apply_lang(self, code: str) -> None:
        self._on_set_language(code)
        self._root.after(0, lambda: self._lang_btn.config(text=f"Lang: {self._lang_label()}"))

    def _cycle_language(self) -> None:
        order = ["", "en", "ar"]
        cur = self._on_get_language()
        nxt = order[(order.index(cur) + 1) % len(order)] if cur in order else ""
        self._apply_lang(nxt)

    def _handle_toggle_mute(self) -> None:
        enabled = self._on_toggle_mute()
        self._muted = not enabled
        self._mute_btn.config(text="Voice: On" if enabled else "Muted")

    def _handle_clear(self) -> None:
        self._on_clear_history()
        self._chat.config(state="normal")
        self._chat.delete("1.0", tk.END)
        self._chat.config(state="disabled")
        self.add_message("system", "Conversation history cleared.")

    def _minimize_to_pill(self) -> None:
        self._root.withdraw()
        self._pill.deiconify()
        self._pill_visible = True

    def _show_main_window(self) -> None:
        self._pill.withdraw()
        self._pill_visible = False
        self._root.deiconify()
        self._root.lift()
        self._root.focus_force()

    def _toggle_pill(self) -> None:
        if self._pill_visible:
            self._pill.withdraw()
            self._pill_visible = False
        else:
            self._pill.deiconify()
            self._pill_visible = True

    def _trigger_quit(self) -> None:
        self._on_quit()
        self.close()

    def set_state(self, state: str, subtitle: str = "", badge: str | None = None) -> None:
        short_sub = (subtitle[:40] + "...") if len(subtitle) > 43 else subtitle
        self._events.put(("state", (state, short_sub, badge)))

    def add_message(self, role: str, text: str, meta: str = "") -> None:
        self._events.put(("msg", (role, text, meta)))

    def _append_chat(self, role: str, text: str, meta: str) -> None:
        stamp = datetime.datetime.now().strftime("%H:%M")
        self._chat.config(state="normal")
        if role == "user":
            self._chat.insert(tk.END, f"You  ·  {stamp}\n", "user_label")
            self._chat.insert(tk.END, f"{text}\n", "user_body")
        elif role == "assistant":
            self._chat.insert(tk.END, f"Assistant  ·  {stamp}", "ai_label")
            if meta:
                self._chat.insert(tk.END, f"  ({meta})", "ai_meta")
            self._chat.insert(tk.END, "\n", "ai_label")
            self._chat.insert(tk.END, f"{text}\n", "ai_body")
        else:
            self._chat.insert(tk.END, f"• {text}\n", "sys_msg")
        self._chat.see(tk.END)
        self._chat.config(state="disabled")

    def _poll_events(self) -> None:
        if self._closed:
            return
        while not self._events.empty():
            kind, payload = self._events.get_nowait()
            if kind == "state":
                state, subtitle, badge = payload
                color = STATE_COLORS.get(state, "#64748B")
                self._main_dot_canvas.itemconfig(self._main_dot, fill=color)
                self._main_state_lbl.config(text=state)
                self._pill_dot_canvas.itemconfig(self._pill_dot, fill=color)
                self._pill_title.config(text=state)
                if subtitle:
                    self._pill_sub.config(text=subtitle)
                if badge is not None:
                    self._main_badge_lbl.config(text=badge)
                    self._pill_badge.config(text=badge)
                    self._lang_btn.config(text=f"Lang: {self._lang_label()}")
            elif kind == "msg":
                role, text, meta = payload
                self._append_chat(role, text, meta)
        self._root.after(60, self._poll_events)

    def run(self) -> None:
        self._root.after(60, self._poll_events)
        self._root.mainloop()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self._tray.stop()
        except Exception:
            pass
        try:
            self._root.after(0, self._root.quit)
        except Exception:
            pass