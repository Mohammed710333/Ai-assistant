"""Generate an app icon, create a zero-terminal Desktop shortcut, or build a standalone Windows .exe."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent
ICON_PATH = ROOT / "app_icon.ico"


def generate_icon(path: Path = ICON_PATH) -> Path:
    """Create a clean dark-navy + sky-blue multi-resolution Windows .ico file."""
    size = 256
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    # Dark navy rounded squircle
    draw.rounded_rectangle((12, 12, 244, 244), radius=56, fill=(11, 17, 32, 255), outline=(56, 189, 248, 255), width=8)

    # Minimalist glowing waveform bars
    bars = [
        (68, 108, 86, 148),
        (100, 74, 118, 182),
        (132, 56, 150, 200),
        (164, 86, 182, 170),
    ]
    for x1, y1, x2, y2 in bars:
        draw.rounded_rectangle((x1, y1, x2, y2), radius=9, fill=(56, 189, 248, 255))

    img.save(path, format="ICO", sizes=[(256, 256), (128, 128), (64, 64), (48, 48), (32, 32), (16, 16)])
    print(f"Created icon: {path}")
    return path


def create_windows_shortcut(
    shortcut_path: Path,
    target: Path,
    arguments: str,
    workdir: Path,
    icon: Path,
) -> None:
    def _esc(val: str) -> str:
        return val.replace("'", "''")

    ps_script = (
        "$ws = New-Object -ComObject WScript.Shell; "
        f"$sc = $ws.CreateShortcut('{_esc(str(shortcut_path))}'); "
        f"$sc.TargetPath = '{_esc(str(target))}'; "
        f"$sc.Arguments = '{_esc(arguments)}'; "
        f"$sc.WorkingDirectory = '{_esc(str(workdir))}'; "
        f"$sc.IconLocation = '{_esc(str(icon))}'; "
        "$sc.Save()"
    )
    subprocess.run(["powershell", "-NoProfile", "-Command", ps_script], check=True)
    print(f"Created shortcut: {shortcut_path}")


def get_desktop_dir() -> Path:
    for candidate in (Path.home() / "OneDrive" / "Desktop", Path.home() / "Desktop"):
        if candidate.exists():
            return candidate
    return Path.home()


def build_shortcut(add_startup: bool = False) -> None:
    generate_icon()
    pythonw = Path(sys.executable).with_name("pythonw.exe")
    if not pythonw.exists():
        raise FileNotFoundError(f"pythonw.exe not found next to {sys.executable}")

    desktop_lnk = get_desktop_dir() / "Voice Assistant.lnk"
    create_windows_shortcut(desktop_lnk, pythonw, f'"{ROOT / "main.py"}"', ROOT, ICON_PATH)

    if add_startup:
        startup_dir = Path(os.environ["APPDATA"]) / "Microsoft" / "Windows" / "Start Menu" / "Programs" / "Startup"
        create_windows_shortcut(startup_dir / "Voice Assistant.lnk", pythonw, f'"{ROOT / "main.py"}"', ROOT, ICON_PATH)

    print("\nDone! Double-click 'Voice Assistant' on your Desktop to launch with zero console window.")


def build_exe(add_startup: bool = False) -> None:
    generate_icon()

    # Install PyInstaller into the current .venv if missing
    check = subprocess.run([sys.executable, "-m", "PyInstaller", "--version"], capture_output=True)
    if check.returncode != 0:
        print("Installing PyInstaller into .venv...")
        subprocess.run([sys.executable, "-m", "pip", "install", "pyinstaller"], check=True)

    cmd = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--noconfirm",
        "--clean",
        "--onedir",
        "--windowed",
        "--name",
        "VoiceAssistant",
        "--icon",
        str(ICON_PATH),
        "--collect-all",
        "onnxruntime",
        "--collect-all",
        "sounddevice",
        "--collect-all",
        "soundfile",
        "--collect-all",
        "edge_tts",
        "--collect-all",
        "pystray",
        "--collect-all",
        "pynput",
        "--collect-data",
        "certifi",
        "--collect-data",
        "truststore",
    ]

    silero = ROOT / "silero_vad.onnx"
    if silero.exists():
        cmd += ["--add-data", f"{silero};."]

    cmd.append(str(ROOT / "main.py"))

    print("Building VoiceAssistant.exe (this takes ~1-2 minutes)...")
    subprocess.run(cmd, cwd=ROOT, check=True)

    dist_dir = ROOT / "dist" / "VoiceAssistant"
    for fname in (".env", "app_icon.ico", "notes.md", "memory.json"):
        src = ROOT / fname
        if src.exists():
            shutil.copy2(src, dist_dir / fname)

    exe_path = dist_dir / "VoiceAssistant.exe"
    desktop_lnk = get_desktop_dir() / "Voice Assistant.lnk"
    create_windows_shortcut(desktop_lnk, exe_path, "", dist_dir, dist_dir / "app_icon.ico")

    if add_startup:
        startup_dir = Path(os.environ["APPDATA"]) / "Microsoft" / "Windows" / "Start Menu" / "Programs" / "Startup"
        create_windows_shortcut(startup_dir / "Voice Assistant.lnk", exe_path, "", dist_dir, dist_dir / "app_icon.ico")

    print(f"\nBuild complete! App folder: {dist_dir}")
    print("Double-click 'Voice Assistant' on your Desktop or dist\\VoiceAssistant\\VoiceAssistant.exe.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Package Voice Assistant as a Windows Desktop App")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--shortcut", action="store_true", help="Create instant zero-terminal Desktop app shortcut.")
    group.add_argument("--exe", action="store_true", help="Compile standalone dist/VoiceAssistant/VoiceAssistant.exe.")
    parser.add_argument("--startup", action="store_true", help="Also launch automatically when Windows starts.")
    args = parser.parse_args()

    if args.shortcut:
        build_shortcut(add_startup=args.startup)
    else:
        build_exe(add_startup=args.startup)


if __name__ == "__main__":
    main()